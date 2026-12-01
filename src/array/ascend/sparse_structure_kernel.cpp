#include "sparse_output_buffer.h"
#include "sparse_gather_tile.h"
#include "vector_id.h"
#include "vector_id_math.h"
#include "sparse_structure_tiling.h"

using namespace AscendC;

template <typename T>
__aicore__ inline int64_t LowerBound(
    const __gm__ T* values, int64_t begin, int64_t end, int64_t key) {
  while (begin < end) {
    int64_t mid = begin + (end - begin) / 2;
    if (values[mid] < key)
      begin = mid + 1;
    else
      end = mid;
  }
  return begin;
}

namespace {
using dgl::aten::ascend::BinaryOp;

// Adjacent rows/columns are DMA'd as overlapping windows. This permits
// full-width vector comparisons even when a core's first index is unaligned.
template <typename T>
__aicore__ inline void TransformTiles(
    GM_ADDR first, GM_ADDR second, GM_ADDR output, SparseTransform op,
    int64_t begin, int64_t end, int64_t n, int64_t arg) {
  constexpr uint32_t tile = 256;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, tile * sizeof(T) * 6);
  auto a = buf.Get<T>(), b = a[tile], c = a[2 * tile], d = a[3 * tile];
  auto out = a[4 * tile], extra = a[5 * tile];
  dgl_ascend::VectorIdMath<T, tile> math;
  math.Init(&pipe);
  GlobalTensor<T> x, y, result;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(first));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(second));
  result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
  const bool pair = op == SparseTransform::ColumnDescent || op == SparseTransform::GroupStart;
  const bool adjacent = pair || op == SparseTransform::RowDescent;
  int64_t boundary = -1;
  T boundary_value = 0;
  if (begin == 0 && adjacent) {
    begin = 1;
    boundary = 0;
    boundary_value = op == SparseTransform::GroupStart;
  } else if (end == n && op == SparseTransform::RunLength) {
    --end;
    boundary = end;
    boundary_value = static_cast<T>(arg - x.GetValue(end));
  }
  if (boundary >= 0) {
    SparseOutputBuffer<T> single;
    single.Init(&pipe, output, boundary);
    single.Append(boundary_value);
    single.Flush();
  }
  for (int64_t i = begin; i < end; i += tile) {
    const uint32_t size = end - i < tile ? end - i : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(a, x[i], copy, pad);
    if (adjacent) DataCopyPad(b, x[i - 1], copy, pad);
    if (pair) {
      DataCopyPad(c, y[i], copy, pad);
      DataCopyPad(d, y[i - 1], copy, pad);
    }
    if (op == SparseTransform::RunLength) DataCopyPad(b, x[i + 1], copy, pad);
    if (op == SparseTransform::Offset) dgl_ascend::Fill(b, static_cast<T>(arg), size);
    PipeBarrier<PIPE_ALL>();
    if (op == SparseTransform::Offset) math.Apply(out, a, b, size, BinaryOp::Add);
    else if (op == SparseTransform::RunLength) math.Apply(out, b, a, size, BinaryOp::Sub);
    else if (!pair) math.Apply(out, a, b, size, BinaryOp::LT);
    else {
      const bool group_start = op == SparseTransform::GroupStart;
      math.Apply(out, a, b, size, group_start ? BinaryOp::NE : BinaryOp::EQ);
      PipeBarrier<PIPE_V>();
      math.Apply(extra, c, d, size, group_start ? BinaryOp::NE : BinaryOp::LT);
      PipeBarrier<PIPE_V>();
      auto flags = out.template ReinterpretCast<uint16_t>();
      auto others = extra.template ReinterpretCast<uint16_t>();
      const uint32_t words = size * sizeof(T) / sizeof(uint16_t);
      if (group_start) Or(flags, flags, others, words);
      else And(flags, flags, others, words);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(result[i], out, copy);
    PipeBarrier<PIPE_ALL>();
  }
}
// All lanes take the same binary-search steps against a read-only UB table.
// The lower-bound invariant also handles repeated keys in the table.
template <typename Id>
__aicore__ inline void LookupTile(
    GM_ADDR queries, GM_ADDR keys, GM_ADDR output, SparseTransform op,
    int64_t first, int64_t end, int32_t size) {
  constexpr uint32_t tile = 128;
  TPipe pipe;
  TBuf<TPosition::VECCALC> table_buf, ids_buf, pos_buf;
  pipe.InitBuffer(table_buf, size * sizeof(Id));
  pipe.InitBuffer(ids_buf, 3 * tile * sizeof(Id));
  pipe.InitBuffer(pos_buf, 5 * tile * sizeof(int32_t));
  auto table = table_buf.Get<Id>();
  auto query = ids_buf.Get<Id>(), value = query[tile], flag = query[2 * tile];
  auto low = pos_buf.Get<int32_t>(), mid = low[tile], select = low[2 * tile];
  auto narrow = low[3 * tile], upper = low[4 * tile];
  dgl_ascend::VectorIdMath<Id, tile> math;
  math.Init(&pipe);
  SparseGatherTile<Id, tile> gather;
  gather.Init(&pipe);
  GlobalTensor<Id> source, set, result;
  source.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(queries));
  set.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(keys));
  result.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(output));
  const DataCopyPadExtParams<Id> pad{false, 0, 0, 0};
  DataCopyPad(table, set, DataCopyExtParams{1, static_cast<uint32_t>(size * sizeof(Id)), 0, 0, 0}, pad);
  if constexpr (sizeof(Id) == 8) {
    CreateVecIndex(narrow, int32_t{0}, tile);
    PipeBarrier<PIPE_V>();
    ShiftLeft(narrow, narrow, int32_t{3}, tile);
  }
  Duplicate(upper, size - 1, tile);
  PipeBarrier<PIPE_ALL>();
  const int32_t highest = 1 << (31 - __builtin_clz(static_cast<uint32_t>(size)));
  for (int64_t pos = first; pos < end; pos += tile) {
    const uint32_t n = end - pos < tile ? end - pos : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(Id)), 0, 0, 0};
    DataCopyPad(query, source[pos], copy, pad);
    Duplicate(low, int32_t{0}, n);
    PipeBarrier<PIPE_ALL>();
    for (int32_t step = highest; step; step >>= 1) {
      Adds(mid, low, step - 1, n);
      PipeBarrier<PIPE_V>();
      Min(mid, mid, upper, n);
      PipeBarrier<PIPE_V>();
      gather.Read(value, table, mid, n);
      PipeBarrier<PIPE_V>();
      math.Apply(flag, value, query, n, BinaryOp::LT);
      PipeBarrier<PIPE_V>();
      if constexpr (sizeof(Id) == 8)
        Gather(select, flag.template ReinterpretCast<int32_t>(), narrow.template ReinterpretCast<uint32_t>(), 0, n);
      else
        DataCopy(select, flag.template ReinterpretCast<int32_t>(), tile);
      PipeBarrier<PIPE_V>();
      Muls(select, select, step, n);
      PipeBarrier<PIPE_V>();
      Add(low, low, select, n);
      PipeBarrier<PIPE_V>();
    }
    Min(low, low, upper, n);
    PipeBarrier<PIPE_V>();
    gather.Read(value, table, low, n);
    PipeBarrier<PIPE_V>();
    math.Apply(flag, query, value, n, op == SparseTransform::KeepEntry ? BinaryOp::NE : BinaryOp::EQ);
    if (op == SparseTransform::Lookup) {
      PipeBarrier<PIPE_V>();
      if constexpr (sizeof(Id) == 8)
        Gather(select, flag.template ReinterpretCast<int32_t>(), narrow.template ReinterpretCast<uint32_t>(), 0, n);
      else
        DataCopy(select, flag.template ReinterpretCast<int32_t>(), tile);
      Adds(mid, low, int32_t{1}, n);
      PipeBarrier<PIPE_V>();
      Mul(mid, mid, select, n);
      PipeBarrier<PIPE_V>();
      Adds(mid, mid, int32_t{-1}, n);
      PipeBarrier<PIPE_V>();
      if constexpr (sizeof(Id) == 8) Cast(flag, mid, RoundMode::CAST_NONE, n);
      else DataCopy(flag.template ReinterpretCast<int32_t>(), mid, tile);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(result[pos], flag, copy);
    PipeBarrier<PIPE_ALL>();
  }
}
}  // namespace

template <typename T>
__aicore__ inline void SparseTransformKernel(
    GM_ADDR first, GM_ADDR second, GM_ADDR output, GM_ADDR control) {
  const auto* p = reinterpret_cast<const __gm__ SparseTransformTiling*>(control);
  const auto* a = reinterpret_cast<const __gm__ T*>(first);
  const auto* b = reinterpret_cast<const __gm__ T*>(second);
  const auto n = p->length;
  const auto arg = p->argument;
  const int64_t chunk = (n + GetBlockNum() - 1) / GetBlockNum();
  const int64_t begin = chunk * GetBlockIdx();
  const int64_t end = begin + chunk < n ? begin + chunk : n;
  if (begin >= end) return;
  const auto op = p->operation;
  if (op == SparseTransform::Offset || op == SparseTransform::RowDescent ||
      op == SparseTransform::ColumnDescent || op == SparseTransform::GroupStart ||
      op == SparseTransform::RunLength) {
    TransformTiles<T>(first, second, output, op, begin, end, n, arg);
    return;
  }
  if (op != SparseTransform::TagOffset && arg > 0 && arg <= 4096 && end - begin >= 32) {
    LookupTile<T>(first, second, output, op, begin, end, arg);
    return;
  }
  TPipe pipe;
  SparseOutputBuffer<T> out;
  out.Init(&pipe, output, begin);
  for (int64_t i = begin; i < end; ++i) {
    T value = 0;
    switch (p->operation) {
      case SparseTransform::KeepEntry:
      case SparseTransform::Member:
      case SparseTransform::Lookup: {
        const int64_t pos = LowerBound(b, 0, arg, a[i]);
        const bool found = pos < arg && b[pos] == a[i];
        if (p->operation == SparseTransform::Lookup)
          value = found ? static_cast<T>(pos) : static_cast<T>(-1);
        else
          value = p->operation == SparseTransform::Member ? found : !found;
        break;
      }
      default:
        break;
      case SparseTransform::TagOffset: {
        const auto row = i / (arg + 1);
        const auto tag = i % (arg + 1);
        value = LowerBound(b, a[row], a[row + 1], tag) - a[row];
        break;
      }
    }
    out.Append(value);
  }
  out.Flush();
}

extern "C" __global__ __aicore__ void sparse_transform_i32(
    GM_ADDR first, GM_ADDR second, GM_ADDR output, GM_ADDR control) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  SparseTransformKernel<int32_t>(first, second, output, control);
}

extern "C" __global__ __aicore__ void sparse_transform_i64(
    GM_ADDR first, GM_ADDR second, GM_ADDR output, GM_ADDR control) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  SparseTransformKernel<int64_t>(first, second, output, control);
}
