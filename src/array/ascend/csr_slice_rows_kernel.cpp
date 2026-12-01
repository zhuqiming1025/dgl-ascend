#include "kernel_operator.h"
#include "sparse_output_buffer.h"
#include "vector_id.h"
#include "vector_id_math.h"

using namespace AscendC;

namespace {
template <typename Id>
__aicore__ inline void SliceRange(
    const __gm__ Id* ptr, GM_ADDR offsets, int64_t start, int64_t rows) {
  const int64_t b = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t len = (rows + 1) / blocks, rest = (rows + 1) % blocks;
  const int64_t begin = b * len + (b < rest ? b : rest);
  const int64_t end = begin + len + (b < rest);
  const Id base = ptr[start];
  TPipe pipe;
  constexpr uint32_t tile = 256;
  TBuf<TPosition::VECCALC> work;
  pipe.InitBuffer(work, 3 * tile * sizeof(Id));
  auto input = work.Get<Id>(), shift = input[tile], result = input[2 * tile];
  dgl_ascend::VectorIdMath<Id, tile> math;
  math.Init(&pipe);
  GlobalTensor<Id> gm, dst;
  gm.SetGlobalBuffer(const_cast<__gm__ Id*>(ptr));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(offsets));
  dgl_ascend::Fill(shift, base, tile);
  for (int64_t i = begin; i < end; i += tile) {
    const uint32_t n = end - i < tile ? end - i : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(Id)), 0, 0, 0};
    DataCopyPad(input, gm[start + i], copy, DataCopyPadExtParams<Id>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    math.Apply(result, input, shift, n, dgl::aten::ascend::BinaryOp::Sub);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(dst[i], result, copy);
    PipeBarrier<PIPE_ALL>();
  }
}

template <typename Id>
__aicore__ inline void SlicePrefix(
    const __gm__ Id* ptr, const __gm__ Id* rows, GM_ADDR offsets,
    int64_t count, int64_t n, int64_t nnz) {
  constexpr int64_t maxId = sizeof(Id) == 4 ? INT32_MAX : INT64_MAX;
  TPipe pipe;
  SparseOutputBuffer<Id> out;
  out.Init(&pipe, offsets, 0);
  out.Append(0);
  int64_t total = 0;
  for (int64_t i = 0; i < count; ++i) {
    if (total >= 0) {
      const int64_t row = rows[i];
      if (row < 0 || row >= n) total = -1;
      else {
        const int64_t lo = ptr[row], hi = ptr[row + 1];
        if (lo < 0 || hi < lo || hi > nnz) total = -1;
        else if (hi - lo > maxId - total) total = -2;
        else total += hi - lo;
      }
    }
    out.Append(static_cast<Id>(total));
  }
  out.Flush();
}

template <typename Id>
__aicore__ inline void SliceCopy(
    const __gm__ Id* ptr, const __gm__ Id* indices, const __gm__ Id* eids,
    const __gm__ Id* rows, const __gm__ Id* offsets, GM_ADDR outCol,
    GM_ADDR outEid, int64_t count, int64_t total) {
  const int64_t b = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t len = total / blocks, rest = total % blocks;
  int64_t pos = b * len + (b < rest ? b : rest);
  const int64_t end = pos + len + (b < rest);
  // Locate this core's first output row. Splitting selected edges across cores
  // also parallelises repeated selections of a single high-degree node.
  int64_t row = 0, hi = count;
  while (row < hi) {
    const int64_t mid = row + (hi - row) / 2;
    if (offsets[mid + 1] <= pos) row = mid + 1;
    else hi = mid;
  }
  TPipe pipe;
  constexpr int64_t tile_size = 256;
  TBuf<TPosition::VECCALC> col_buf, eid_buf;
  pipe.InitBuffer(col_buf, tile_size * sizeof(Id));
  pipe.InitBuffer(eid_buf, tile_size * sizeof(Id));
  auto cols = col_buf.Get<Id>(), data = eid_buf.Get<Id>();
  GlobalTensor<Id> in_col, in_data, out_col, out_data;
  in_col.SetGlobalBuffer(const_cast<__gm__ Id*>(indices));
  in_data.SetGlobalBuffer(const_cast<__gm__ Id*>(eids));
  out_col.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(outCol));
  out_data.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(outEid));
  while (pos < end) {
    const int64_t next = offsets[row + 1] < end ? offsets[row + 1] : end;
    int64_t source = ptr[rows[row]] + (pos - offsets[row]);
    for (; pos < next;) {
      const uint32_t count = next - pos < tile_size ? next - pos : tile_size;
      const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(Id)), 0, 0, 0};
      const DataCopyPadExtParams<Id> pad{false, 0, 0, 0};
      DataCopyPad(cols, in_col[source], copy, pad);
      if (eids) DataCopyPad(data, in_data[source], copy, pad);
      else dgl_ascend::Range(data, static_cast<Id>(source), count);
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(out_col[pos], cols, copy);
      DataCopyPad(out_data[pos], data, copy);
      PipeBarrier<PIPE_ALL>();
      source += count;
      pos += count;
    }
    ++row;
  }
}
}  // namespace

extern "C" __global__ __aicore__ void csr_slice_range(
    GM_ADDR ptr, GM_ADDR offsets, int64_t start, int64_t rows, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (bits == 32) SliceRange((__gm__ int32_t*)ptr, offsets, start, rows);
  else SliceRange((__gm__ int64_t*)ptr, offsets, start, rows);
}

extern "C" __global__ __aicore__ void csr_slice_prefix(
    GM_ADDR ptr, GM_ADDR rows, GM_ADDR offsets, int64_t count, int64_t nodes,
    int64_t nnz, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (bits == 32)
    SlicePrefix((__gm__ int32_t*)ptr, (__gm__ int32_t*)rows, offsets, count, nodes, nnz);
  else
    SlicePrefix((__gm__ int64_t*)ptr, (__gm__ int64_t*)rows, offsets, count, nodes, nnz);
}

extern "C" __global__ __aicore__ void csr_slice_copy(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR rows, GM_ADDR offsets,
    GM_ADDR outCol, GM_ADDR outEid, int64_t count, int64_t total, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define SLICE(I) SliceCopy((__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)eid, \
                           (__gm__ I*)rows, (__gm__ I*)offsets, outCol, outEid, \
                           count, total)
  if (bits == 32) SLICE(int32_t);
  else SLICE(int64_t);
#undef SLICE
}
