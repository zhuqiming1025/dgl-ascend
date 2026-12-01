#include "index_select_tiling.h"
#include "kernel_operator.h"
#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {

// Copy a small indexed table into UB once per core. Gather then handles
// random rows and all their feature lanes in batches without scalar GM loads.
template <typename Id, typename Word>
__aicore__ inline int32_t GatherSmallTable(
    const __gm__ Id* ids, GM_ADDR src, GM_ADDR dst, int64_t first, int64_t last,
    const __gm__ IndexSelectTiling& t, TPipe* pipe) {
  using Lane = typename std::conditional<(sizeof(Word) < 4), uint16_t, uint32_t>::type;
  constexpr uint32_t tile = 256;
  const uint32_t row_bytes = t.width * sizeof(Word);
  const uint32_t width = row_bytes / sizeof(Lane);
  const uint32_t table_bytes = t.indexed_rows * row_bytes;
  GlobalTensor<Lane> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ Lane*>(src));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ Lane*>(dst));
  TBuf<TPosition::VECCALC> table_buf, work;
  pipe->InitBuffer(table_buf, table_bytes);
  pipe->InitBuffer(work, 5 * tile * sizeof(uint32_t));
  auto table = table_buf.Get<Lane>();
  auto bases = work.Get<uint32_t>();
  auto repeats = bases[tile], within = bases[2 * tile], offsets = bases[3 * tile];
  auto result = bases[4 * tile].template ReinterpretCast<Lane>();
  DataCopyPad(table, input, DataCopyExtParams{1, table_bytes, 0, 0, 0},
              DataCopyPadExtParams<Lane>{false, 0, 0, 0});
  // Given output lane j, repeat the row offset j / width and add its lane
  // offset within the row. The fixed pattern is reused across batches.
  CreateVecIndex(repeats.template ReinterpretCast<int32_t>(), int32_t{0}, tile);
  PipeBarrier<PIPE_V>();
  const uint32_t shift = __builtin_ctz(width);
  ShiftRight(within, repeats, shift, tile);
  PipeBarrier<PIPE_V>();
  ShiftLeft(offsets, within, shift, tile);
  PipeBarrier<PIPE_V>();
  Sub(offsets.template ReinterpretCast<int32_t>(), repeats.template ReinterpretCast<int32_t>(),
      offsets.template ReinterpretCast<int32_t>(), tile);
  PipeBarrier<PIPE_V>();
  // repeats holds byte offsets into bases. within holds the lane byte offsets.
  ShiftLeft(repeats, within, uint32_t{2}, tile);
  PipeBarrier<PIPE_V>();
  ShiftLeft(within, offsets, static_cast<uint32_t>(__builtin_ctz(sizeof(Lane))), tile);
  PipeBarrier<PIPE_ALL>();
  for (int64_t i = first; i < last;) {
    const uint32_t n = last - i < tile / width ? last - i : tile / width;
    for (uint32_t j = 0; j < n; ++j) {
      const Id row = ids[i + j];
      if (row < 0 || row >= t.indexed_rows) return 1;
      bases.SetValue(j, static_cast<uint32_t>(row) * row_bytes);
    }
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    const uint32_t lanes = n * width;
    Gather(offsets, bases, repeats, 0, lanes);
    PipeBarrier<PIPE_V>();
    Add(offsets.template ReinterpretCast<int32_t>(), offsets.template ReinterpretCast<int32_t>(),
        within.template ReinterpretCast<int32_t>(), lanes);
    PipeBarrier<PIPE_V>();
    Gather(result, table, offsets, 0, lanes);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(output[i * width], result,
                DataCopyExtParams{1, n * row_bytes, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    i += n;
  }
  return 0;
}

template <typename Id, typename Word>
__aicore__ inline void CopyRows(
    GM_ADDR src, GM_ADDR indices, GM_ADDR dst, GM_ADDR status,
    const __gm__ IndexSelectTiling& t, TPipe* pipe) {
  auto ids = reinterpret_cast<const __gm__ Id*>(indices);
  GlobalTensor<Word> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ Word*>(src));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ Word*>(dst));
  const int64_t chunk = (t.rows - 1) / GetBlockNum() + 1;
  const int64_t first = GetBlockIdx() * chunk;
  const int64_t last = first + chunk < t.rows ? first + chunk : t.rows;
  int32_t invalid = 0;

  const int64_t row_bytes = t.width * sizeof(Word);
  if (!t.scatter && row_bytes >= 2 && row_bytes <= 64 &&
      (row_bytes & (row_bytes - 1)) == 0 && t.indexed_rows > 0 &&
      t.indexed_rows <= 16384 / row_bytes && last - first >= 16) {
    invalid = GatherSmallTable<Id, Word>(ids, src, dst, first, last, t, pipe);
  } else if (!t.scatter && t.width <= 1) {
    SparseOutputBuffer<Word> buffer;
    buffer.Init(pipe, dst, first * t.width);
    for (int64_t i = first; i < last; ++i) {
      const int64_t row = ids[i];
      if (row < 0 || row >= t.indexed_rows) {
        invalid = 1;
        break;
      }
      if (t.width) buffer.Append(input.GetValue(row));
    }
    buffer.Flush();
  } else {
    constexpr int64_t tile = 4096 / sizeof(Word);
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> queue;
    pipe->InitBuffer(queue, 1, tile * sizeof(Word));
    for (int64_t i = first; i < last; ++i) {
      const int64_t row = ids[i];
      if (row < 0 || row >= t.indexed_rows) {
        invalid = 1;
        break;
      }
      const int64_t from = (t.scatter ? i : row) * t.width;
      const int64_t to = (t.scatter ? row : i) * t.width;
      for (int64_t j = 0; j < t.width; j += tile) {
        const auto count = t.width - j < tile ? t.width - j : tile;
        DataCopyExtParams copy{
            1, static_cast<uint32_t>(count * sizeof(Word)), 0, 0, 0};
        DataCopyPadExtParams<Word> pad{false, 0, 0, 0};
        auto local = queue.AllocTensor<Word>();
        DataCopyPad(local, input[from + j], copy, pad);
        queue.EnQue(local);
        local = queue.DeQue<Word>();
        DataCopyPad(output[to + j], local, copy);
        queue.FreeTensor(local);
      }
    }
  }
  SparseOutputBuffer<int32_t> flags;
  flags.Init(pipe, status, GetBlockIdx());
  flags.Append(invalid);
  flags.Flush();
}

template <typename Id>
__aicore__ inline void Dispatch(
    GM_ADDR src, GM_ADDR indices, GM_ADDR dst, GM_ADDR status,
    const __gm__ IndexSelectTiling& t, TPipe* pipe) {
  if (t.value_bytes == 1)
    CopyRows<Id, uint8_t>(src, indices, dst, status, t, pipe);
  else if (t.value_bytes == 2)
    CopyRows<Id, uint16_t>(src, indices, dst, status, t, pipe);
  else if (t.value_bytes == 4)
    CopyRows<Id, uint32_t>(src, indices, dst, status, t, pipe);
  else
    CopyRows<Id, uint64_t>(src, indices, dst, status, t, pipe);
}

}  // namespace

extern "C" __global__ __aicore__ void index_select_rows(
    GM_ADDR src, GM_ADDR indices, GM_ADDR dst, GM_ADDR status, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& t = *reinterpret_cast<const __gm__ IndexSelectTiling*>(tiling);
  TPipe pipe;
  if (t.index_bytes == 4)
    Dispatch<int32_t>(src, indices, dst, status, t, &pipe);
  else
    Dispatch<int64_t>(src, indices, dst, status, t, &pipe);
}
