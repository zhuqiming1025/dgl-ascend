#include "sparse_output_buffer.h"
#include "vector_id_math.h"

using namespace AscendC;

namespace {
// A bounded CSR window fits in UB even when the full indptr is very large.
// Gather both ends of each adjacency list from the window in one tile.
template <typename Id>
__aicore__ inline void Degrees(GM_ADDR indptr, GM_ADDR ids, GM_ADDR dst, GM_ADDR tiling) {
  constexpr uint32_t tile = 128;
  constexpr uint32_t max_window = 4 * tile;
  constexpr uint32_t lanes = sizeof(Id) / sizeof(int32_t);
  const auto* sizes = reinterpret_cast<const __gm__ int64_t*>(tiling);
  const int64_t length = sizes[0], rows = sizes[1];
  const int64_t chunk = (length - 1) / GetBlockNum() + 1;
  const int64_t first = GetBlockIdx() * chunk;
  const int64_t end = first + chunk < length ? first + chunk : length;
  if (first >= end) return;
  TPipe pipe;
  GlobalTensor<Id> query, ptr, result;
  query.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(ids));
  ptr.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(indptr));
  result.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(dst));
  TBuf<TPosition::VECCALC> work, offsets, window_buf;
  pipe.InitBuffer(work, 4 * tile * sizeof(Id));
  pipe.InitBuffer(offsets, tile * sizeof(Id));
  pipe.InitBuffer(window_buf, (max_window + 16) * sizeof(Id));
  auto q = work.Get<Id>(), low = q[tile], high = q[2 * tile], out = q[3 * tile];
  auto index = offsets.Get<uint32_t>();
  auto window = window_buf.Get<Id>();
  dgl_ascend::VectorIdMath<Id, tile> math;
  math.Init(&pipe);
  const DataCopyPadExtParams<Id> pad{false, 0, 0, 0};
  for (int64_t i = first; i < end; i += tile) {
    const uint32_t count = end - i < tile ? end - i : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(Id)), 0, 0, 0};
    DataCopyPad(q, query[i], copy, pad);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    int64_t begin = rows, last = -1;
    for (uint32_t j = 0; j < count; ++j) {
      const Id row = q.GetValue(j);
      if (row < 0 || row >= rows) continue;
      if (row < begin) begin = row;
      if (row > last) last = row;
    }
    if (last < begin) {
      dgl_ascend::Fill(out, Id{0}, count);
    } else {
      if (last - begin < max_window) {
        const uint32_t span = last - begin + 2;
        DataCopyPad(window, ptr[begin],
                    DataCopyExtParams{1, static_cast<uint32_t>(span * sizeof(Id)), 0, 0, 0}, pad);
        // Out-of-range queries gather a synthetic empty row. Keep it outside
        // the DMA's padded final 32-byte block.
        constexpr uint32_t empty = max_window + 8;
        for (uint32_t j = 0; j < count; ++j) {
          const Id row = q.GetValue(j);
          const uint32_t offset = (row < begin || row > last ? empty : row - begin) * sizeof(Id);
          index.SetValue(j * lanes, offset);
          if constexpr (lanes == 2) index.SetValue(2 * j + 1, offset + 4);
        }
        window.SetValue(empty, Id{0});
        window.SetValue(empty + 1, Id{0});
        PipeBarrier<PIPE_ALL>();
        auto table = window.template ReinterpretCast<uint32_t>();
        Gather(low.template ReinterpretCast<uint32_t>(), table, index, 0, count * lanes);
        PipeBarrier<PIPE_V>();
        Adds(index.template ReinterpretCast<int32_t>(), index.template ReinterpretCast<int32_t>(),
             static_cast<int32_t>(sizeof(Id)), count * lanes);
        PipeBarrier<PIPE_V>();
        Gather(high.template ReinterpretCast<uint32_t>(), table, index, 0, count * lanes);
      } else {
        // Dispersed addresses require separate reads. Keep the subtraction
        // batched and stage only the two words needed per query.
        for (uint32_t j = 0; j < count; ++j) {
          const Id row = q.GetValue(j);
          const bool valid = row >= 0 && row < rows;
          low.SetValue(j, valid ? ptr.GetValue(row) : Id{0});
          high.SetValue(j, valid ? ptr.GetValue(row + 1) : Id{0});
        }
      }
      PipeBarrier<PIPE_ALL>();
      math.Apply(out, high, low, count, dgl::aten::ascend::BinaryOp::Sub);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(result[i], out, copy);
    PipeBarrier<PIPE_ALL>();
  }
}
}  // namespace

extern "C" __global__ __aicore__ void csr_get_row_nnz_int32(
    GM_ADDR indptr, GM_ADDR rows, GM_ADDR out, GM_ADDR tiling) {
  Degrees<int32_t>(indptr, rows, out, tiling);
}

extern "C" __global__ __aicore__ void csr_get_row_nnz_int64(
    GM_ADDR indptr, GM_ADDR rows, GM_ADDR out, GM_ADDR tiling) {
  Degrees<int64_t>(indptr, rows, out, tiling);
}
