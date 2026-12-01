#include "sparse_gather_tile.h"
#include "vector_id_math.h"
#include "vector_id.h"

using namespace AscendC;

// Weights and the filler are copied bit-for-bit, including FP64 values.
template <typename IdType, typename Bits>
__aicore__ inline void GatherCsrData(
    GM_ADDR ids, GM_ADDR weights, GM_ADDR result, int64_t length, uint64_t filler) {
  constexpr uint32_t tile = 128, max_span = 2048;
  const int64_t chunk = (length - 1) / GetBlockNum() + 1;
  const int64_t start = GetBlockIdx() * chunk;
  const int64_t end = start + chunk < length ? start + chunk : length;
  if (start >= end) return;
  GlobalTensor<IdType> edge_ids;
  GlobalTensor<Bits> values, output;
  edge_ids.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(ids));
  values.SetGlobalBuffer(reinterpret_cast<__gm__ Bits*>(weights));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ Bits*>(result));
  TPipe pipe;
  TBuf<TPosition::VECCALC> id_buf, out_buf, table_buf, pos_buf;
  pipe.InitBuffer(id_buf, tile * sizeof(IdType));
  pipe.InitBuffer(out_buf, 4 * tile * sizeof(Bits));
  auto index = id_buf.Get<IdType>();
  auto out = out_buf.Get<Bits>();
  SparseGatherTile<Bits, tile> gather;
  dgl_ascend::VectorIdMath<IdType, tile> math;
  if (weights) {
    pipe.InitBuffer(table_buf, (max_span + 16) * sizeof(Bits));
    pipe.InitBuffer(pos_buf, tile * sizeof(int32_t));
    gather.Init(&pipe);
  } else {
    math.Init(&pipe);
  }
  for (int64_t pos = start; pos < end; pos += tile) {
    const uint32_t n = end - pos < tile ? end - pos : tile;
    DataCopyPad(index, edge_ids[pos],
        DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(IdType)), 0, 0, 0},
        DataCopyPadExtParams<IdType>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    if (!weights && sizeof(IdType) == sizeof(Bits)) {
      // Missing EIDs are -1. Add filler + 1 on exactly those lanes.
      auto delta = out.template ReinterpretCast<IdType>();
      auto adjust = delta[tile], flag = delta[2 * tile], term = delta[3 * tile];
      dgl_ascend::Fill(adjust, static_cast<IdType>(filler + 1), n);
      dgl_ascend::Fill(term, IdType{0}, n);
      PipeBarrier<PIPE_V>();
      math.Apply(flag, index, term, n, dgl::aten::ascend::BinaryOp::LT);
      PipeBarrier<PIPE_V>();
      math.Apply(term, flag, adjust, n, dgl::aten::ascend::BinaryOp::Mul);
      PipeBarrier<PIPE_V>();
      math.Apply(delta, index, term, n, dgl::aten::ascend::BinaryOp::Add);
    } else {
      int64_t lo = INT64_MAX, hi = -1;
      for (uint32_t j = 0; j < n; ++j) {
        const IdType id = index.GetValue(j);
        if (id >= 0) {
          if (id < lo) lo = id;
          if (id > hi) hi = id;
        }
      }
      if (hi < 0) {
        dgl_ascend::Fill(out, static_cast<Bits>(filler), n);
      } else if (weights && n >= 16 && hi - lo < max_span) {
        auto table = table_buf.Get<Bits>();
        auto relative = pos_buf.Get<int32_t>();
        const uint32_t span = hi - lo + 1;
        DataCopyPad(table, values[lo],
            DataCopyExtParams{1, static_cast<uint32_t>(span * sizeof(Bits)), 0, 0, 0},
            DataCopyPadExtParams<Bits>{false, 0, 0, 0});
        table.SetValue(max_span + 8, static_cast<Bits>(filler));
        for (uint32_t j = 0; j < n; ++j) {
          const IdType id = index.GetValue(j);
          relative.SetValue(j, id < 0 ? max_span + 8 : id - lo);
        }
        PipeBarrier<PIPE_ALL>();
        gather.Read(out, table, relative, n);
      } else {
        for (uint32_t j = 0; j < n; ++j) {
          const IdType id = index.GetValue(j);
          out.SetValue(j, id < 0 ? static_cast<Bits>(filler) :
              (weights ? values.GetValue(id) : static_cast<Bits>(id)));
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(output[pos], out,
                DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(Bits)), 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
  }
}

extern "C" __global__ __aicore__ void csr_gather_data(
    GM_ADDR ids, GM_ADDR weights, GM_ADDR result, int64_t length,
    uint64_t filler, uint32_t id_bits, uint32_t value_bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (id_bits == 32) {
    if (value_bits == 32) GatherCsrData<int32_t, uint32_t>(ids, weights, result, length, filler);
    else GatherCsrData<int32_t, uint64_t>(ids, weights, result, length, filler);
  } else {
    if (value_bits == 32) GatherCsrData<int64_t, uint32_t>(ids, weights, result, length, filler);
    else GatherCsrData<int64_t, uint64_t>(ids, weights, result, length, filler);
  }
}
