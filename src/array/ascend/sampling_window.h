// Materialize one CSR sampling window. Offsets supplied by Gather are bytes.
#pragma once
#include "vector_id.h"

namespace dgl_ascend {
__aicore__ inline uint32_t SampleBelow(uint32_t& state, uint32_t bound) {
  if (!bound) return 0;
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return static_cast<uint32_t>((static_cast<uint64_t>(state) * bound) >> 32);
}

template <typename T>
__aicore__ inline void StoreWindow(AscendC::GlobalTensor<T> dst,
                                   AscendC::LocalTensor<T> src, uint32_t n) {
  if (!n) return;
  AscendC::PipeBarrier<PIPE_ALL>();
  AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams{
      1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0});
  // The next window can reuse this tile in the scalar or vector pipeline.
  AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void GatherWindow(
    AscendC::LocalTensor<uint32_t> picks, AscendC::LocalTensor<T> indices,
    AscendC::LocalTensor<T> eids, AscendC::LocalTensor<T> rows,
    AscendC::LocalTensor<T> cols, AscendC::LocalTensor<T> edges, uint32_t n) {
  using namespace AscendC;
  auto offsets = rows.template ReinterpretCast<uint32_t>();
  auto tmp = edges.template ReinterpretCast<uint32_t>();
  const uint32_t words = n * (sizeof(T) / sizeof(uint32_t));
  PipeBarrier<PIPE_ALL>();  // RNG stores and both input DMAs precede the gather.
  if constexpr (sizeof(T) == 4) {
    ShiftLeft(offsets, picks, uint32_t{2}, n);
  } else {
    // Expand each pick p into byte offsets [8*p, 8*p+4] for the two
    // 32-bit words of a 64-bit ID. The ID itself is never narrowed.
    CreateVecIndex(offsets.template ReinterpretCast<int32_t>(), int32_t{0}, words);
    PipeBarrier<PIPE_V>();
    ShiftRight(offsets, offsets, uint32_t{1}, words);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsets, offsets, uint32_t{2}, words);
    PipeBarrier<PIPE_V>();
    Gather(tmp, picks, offsets, 0, words);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsets, tmp, uint32_t{3}, words);
    CreateVecIndex(tmp.template ReinterpretCast<int32_t>(), int32_t{0}, words);
    PipeBarrier<PIPE_V>();
    ShiftLeft(tmp, tmp, uint32_t{31}, words);
    PipeBarrier<PIPE_V>();
    ShiftRight(tmp, tmp, uint32_t{29}, words);
    PipeBarrier<PIPE_V>();
    Add(offsets.template ReinterpretCast<int32_t>(), offsets.template ReinterpretCast<int32_t>(),
        tmp.template ReinterpretCast<int32_t>(), words);
  }
  PipeBarrier<PIPE_V>();
  Gather(cols.template ReinterpretCast<uint32_t>(), indices.template ReinterpretCast<uint32_t>(),
         offsets, 0, words);
  Gather(edges.template ReinterpretCast<uint32_t>(), eids.template ReinterpretCast<uint32_t>(),
         offsets, 0, words);
  PipeBarrier<PIPE_V>();
}

template <typename T>
struct SampleRowWindow {
  AscendC::LocalTensor<T> indices, eids, rows, cols, edges;
  AscendC::LocalTensor<uint32_t> picks;
  AscendC::GlobalTensor<T> outRows, outCols, outEdges;
  __aicore__ inline void Write(
      uint32_t pos, T row, uint32_t degree, uint32_t draws, bool copyAll,
      bool replace, uint32_t window, uint32_t& rng) {
    if (copyAll) {
      Fill(rows, row, draws);
      StoreWindow(outRows[pos], rows, draws);
      StoreWindow(outCols[pos], indices, draws);
      StoreWindow(outEdges[pos], eids, draws);
      return;
    }
    if (!replace) {
      Range(picks, uint32_t{0}, draws);
      AscendC::PipeBarrier<PIPE_ALL>();
      for (uint32_t i = draws; i < degree; ++i) {
        const uint32_t slot = SampleBelow(rng, i + 1);
        if (slot < draws) picks.SetValue(slot, i);
      }
    }
    for (uint32_t at = 0; at < draws;) {
      const uint32_t n = draws - at < window ? draws - at : window;
      if (replace) {
        for (uint32_t i = 0; i < n; ++i) picks.SetValue(i, SampleBelow(rng, degree));
      }
      GatherWindow(picks, indices, eids, rows, cols, edges, n);
      Fill(rows, row, n);
      StoreWindow(outRows[pos + at], rows, n);
      StoreWindow(outCols[pos + at], cols, n);
      StoreWindow(outEdges[pos + at], edges, n);
      at += n;
    }
  }
};
}  // namespace dgl_ascend
