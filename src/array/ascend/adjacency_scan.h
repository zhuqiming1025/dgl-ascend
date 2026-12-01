// Equality scans on unsorted adjacency lists. Preserve all 64 ID bits on AIV
// hardware with 32-bit packed comparisons.
#pragma once
#include "kernel_operator.h"

namespace dgl_ascend {
template <typename Id>
class AdjacencyScan {
 public:
  __aicore__ inline void Init(AscendC::TPipe* pipe) {
    pipe->InitBuffer(buffer_, kTile * sizeof(Id) + 2 * kMaskBytes);
  }

  __aicore__ inline bool Contains(const __gm__ Id* src, int64_t size, Id value) {
    using namespace AscendC;
    if (size < 32) {
      // A single short adjacency list costs less than setting up both DMA and compare.
      for (int64_t i = 0; i < size; ++i) if (src[i] == value) return true;
      return false;
    }
    GlobalTensor<Id> gm;
    gm.SetGlobalBuffer(const_cast<__gm__ Id*>(src));
    auto tile = buffer_.Get<Id>();
    auto words = tile.template ReinterpretCast<int32_t>();
    auto low = buffer_.Get<uint8_t>()[kTile * sizeof(Id)];
    auto high = low[kMaskBytes];
    for (int64_t at = 0; at < size; at += kTile) {
      const uint32_t n = size - at < kTile ? static_cast<uint32_t>(size - at) : kTile;
      DataCopyPad(tile, gm[at], DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(Id)), 0, 0, 0},
                  DataCopyPadExtParams<Id>{false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      constexpr uint32_t lanes = sizeof(Id) / 4;
      // CompareScalar writes whole repeated masks; the final count masks pad lanes below.
      CompareScalar(low, words, static_cast<int32_t>(value), CMPMODE::EQ, kTile * lanes);
      if constexpr (lanes == 2) {
        CompareScalar(high, words, static_cast<int32_t>(static_cast<uint64_t>(value) >> 32),
                      CMPMODE::EQ, kTile * lanes);
      }
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
      for (uint32_t bit = 0; bit < n * lanes; bit += 64) {
        uint64_t matched = low.template ReinterpretCast<uint64_t>().GetValue(bit / 64);
        if constexpr (lanes == 2)
          matched &= (high.template ReinterpretCast<uint64_t>().GetValue(bit / 64) >> 1) &
                     0x5555555555555555ULL;
        const uint32_t remaining = n * lanes - bit;
        if (remaining < 64) matched &= (uint64_t{1} << remaining) - 1;
        if (matched) return true;
      }
    }
    return false;
  }
 private:
  static constexpr uint32_t kTile = 256;
  static constexpr uint32_t kMaskBytes = kTile * sizeof(Id) / 32;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
};
// Scratch can be borrowed from a working tile until traversal begins.
template <typename I>
constexpr uint32_t kOrderBytes = 3 * 256 * sizeof(I) + 2 * 256 * (sizeof(I) / 4) / 8;

template <typename I>
__aicore__ inline bool Nondecreasing(AscendC::GlobalTensor<I> source, int64_t begin,
                                     int64_t end, AscendC::LocalTensor<uint8_t> storage) {
  using namespace AscendC;
  constexpr uint32_t tile = 256, lanes = sizeof(I) / sizeof(int32_t);
  // One packed bit per 32-bit word. Compare adjacent ID blocks in UB and
  // inspect only their packed masks on the scalar pipeline.
  auto a = storage.template ReinterpretCast<I>(), next = a[tile];
  auto aw = a.template ReinterpretCast<int32_t>();
  auto bw = next.template ReinterpretCast<int32_t>();
  auto maxWord = aw[2 * tile * lanes];
  auto le = storage[3 * tile * sizeof(I)], eq = le[tile * lanes / 8];
  for (int64_t i = begin; i < end; i += tile) {
    const uint32_t count = end - i < tile ? static_cast<uint32_t>(end - i) : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(I)), 0, 0, 0};
    const DataCopyPadExtParams<I> pad{false, 0, 0, 0};
    DataCopyPad(a, source[i], copy, pad);
    DataCopyPad(next, source[i + 1], copy, pad);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (lanes == 2) {
      // Compare the low halves unsigned and the high halves signed.
      uint64_t lowMask[2] = {0x5555555555555555ULL, 0};
      const UnaryRepeatParams repeat{1, 1, 8, 8};
      Adds(aw, aw, int32_t{INT32_MIN}, lowMask, tile * lanes / 64, repeat);
      Adds(bw, bw, int32_t{INT32_MIN}, lowMask, tile * lanes / 64, repeat);
      PipeBarrier<PIPE_V>();
      Compare(eq, aw, bw, CMPMODE::EQ, tile * lanes);
    }
    Max(maxWord, aw, bw, tile * lanes);
    PipeBarrier<PIPE_V>();
    Compare(le, maxWord, bw, CMPMODE::EQ, tile * lanes);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (uint32_t bit = 0; bit < count * lanes; bit += 64) {
      uint64_t bad = ~le.template ReinterpretCast<uint64_t>().GetValue(bit / 64);
      if constexpr (lanes == 2) {
        const uint64_t equal = eq.template ReinterpretCast<uint64_t>().GetValue(bit / 64);
        bad = ((bad >> 1) | ((equal >> 1) & bad)) & 0x5555555555555555ULL;
      }
      const uint32_t remaining = count * lanes - bit;
      if (remaining < 64) bad &= (uint64_t{1} << remaining) - 1;
      if (bad) return false;
    }
  }
  return true;
}
}  // namespace dgl_ascend
