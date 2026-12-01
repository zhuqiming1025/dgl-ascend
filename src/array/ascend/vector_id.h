// Exact vector fills and consecutive IDs in a 32-byte-aligned UB tile.
#pragma once

#include "kernel_operator.h"

namespace dgl_ascend {
namespace detail {

// Each int64 occupies two little-endian int32 lanes. Replace only its high
// lane. One masked instruction handles all full repeats with the same value.
__aicore__ inline void HighWords(
    AscendC::LocalTensor<int32_t> dst, uint32_t begin, uint32_t end,
    int32_t value) {
  constexpr uint64_t odd = 0xaaaaaaaaaaaaaaaaULL;
  uint32_t lane = begin * 2;
  const uint32_t limit = end * 2;
  while (lane < limit) {
    uint32_t base = lane / 64 * 64;
    uint32_t first = lane - base;
    uint32_t repeats = (limit - lane) / 64;
    if (!first && repeats) {
      if (repeats > 255) repeats = 255;
      uint64_t mask[2] = {odd, 0};
      AscendC::Duplicate(
          dst[base], value, mask, static_cast<uint8_t>(repeats), 1, 8);
      lane += repeats * 64;
    } else {
      uint32_t last = limit - base < 64 ? limit - base : 64;
      uint64_t mask[2] = {
          odd & (~uint64_t{0} << first) & (~uint64_t{0} >> (64 - last)), 0};
      AscendC::Duplicate(dst[base], value, mask, 1, 1, 8);
      lane = base + last;
    }
  }
}
}  // namespace detail

template <typename T>
__aicore__ inline void Fill(
    AscendC::LocalTensor<T> dst, T value, uint32_t count) {
  if (!count) return;
  auto words = dst.template ReinterpretCast<int32_t>();
  if constexpr (sizeof(T) == 4) {
    AscendC::Duplicate(words, static_cast<int32_t>(value), count);
  } else {
    const uint64_t bits = static_cast<uint64_t>(value);
    AscendC::Duplicate(words, static_cast<int32_t>(bits), 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
    detail::HighWords(words, 0, count, static_cast<int32_t>(bits >> 32));
  }
}

template <typename T>
__aicore__ inline void Range(
    AscendC::LocalTensor<T> dst, T first, uint32_t count) {
  if (!count) return;
  auto words = dst.template ReinterpretCast<int32_t>();
  if constexpr (sizeof(T) == 4) {
    AscendC::CreateVecIndex(words, int32_t{0}, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(words, words, static_cast<int32_t>(first), count);
  } else {
    const uint64_t bits = static_cast<uint64_t>(first);
    const uint32_t low = static_cast<uint32_t>(bits);
    const uint64_t until_wrap = (uint64_t{1} << 32) - low;
    const uint32_t split =
        until_wrap < count ? static_cast<uint32_t>(until_wrap) : count;
    AscendC::CreateVecIndex(words, int32_t{0}, 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(words, words, int32_t{1}, 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(words, words, static_cast<int32_t>(low), 2 * count);
    AscendC::PipeBarrier<PIPE_V>();
    detail::HighWords(words, 0, split, static_cast<int32_t>(bits >> 32));
    if (split < count) {
      AscendC::PipeBarrier<PIPE_V>();
      detail::HighWords(
          words, split, count, static_cast<int32_t>((bits >> 32) + 1));
    }
  }
}
}  // namespace dgl_ascend
