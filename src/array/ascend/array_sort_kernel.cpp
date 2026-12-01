#include "array_sequence_tiling.h"
#include "kernel_operator.h"
#include "kernel_operator_cache_intf.h"
#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {

// Stable byte-wise radix sort. Keep only the permutation between passes.
template <typename Word>
__aicore__ inline void Sort(
    GM_ADDR input, GM_ADDR output, GM_ADDR order, GM_ADDR scratch,
    const __gm__ ArraySortTiling& t, TPipe* pipe, LocalTensor<int64_t> offsets) {
  auto keys = reinterpret_cast<const __gm__ Word*>(input);
  GlobalTensor<Word> input_gm;
  input_gm.SetGlobalBuffer(const_cast<__gm__ Word*>(keys));
  auto result = reinterpret_cast<__gm__ int64_t*>(order);
  auto temporary = reinterpret_cast<__gm__ int64_t*>(scratch);
  const uint32_t passes = (t.bits + 7) / 8;
  auto dst = passes % 2 ? result : temporary;
  auto src = passes % 2 ? temporary : result;
  constexpr uint32_t tile = 256;
  TBuf<TPosition::VECCALC> buf;
  pipe->InitBuffer(buf, tile * (sizeof(Word) + 2 * sizeof(uint32_t)));
  auto key_tile = buf.Get<Word>();
  auto words = key_tile.template ReinterpretCast<uint32_t>();
  auto byte_offsets = words[tile * sizeof(Word) / sizeof(uint32_t)];
  auto digits = byte_offsets[tile];
  if constexpr (sizeof(Word) == 8) {
    CreateVecIndex(byte_offsets.template ReinterpretCast<int32_t>(), int32_t{0}, tile);
    PipeBarrier<PIPE_V>();
    ShiftLeft(byte_offsets, byte_offsets, uint32_t{3}, tile);
    PipeBarrier<PIPE_V>();
  }
  for (uint32_t shift = 0; shift < t.bits; shift += 8) {
    const uint32_t width = t.bits - shift < 8 ? t.bits - shift : 8;
    const uint32_t bins = 1U << width;
    // Full-width signed keys sort negatives before non-negatives.
    const uint32_t sign = shift + width == sizeof(Word) * 8 ? bins / 2 : 0;
    Duplicate(offsets.ReinterpretCast<int32_t>(), int32_t{0}, 2 * bins);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (int64_t pos = 0; pos < t.length; pos += tile) {
      const uint32_t n = t.length - pos < tile ? t.length - pos : tile;
      DataCopyPad(key_tile, input_gm[pos],
          DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(Word)), 0, 0, 0},
          DataCopyPadExtParams<Word>{false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      auto selected = words;
      if constexpr (sizeof(Word) == 8) {
        Gather(digits, words, byte_offsets, shift >= 32 ? 4 : 0, n);
        PipeBarrier<PIPE_V>();
        selected = digits;
      }
      ShiftLeft(digits, selected, 32 - width - (shift % 32), n);
      PipeBarrier<PIPE_V>();
      ShiftRight(digits, digits, 32 - width, n);
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
      for (uint32_t i = 0; i < n; ++i) {
        const uint32_t d = digits.GetValue(i) ^ sign;
        offsets.SetValue(d, offsets.GetValue(d) + 1);
      }
    }
    int64_t base = 0;
    for (uint32_t d = 0; d < bins; ++d) {
      const int64_t size = offsets.GetValue(d);
      offsets.SetValue(d, base);
      base += size;
    }
    for (int64_t i = 0; i < t.length; ++i) {
      const int64_t index = shift ? src[i] : i;
      const uint32_t d = ((keys[index] >> shift) & (bins - 1)) ^ sign;
      const int64_t pos = offsets.GetValue(d);
      dst[pos] = index;
      offsets.SetValue(d, pos + 1);
    }
    auto swap = src;
    src = dst;
    dst = swap;
  }
  SparseOutputBuffer<Word> sorted;
  sorted.Init(pipe, output, 0);
  for (int64_t i = 0; i < t.length; ++i) sorted.Append(keys[result[i]]);
  sorted.Flush();
}

}  // namespace

extern "C" __global__ __aicore__ void array_sort(
    GM_ADDR input, GM_ADDR output, GM_ADDR order, GM_ADDR scratch,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& t = *reinterpret_cast<const __gm__ ArraySortTiling*>(tiling);
  TPipe pipe;
  TBuf<TPosition::VECCALC> counts;
  pipe.InitBuffer(counts, 256 * sizeof(int64_t));
  if (t.indexBytes == 4) Sort<uint32_t>(input, output, order, scratch, t, &pipe, counts.Get<int64_t>());
  else Sort<uint64_t>(input, output, order, scratch, t, &pipe, counts.Get<int64_t>());
  GlobalTensor<int32_t> address;
  address.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiling));
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                           DcciDst::CACHELINE_ALL>(address);
}
