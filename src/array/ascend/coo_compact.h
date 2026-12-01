// Stable COO compaction for one vector repeat (64 32-bit lanes).
#pragma once

#include "kernel_operator.h"

namespace dgl_ascend {
// Expand one bit per int64 ID into one bit per 32-bit half.
__aicore__ inline uint64_t PairMask(uint32_t selected) {
  uint64_t x = selected;
  x = (x | (x << 16)) & 0x0000ffff0000ffffULL;
  x = (x | (x << 8)) & 0x00ff00ff00ff00ffULL;
  x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0fULL;
  x = (x | (x << 2)) & 0x3333333333333333ULL;
  x = (x | (x << 1)) & 0x5555555555555555ULL;
  return x | (x << 1);
}

template <typename Id>
__aicore__ inline void CompactIds(
    AscendC::LocalTensor<Id> dst, AscendC::LocalTensor<Id> src,
    AscendC::LocalTensor<uint32_t> pattern, uint32_t length) {
  uint64_t selected;
  AscendC::GatherMask(dst.template ReinterpretCast<uint32_t>(),
                      src.template ReinterpretCast<uint32_t>(), pattern, true,
                      length * sizeof(Id) / sizeof(uint32_t), {1, 1, 8, 0}, selected);
}
}  // namespace dgl_ascend
