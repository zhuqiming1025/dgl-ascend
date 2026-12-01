#ifndef DGL_ARRAY_ASCEND_BFLOAT16_BITS_H_
#define DGL_ARRAY_ASCEND_BFLOAT16_BITS_H_

#include "kernel_operator.h"

namespace dgl {
namespace ascend {

union BFloat16Word {
  float value;
  uint32_t bits;
};

__aicore__ inline float BFloat16ToFloat(uint16_t bits) {
  BFloat16Word word;
  word.bits = static_cast<uint32_t>(bits) << 16;
  return word.value;
}

// Round to nearest, ties to even; a discarded NaN payload must stay a NaN.
__aicore__ inline uint16_t FloatToBFloat16(float value) {
  BFloat16Word word{value};
  if ((word.bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<uint16_t>((word.bits >> 16) | 0x40);
  return static_cast<uint16_t>(
      (word.bits + 0x7fffU + ((word.bits >> 16) & 1U)) >> 16);
}

}  // namespace ascend
}  // namespace dgl
#endif
