#ifndef DGL_ARRAY_ASCEND_SEGMENT_REDUCE_DTYPE_H_
#define DGL_ARRAY_ASCEND_SEGMENT_REDUCE_DTYPE_H_

#include <cstdint>

enum class ReduceFeature : uint32_t { FP16, BF16, FP32, FP64 };

constexpr ReduceFeature ReduceFeatureType(uint32_t bits, bool bfloat) {
  return bfloat ? ReduceFeature::BF16 :
         bits == 16 ? ReduceFeature::FP16 :
         bits == 32 ? ReduceFeature::FP32 : ReduceFeature::FP64;
}

#endif
