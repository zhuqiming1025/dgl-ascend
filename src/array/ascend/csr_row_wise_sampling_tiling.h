#ifndef DGL_ARRAY_ASCEND_CSR_ROW_WISE_SAMPLING_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_ROW_WISE_SAMPLING_TILING_H_

#include <cstdint>

enum class SamplingDtype : uint32_t { Float32, Float64, Int8, Uint8 };

struct WeightedSamplingTiling {
  int64_t rows, graphRows, fanout, weights;
  uint64_t seed;
  SamplingDtype dtype;
  uint32_t replace;
};

#endif
