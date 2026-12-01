#ifndef DGL_ARRAY_ASCEND_CSR_ROW_WISE_SAMPLING_BIASED_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_ROW_WISE_SAMPLING_BIASED_TILING_H_

#include <cstdint>

// Maximum table size staged in UB by the FP32 replacement fast path.
constexpr int64_t kMaxTagCount = 1024;

struct CsrRowWiseSamplingBiasedTiling {
  int64_t rows, graphRows;
  uint32_t tags, fanout, seed;
};

#endif
