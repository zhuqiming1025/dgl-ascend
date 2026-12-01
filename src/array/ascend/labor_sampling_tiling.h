#pragma once
#include <cstdint>

struct LaborTiling {
  int64_t rows, columns, fanout, iterations;
  uint64_t seeds[2];
  float seedWeights[2];
  uint32_t idBytes, probBytes;
  int64_t numRows, nnz, probLength;
};
