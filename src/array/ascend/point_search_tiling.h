#ifndef DGL_ARRAY_ASCEND_POINT_SEARCH_TILING_H_
#define DGL_ARRAY_ASCEND_POINT_SEARCH_TILING_H_

#include <cstdint>

enum class PointTask : uint32_t { KNN, SharedKNN, FPS, NNDescent };
struct PointSearchTiling {
  int64_t batches, dataRows, queryRows, width, k;
  uint64_t seed;
  int32_t iterations, candidates;
  float delta;
  PointTask task;
};

#endif
