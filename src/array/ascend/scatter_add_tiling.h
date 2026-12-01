#ifndef DGL_ARRAY_ASCEND_SCATTER_ADD_TILING_H_
#define DGL_ARRAY_ASCEND_SCATTER_ADD_TILING_H_

#include <cstdint>

struct ScatterSource {
  uint64_t features, indices, types;
  int64_t rows;
};

#endif
