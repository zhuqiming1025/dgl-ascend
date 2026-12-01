#ifndef DGL_ARRAY_ASCEND_INDEX_SELECT_TILING_H_
#define DGL_ARRAY_ASCEND_INDEX_SELECT_TILING_H_

#include <cstdint>

struct IndexSelectTiling {
  int64_t rows;
  int64_t indexed_rows;
  int64_t width;
  uint32_t index_bytes;
  uint32_t value_bytes;
  uint32_t scatter;
};

#endif
