#ifndef DGL_ARRAY_ASCEND_COO_GET_ROW_DATA_AND_INDICES_TILING_H_
#define DGL_ARRAY_ASCEND_COO_GET_ROW_DATA_AND_INDICES_TILING_H_

#include <cstdint>

constexpr uint32_t kCooGetRowTile = 512;
constexpr uint32_t kCooGetRowCountWords = 32 / sizeof(uint64_t);

template <typename IdType>
struct CooGetRowTiling {
  uint64_t nnz;
  IdType targetRow;
  uint32_t hasData;
  uint32_t reserved;
};


#endif
