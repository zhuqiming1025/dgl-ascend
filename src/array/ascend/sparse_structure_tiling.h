#ifndef DGL_ARRAY_ASCEND_SPARSE_STRUCTURE_TILING_H_
#define DGL_ARRAY_ASCEND_SPARSE_STRUCTURE_TILING_H_

#include <cstdint>

enum class SparseTransform : uint32_t {
  RowDescent,
  ColumnDescent,
  GroupStart,
  RunLength,
  KeepEntry,
  Offset,
  TagOffset,
  Member,
  Lookup,
};

struct SparseTransformTiling {
  int64_t length;
  int64_t argument;
  SparseTransform operation;
};

enum class SparseQuery : uint32_t { Exists, First, FirstCSR, Matches, Successors };

struct SparseQueryTiling {
  int64_t queries;
  int64_t num_rows;
  int64_t num_cols;
  uint32_t row_stride;
  uint32_t col_stride;
  SparseQuery operation;
  uint32_t backtracking;
};

#endif
