#ifndef DGL_ARRAY_ASCEND_SPARSE_MESSAGE_TILING_H_
#define DGL_ARRAY_ASCEND_SPARSE_MESSAGE_TILING_H_

#include <cstdint>

enum class MessageOp : uint32_t { CopyLhs, CopyRhs, Add, Sub, Mul, Div, Dot };
// Sampling writes one message per edge. Reductions write one result per CSC row.
enum class MessageReduce : uint32_t { SampleCoo, SampleCsr, Sum, Max, Min };
constexpr uint32_t MessageTileWidth = 64;
struct SparseMessageTiling {
  int64_t rows, csrSourceRows, lhsWidth, rhsWidth, outWidth, dotWidth;
  uint32_t lhsTarget, rhsTarget, srcType, edgeType;
  MessageOp op;
  MessageReduce reduce;
  uint32_t initialize;
};
#endif  // DGL_ARRAY_ASCEND_SPARSE_MESSAGE_TILING_H_
