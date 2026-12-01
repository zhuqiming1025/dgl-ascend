#ifndef DGL_ARRAY_ASCEND_GROUPED_MM_TILING_H_
#define DGL_ARRAY_ASCEND_GROUPED_MM_TILING_H_

#include <cstdint>

namespace dgl {
namespace aten {
namespace ascend {
enum class GroupedMM : uint32_t {
  Gather, GatherOuter, Segment, SegmentTranspose, SegmentOuter
};
struct GroupedMMTiling {
  int64_t rows, a_rows, b_rows, c_rows;
  int64_t k, n, outputs;
  GroupedMM mode;
  uint32_t feature, a_bits, b_bits, c_bits;
};
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
