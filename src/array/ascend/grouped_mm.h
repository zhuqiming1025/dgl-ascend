#ifndef DGL_ARRAY_ASCEND_GROUPED_MM_H_
#define DGL_ARRAY_ASCEND_GROUPED_MM_H_

#include <dgl/array.h>
namespace dgl {
namespace aten {
namespace ascend {
void GroupedGatherMM(NDArray a, NDArray b, NDArray c, IdArray ia, IdArray ib, IdArray ic);
void GroupedSegmentMM(NDArray a, NDArray b, NDArray c, IdArray lengths,
                      bool transpose, bool backward);
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
