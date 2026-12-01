#ifndef DGL_ARRAY_ASCEND_INDEX_SELECT_H_
#define DGL_ARRAY_ASCEND_INDEX_SELECT_H_

#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace ascend {

// Gather rows into a preallocated tensor. In the reverse direction index must
// contain unique destinations, as it does for a CSC edge-ID permutation.
NDArray GatherIndexedRows(NDArray array, IdArray index);
void CopyIndexedRows(NDArray src, IdArray index, NDArray dst, bool scatter);

}  // namespace ascend
}  // namespace aten
}  // namespace dgl

#endif
