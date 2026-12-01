#ifndef DGL_ARRAY_ASCEND_SCATTER_ADD_H_
#define DGL_ARRAY_ASCEND_SCATTER_ADD_H_

#include <dgl/array.h>

#include <vector>

namespace dgl {
namespace aten {
namespace ascend {

struct ScatterInput {
  NDArray features, indices, types;
};

// Each input contributes to the same output tensor. When types is present,
// the winning index and type are recorded separately for each feature.
void ScatterAccumulate(
    const std::vector<ScatterInput>& inputs, NDArray output, int64_t type);

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
