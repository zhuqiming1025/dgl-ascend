#ifndef DGL_ARRAY_ASCEND_RANDOM_WALK_H_
#define DGL_ARRAY_ASCEND_RANDOM_WALK_H_

#include <dgl/array.h>
#include <dgl/base_heterograph.h>
#include <tuple>
#include <vector>

namespace dgl {
namespace sampling {
std::tuple<IdArray, IdArray, TypeArray> RandomWalkAscend(
    const HeteroGraphPtr& graph, IdArray seeds, TypeArray metapath,
    const std::vector<FloatArray>& probabilities, double restart,
    FloatArray step_restart = aten::NullArray());
std::pair<IdArray, IdArray> Node2vecAscend(
    const HeteroGraphPtr& graph, IdArray seeds, double p, double q,
    int64_t length, FloatArray weights);
}  // namespace sampling
}  // namespace dgl
#endif
