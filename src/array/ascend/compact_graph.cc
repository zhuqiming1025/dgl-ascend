#include <dgl/array.h>

#include "../../graph/transform/compact.h"
#include "../../graph/unit_graph.h"

namespace dgl {
namespace transform {

template <DGLDeviceType XPU, typename Id>
std::pair<std::vector<HeteroGraphPtr>, std::vector<IdArray>> CompactGraphs(
    const std::vector<HeteroGraphPtr>& graphs,
    const std::vector<IdArray>& always_preserve) {
  const auto types = graphs.front()->NumVertexTypes();
  CHECK_EQ(always_preserve.size(), types);
  std::vector<std::vector<IdArray>> by_type(types);
  for (dgl_type_t t = 0; t < types; ++t)
    by_type[t].push_back(always_preserve[t].Clone());

  // Relabel_ assigns a unique compact ID in first-occurrence order across
  // every graph. Clone endpoints because the relabel operation is in-place.
  std::vector<std::vector<std::pair<IdArray, IdArray>>> endpoints(
      graphs.size());
  for (size_t i = 0; i < graphs.size(); ++i) {
    for (dgl_type_t r = 0; r < graphs[i]->NumEdgeTypes(); ++r) {
      auto types = graphs[i]->GetEndpointTypes(r);
      const auto edges = graphs[i]->Edges(r, "eid");
      auto src = edges.src.Clone(), dst = edges.dst.Clone();
      by_type[types.first].push_back(src);
      by_type[types.second].push_back(dst);
      endpoints[i].emplace_back(src, dst);
    }
  }
  std::vector<IdArray> nodes;
  std::vector<int64_t> sizes;
  for (const auto& arrays : by_type) {
    nodes.push_back(aten::Relabel_(arrays));
    sizes.push_back(nodes.back().NumElements());
  }
  std::vector<HeteroGraphPtr> result;
  for (size_t i = 0; i < graphs.size(); ++i) {
    std::vector<HeteroGraphPtr> relations;
    for (dgl_type_t r = 0; r < graphs[i]->NumEdgeTypes(); ++r) {
      const auto types = graphs[i]->GetEndpointTypes(r);
      const auto& ids = endpoints[i][r];
      relations.push_back(UnitGraph::CreateFromCOO(
          types.first == types.second ? 1 : 2, sizes[types.first],
          sizes[types.second], ids.first, ids.second));
    }
    result.push_back(
        CreateHeteroGraph(graphs[i]->meta_graph(), relations, sizes));
  }
  return {result, nodes};
}

template std::pair<std::vector<HeteroGraphPtr>, std::vector<IdArray>>
CompactGraphs<kDGLAscend, int32_t>(
    const std::vector<HeteroGraphPtr>&, const std::vector<IdArray>&);
template std::pair<std::vector<HeteroGraphPtr>, std::vector<IdArray>>
CompactGraphs<kDGLAscend, int64_t>(
    const std::vector<HeteroGraphPtr>&, const std::vector<IdArray>&);
}  // namespace transform
}  // namespace dgl
