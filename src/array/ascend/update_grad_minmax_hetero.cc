#ifdef DGL_USE_ASCEND

#include <set>

#include "../kernel_decl.h"
#include "scatter_add.h"

namespace dgl {
namespace aten {
namespace {

void UpdateGradMinMaxHeteroAscend(
    const HeteroGraphPtr& graph, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_type, std::vector<NDArray>* out) {
  CHECK(op == "copy_lhs" || op == "copy_rhs") << "Unsupported operator " << op;
  std::vector<std::vector<ascend::ScatterInput>> inputs(out->size());
  std::set<std::pair<dgl_id_t, dgl_id_t>> seen;
  for (dgl_type_t etype = 0; etype < graph->NumEdgeTypes(); ++etype) {
    // The backward graph is reversed. A shared source/destination pair
    // contributes only once for copy_lhs, even with multiple relations.
    const auto pair = graph->meta_graph()->FindEdge(etype);
    if (op == "copy_lhs" && !seen.insert(pair).second) continue;
    const auto type = op == "copy_lhs" ? pair.second : etype;
    inputs.at(type).push_back({feat.at(pair.first), idx.at(pair.first), idx_type.at(pair.first)});
  }
  for (size_t type = 0; type < inputs.size(); ++type)
    if (!inputs[type].empty())
      ascend::ScatterAccumulate(inputs[type], out->at(type), type);
}

}  // namespace

#define DEFINE_HETERO_GRAD(Id, T)                                                \
  template <>                                                                    \
  void UpdateGradMinMax_hetero<kDGLAscend, Id, T>(                               \
      const HeteroGraphPtr& graph, const std::string& op,                        \
      const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,         \
      const std::vector<NDArray>& types, std::vector<NDArray>* out) {            \
    UpdateGradMinMaxHeteroAscend(graph, op, feat, idx, types, out);              \
  }
DEFINE_HETERO_GRAD(int32_t, uint16_t)
DEFINE_HETERO_GRAD(int32_t, float)
DEFINE_HETERO_GRAD(int32_t, double)
DEFINE_HETERO_GRAD(int64_t, uint16_t)
DEFINE_HETERO_GRAD(int64_t, float)
DEFINE_HETERO_GRAD(int64_t, double)
#undef DEFINE_HETERO_GRAD

}  // namespace aten
}  // namespace dgl
#endif
