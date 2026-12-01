#include "random_walk.h"

#include <dgl/random.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>

#include "pinned_graph.h"
#include "random_walk_tiling.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_random_walk(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, int64_t,
    int64_t, int64_t, uint64_t, uint64_t, uint32_t, uint32_t);

namespace dgl {
namespace sampling {
using namespace aten;
namespace {

CSRMatrix OutCSR(const HeteroGraphPtr& graph, dgl_type_t etype, DGLContext ctx) {
  const auto format = graph->SelectFormat(etype, CSR_CODE);
  if (format == SparseFormat::kCSR) return ascend::MappedCSR(graph->GetCSRMatrix(etype), ctx);
  if (format == SparseFormat::kCOO) return COOToCSR(ascend::MappedCOO(graph->GetCOOMatrix(etype), ctx));
  return CSRTranspose(ascend::MappedCSR(graph->GetCSCMatrix(etype), ctx));
}

uint64_t DoubleBits(double x) {
  if (x == 0.) return 0;
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

template <typename Id>
std::tuple<IdArray, IdArray, TypeArray> Walk(
    const HeteroGraphPtr& graph, IdArray seeds, const std::vector<Id>& path,
    const std::vector<FloatArray>& probabilities, double restart,
    FloatArray step_restart, double p = 1., double q = 1.) {
  const auto ctx = seeds->ctx;
  const int64_t steps = path.size(), count = seeds.NumElements();
  const bool has_restart = step_restart.defined() && !IsNullArray(step_restart);
  if (has_restart) {
    CHECK_EQ(step_restart->ndim, 1);
    CHECK_EQ(step_restart.NumElements(), steps);
    CHECK_EQ(step_restart->dtype.code, kDGLFloat);
    CHECK(step_restart->dtype.bits == 32 || step_restart->dtype.bits == 64);
    CHECK(step_restart->ctx == ctx || step_restart->ctx.device_type == kDGLCPU);
    if (step_restart->ctx != ctx) step_restart = step_restart.CopyTo(ctx);
  }
  CHECK(!path.empty() || graph->NumVertexTypes() == 1)
      << "An empty metapath requires an unambiguous starting node type";
  CHECK_EQ(probabilities.size(), graph->NumEdgeTypes());

  std::vector<Id> node_types(steps + 1, 0);
  std::vector<RandomWalkStep> descriptors;
  std::vector<CSRMatrix> relations(graph->NumEdgeTypes());
  std::vector<FloatArray> mapped_weights(probabilities.size());
  auto address = [](NDArray array) {
    return reinterpret_cast<uint64_t>(ascend::SparsePointer(array));
  };
  for (int64_t i = 0; i < steps; ++i) {
    const Id etype = path[i];
    CHECK(etype >= 0 && static_cast<uint64_t>(etype) < graph->NumEdgeTypes());
    const auto endpoints = graph->GetEndpointTypes(etype);
    if (i == 0) node_types[0] = endpoints.first;
    CHECK_EQ(node_types[i], endpoints.first) << "Invalid random walk metapath";
    node_types[i + 1] = endpoints.second;
    if (count == 0) continue;
    auto& csr = relations[etype];
    if (!csr.indptr.defined()) {
      csr = OutCSR(graph, etype, ctx);
      mapped_weights[etype] = runtime::AscendMappedArray(probabilities[etype], ctx);
    }
    const auto& weights = mapped_weights[etype];
    const bool weighted = !IsNullArray(weights);
    if (weighted) {
      CHECK(weights->ctx == ctx);
      CHECK_EQ(weights.NumElements(), csr.indices.NumElements());
      CHECK(weights->dtype.bits == 32 || weights->dtype.bits == 64);
    }
    descriptors.push_back({address(csr.indptr), address(csr.indices),
                           CSRHasData(csr) ? address(csr.data) : 0,
                           weighted ? address(weights) : 0, csr.num_rows,
                           weighted ? static_cast<uint32_t>(weights->dtype.bits) : 0,
                           csr.sorted, DoubleBits(p), DoubleBits(q)});
  }
  CHECK_LE(count, std::numeric_limits<int64_t>::max() / (steps + 1));
  auto traces = NDArray::Empty({count, steps + 1}, seeds->dtype, ctx);
  auto eids = NDArray::Empty({count, steps}, seeds->dtype, ctx);
  auto types = NDArray::FromVector(node_types, ctx);
  if (!count) return {traces, eids, types};
  const int64_t max_nodes = graph->NumVertices(node_types[0]);
  const uint32_t blocks = ascend::SparseBlockCount(ctx, count);
  const size_t bytes = descriptors.size() * sizeof(RandomWalkStep);
  runtime::Workspace<uint8_t> ws(runtime::DeviceAPI::Get(ctx), ctx, std::max<size_t>(bytes, 1));
  if (bytes) {
    ascend::CheckSparseLaunch(aclrtMemcpy(ws.get(), bytes, descriptors.data(), bytes,
                                          ACL_MEMCPY_HOST_TO_DEVICE), "random walk steps");
  }
  auto* rng = RandomEngine::ThreadLocal();
  uint64_t key = static_cast<uint32_t>(rng->RandInt32());
  key = (key << 32) | static_cast<uint32_t>(rng->RandInt32());
  auto status = NewIdArray(blocks, ctx, 32);
  auto stream = runtime::getCurrentAscendStream();
  ascend::CheckSparseLaunch(aclrtlaunch_random_walk(
      blocks, stream, ws.get(), ascend::SparsePointer(seeds),
      has_restart ? ascend::SparsePointer(step_restart) : nullptr,
      traces->data, eids->data, status->data, count, steps, max_nodes, key,
      DoubleBits(restart), has_restart ? step_restart->dtype.bits : 0,
      seeds->dtype.bits), "random walk");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "random walk");
  for (auto error : status.ToVector<int32_t>()) {
    CHECK_EQ(error, 0) << "Invalid node ID, transition weight or restart probability";
  }
  return {traces, eids, types};
}
}  // namespace

std::tuple<IdArray, IdArray, TypeArray> RandomWalkAscend(
    const HeteroGraphPtr& graph, IdArray seeds, TypeArray metapath,
    const std::vector<FloatArray>& probabilities, double restart,
    FloatArray step_restart) {
  ascend::CheckSparseLaunch(aclrtSetDevice(seeds->ctx.device_id), "random walk");
  CHECK(seeds->dtype == graph->DataType() && seeds->dtype == metapath->dtype);
  if (metapath->byte_offset) metapath = metapath.CopyTo({kDGLCPU, 0});
  if (seeds->dtype.bits == 32)
    return Walk(graph, seeds, metapath.ToVector<int32_t>(), probabilities, restart, step_restart);
  CHECK_EQ(seeds->dtype.bits, 64);
  return Walk(graph, seeds, metapath.ToVector<int64_t>(), probabilities, restart, step_restart);
}

std::pair<IdArray, IdArray> Node2vecAscend(
    const HeteroGraphPtr& graph, IdArray seeds, double p, double q,
    int64_t length, FloatArray weights) {
  CHECK(graph->NumVertexTypes() == 1 && graph->NumEdgeTypes() == 1);
  CHECK((seeds->ctx == graph->Context() || graph->IsPinned()) && seeds->dtype == graph->DataType());
  CHECK_GE(length, 0);
  CHECK(p > 0 && q > 0 && std::isfinite(p) && std::isfinite(q))
      << "Node2vec p and q must be positive and finite";
  ascend::CheckSparseLaunch(aclrtSetDevice(seeds->ctx.device_id), "node2vec");
  std::tuple<IdArray, IdArray, TypeArray> outputs;
  ATEN_ID_TYPE_SWITCH(seeds->dtype, Id, {
    outputs = Walk(graph, seeds, std::vector<Id>(length, 0), {weights},
                   0., NullArray(), p, q);
  });
  return {std::get<0>(outputs), std::get<1>(outputs)};
}
}  // namespace sampling
}  // namespace dgl
