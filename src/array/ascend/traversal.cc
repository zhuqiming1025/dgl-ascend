#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#include <dgl/base_heterograph.h>
#include <dgl/packed_func_ext.h>
#include <dgl/runtime/registry.h>

#include <algorithm>
#include <numeric>
#include <limits>

#include "../array_op.h"
#include "sparse_launch.h"
#include "bfs_sparse.h"

extern "C" uint32_t aclrtlaunch_topological_frontiers(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, int64_t,
    uint32_t);
extern "C" uint32_t aclrtlaunch_dfs_frontiers(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, int64_t, int64_t, uint32_t, uint32_t);
extern "C" uint32_t aclrtlaunch_bfs_validate_indptr(
    uint32_t, aclrtStream, void*, void*, int64_t, int64_t, uint32_t);
extern "C" uint32_t aclrtlaunch_bfs_sparse(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t);
extern "C" uint32_t aclrtlaunch_rcmk_degrees(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, uint32_t);
extern "C" uint32_t aclrtlaunch_rcmk_order(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, int64_t,
    uint32_t);
namespace dgl {
namespace aten {
namespace impl {

namespace {
CSRMatrix SymmetricAdjacency(const HeteroGraphPtr& graph) {
  CHECK_EQ(graph->NumEdgeTypes(), 1U);
  CHECK_EQ(graph->NumVertexTypes(), 1U);
  const auto format = graph->SelectFormat(0, COO_CODE);
  COOMatrix coo;
  if (format == SparseFormat::kCOO)
    coo = graph->GetCOOMatrix(0);
  else {
    auto compressed = format == SparseFormat::kCSC ? graph->GetCSCMatrix(0)
                                                   : graph->GetCSRMatrix(0);
    coo = CSRToCOO(compressed, false);
  }
  if (coo.row->dtype.bits == 32 && coo.row.NumElements() > INT32_MAX / 2) {
    coo.row = aten::AsNumBits(coo.row, 64);
    coo.col = aten::AsNumBits(coo.col, 64);
  }
  auto symmetric = COOMatrix(
      coo.num_rows, coo.num_cols, aten::Concat({coo.row, coo.col}),
      aten::Concat({coo.col, coo.row}));
  return COOToCSR(COOCoalesce(symmetric).first);
}

IdArray Rcmk(const HeteroGraphPtr& graph) {
  const auto ctx = graph->Context();
  const auto nodes = graph->NumVertices(0);
  const auto bits = graph->DataType().bits;
  if (nodes == 0) return NewIdArray(0, ctx, bits);
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "RCMK");
  const auto csr = SymmetricAdjacency(graph);
  const auto csr_bits = csr.indptr->dtype.bits;
  const auto stream = runtime::getCurrentAscendStream();
  auto degree = NewIdArray(nodes, ctx, 64);
  auto order = NewIdArray(nodes, ctx, csr_bits);
  auto seen = aten::Full(0, nodes, 32, ctx);
  ascend::CheckSparseLaunch(
      aclrtlaunch_rcmk_degrees(
          ascend::SparseBlockCount(ctx, nodes), stream,
          ascend::SparsePointer(csr.indptr), ascend::SparsePointer(csr.indices),
          degree->data, nodes, csr_bits),
      "RCMK degrees");
  auto seeds = aten::Sort(degree).second;
  ascend::CheckSparseLaunch(
      aclrtlaunch_rcmk_order(
          1, stream, ascend::SparsePointer(csr.indptr),
          ascend::SparsePointer(csr.indices), degree->data, seeds->data,
          seen->data, order->data, nodes, csr_bits),
      "reverse Cuthill-McKee");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "RCMK");
  return aten::AsNumBits(order, bits);
}
}  // namespace

DGL_REGISTER_GLOBAL("transform._CAPI_DGLRCMKAscend")
    .set_body([](runtime::DGLArgs args, runtime::DGLRetValue* rv) {
      HeteroGraphRef graph = args[0];
      *rv = Rcmk(graph.sptr());
    });

Frontiers SparseBFS(const CSRMatrix& csr, IdArray source, bool edges) {
  const auto ctx = csr.indptr->ctx;
  CHECK_EQ(source->ctx, ctx);
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "BFS");
  const auto stream = runtime::getCurrentAscendStream();
  const int64_t nodes = csr.num_rows, nnz = csr.indices.NumElements();
  const int64_t seeds = source.NumElements();
  const uint32_t bits = source->dtype.bits;
  const uint32_t blocks = ascend::SparseBlockCount(ctx, nodes);
  auto valid = NewIdArray(blocks, ctx, 32);
  ascend::CheckSparseLaunch(aclrtlaunch_bfs_validate_indptr(
      blocks, stream, ascend::SparsePointer(csr.indptr), valid->data, nodes,
      nnz, bits), "BFS indptr validation");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "BFS");
  for (int32_t code : valid.ToVector<int32_t>())
    CHECK_EQ(code, 0) << "BFS invalid indptr, class=" << code;

  const auto reachable = std::min(nodes, nnz);
  CHECK_LE(seeds, std::numeric_limits<int64_t>::max() - reachable);
  const int64_t limit = seeds + reachable;
  int64_t capacity = seeds + std::min<int64_t>(reachable, 256);
  auto state = NewIdArray(3, ctx);
  for (;;) {
    int64_t slots = 2;
    while (slots / 2 < std::min(capacity, nodes)) {
      CHECK_LE(slots, std::numeric_limits<int64_t>::max() / 2);
      slots *= 2;
    }
    auto visited = NewIdArray(slots, ctx, bits);
    auto queue = NewIdArray(capacity, ctx, bits);
    auto ids = edges ? NewIdArray(capacity - seeds, ctx, bits) : queue;
    auto sections = NewIdArray(capacity - seeds + 1, ctx);
    ascend::CheckSparseLaunch(aclrtMemsetAsync(
        visited->data, visited.GetSize(), 0xff, visited.GetSize(), stream), "BFS visited");
    ascend::CheckSparseLaunch(aclrtlaunch_bfs_sparse(
        1, stream, ascend::SparsePointer(csr.indptr), ascend::SparsePointer(csr.indices),
        edges && CSRHasData(csr) ? ascend::SparsePointer(csr.data) : nullptr,
        ascend::SparsePointer(source), visited->data, queue->data,
        edges ? ids->data : nullptr, sections->data, state->data, nodes, seeds,
        capacity, slots, bits, edges), "BFS");
    ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "BFS");
    auto counts = state.ToVector<int64_t>();
    if (counts[0] == -1) {
      CHECK_LT(capacity, limit);
      capacity += std::min(capacity, limit - capacity);
      continue;
    }
    CHECK_EQ(counts[0], 0) << "BFS invalid source or column, class=" << counts[0];
    Frontiers output;
    output.ids = ids.CreateView({counts[1]}, ids->dtype);
    output.sections = sections.CreateView({counts[2]}, sections->dtype);
    output.tags = NullArray();
    return output;
  }
}

template <DGLDeviceType XPU, typename I>
Frontiers TopologicalNodesFrontiers(const CSRMatrix& csr) {
  const auto ctx = csr.indptr->ctx;
  const auto n = csr.num_rows;
  Frontiers out;
  out.ids = NewIdArray(n, ctx, sizeof(I) * 8);
  out.sections = NewIdArray(n, ctx);
  if (!n) return out;
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  auto stream = runtime::getCurrentAscendStream();
  auto degrees = NewIdArray(n, ctx);
  ascend::CheckSparseLaunch(aclrtMemsetAsync(
      degrees->data, degrees.GetSize(), 0, degrees.GetSize(), stream), "topological degrees");
  auto count = NewIdArray(1, ctx);
  CHECK_EQ(
      aclrtlaunch_topological_frontiers(
          1, stream, ascend::SparsePointer(csr.indptr),
          ascend::SparsePointer(csr.indices), out.ids->data, out.sections->data,
          degrees->data, count->data, n, sizeof(I) * 8),
      ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  auto depth = aten::IndexSelect<int64_t>(count, 0);
  CHECK_GE(depth, 0)
      << "Error in topological traversal: loop detected in the given graph.";
  out.sections = out.sections.CreateView({depth}, out.sections->dtype);
  return out;
}

template <DGLDeviceType XPU, typename I>
Frontiers DGLDFSLabeledEdges(
    const CSRMatrix& csr, IdArray source, bool reverse, bool nontree,
    bool labels) {
  const auto ctx = csr.indptr->ctx;
  CHECK_EQ(source->ctx, ctx);
  CHECK_EQ(source->ndim, 1);
  const auto n = csr.num_rows, seeds = source->shape[0];
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  auto stream = runtime::getCurrentAscendStream();
  auto work = NewIdArray(3 * n, ctx);
  auto lengths = NewIdArray(seeds, ctx);
  auto launch = [&](void* ids, void* tags, void* cursor) {
    if (n) ascend::CheckSparseLaunch(aclrtMemsetAsync(
        work->data, work.GetSize(), 0xff, n * sizeof(int64_t), stream), "DFS visited");
    CHECK_EQ(
        aclrtlaunch_dfs_frontiers(
            1, stream, ascend::SparsePointer(csr.indptr),
            ascend::SparsePointer(csr.indices),
            CSRHasData(csr) ? ascend::SparsePointer(csr.data) : nullptr,
            ascend::SparsePointer(source), ids, tags, cursor, work->data,
            lengths->data, n, seeds, sizeof(I) * 8, reverse | (nontree << 1)),
        ACL_SUCCESS);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  };
  if (seeds) launch(nullptr, nullptr, nullptr);
  auto sizes = lengths.ToVector<int64_t>();
  int64_t depth = 0;
  for (auto s : sizes) {
    CHECK_GE(s, 0) << "DFS source out of range";
    depth = std::max(depth, s);
  }
  // A length-L trace contributes one edge to each of the first L frontiers.
  std::vector<int64_t> sections(depth + 1, 0);
  for (auto s : sizes) {
    ++sections[0];
    --sections[s];
  }
  sections.resize(depth);
  std::partial_sum(sections.begin(), sections.end(), sections.begin());
  Frontiers out;
  out.sections = VecToIdArray(sections, 64, ctx);
  int64_t total = 0;
  for (auto& s : sections) {
    auto begin = total;
    total += s;
    s = begin;
  }
  out.ids = NewIdArray(total, ctx, sizeof(I) * 8);
  if (labels) out.tags = NewIdArray(total, ctx);
  if (total) {
    auto cursor = VecToIdArray(sections, 64, ctx);
    launch(out.ids->data, labels ? out.tags->data : nullptr, cursor->data);
  }
  return out;
}

template <DGLDeviceType XPU, typename I>
Frontiers DGLDFSEdges(const CSRMatrix& csr, IdArray source) {
  return DGLDFSLabeledEdges<XPU, I>(csr, source, false, false, false);
}

#define INSTANTIATE(I)                                         \
  template Frontiers TopologicalNodesFrontiers<kDGLAscend, I>( \
      const CSRMatrix&);                                       \
  template Frontiers DGLDFSLabeledEdges<kDGLAscend, I>(        \
      const CSRMatrix&, IdArray, bool, bool, bool);            \
  template Frontiers DGLDFSEdges<kDGLAscend, I>(const CSRMatrix&, IdArray)
INSTANTIATE(int32_t);
INSTANTIATE(int64_t);
#undef INSTANTIATE
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
