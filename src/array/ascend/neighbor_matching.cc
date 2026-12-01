#ifdef DGL_USE_ASCEND

#include <dgl/random.h>

#include "../../geometry/geometry_op.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_neighbor_matching(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*,
    int64_t, uint64_t, uint32_t, uint32_t);

namespace dgl {
namespace geometry {
namespace impl {
namespace {

void Match(const aten::CSRMatrix& csr, NDArray weight, IdArray result) {
  using namespace aten::ascend;
  const auto ctx = result->ctx;
  const int64_t nodes = result->shape[0];
  if (!nodes) return;
  CHECK_EQ(csr.num_rows, nodes);
  CHECK_EQ(csr.num_cols, nodes);
  CHECK_EQ(result->dtype, csr.indices->dtype);
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  const auto seed = RandomEngine::ThreadLocal()->RandInt<uint64_t>(UINT64_MAX);
  auto order = aten::Range(0, nodes, result->dtype.bits, ctx);
  auto stream = runtime::getCurrentAscendStream();
  CheckSparseLaunch(aclrtMemsetAsync(SparsePointer(result), result.GetSize(),
      0xff, result.GetSize(), stream), "initialize unmatched labels");
  CheckSparseLaunch(aclrtlaunch_neighbor_matching(1, stream, SparsePointer(csr.indptr),
      SparsePointer(csr.indices), aten::CSRHasData(csr) ? SparsePointer(csr.data) : nullptr,
      SparsePointer(weight), SparsePointer(result), order->data, nodes, seed, result->dtype.bits,
      weight.defined() ? weight->dtype.bits : 0), "neighbor matching");
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize neighbor matching");
}
}  // namespace

template <DGLDeviceType XPU, typename FloatType, typename IdType>
void WeightedNeighborMatching(const aten::CSRMatrix& csr, const NDArray weight, IdArray result) {
  Match(csr, weight, result);
}
template <DGLDeviceType XPU, typename IdType>
void NeighborMatching(const aten::CSRMatrix& csr, IdArray result) {
  Match(csr, {}, result);
}
#define WEIGHTED(T, I) template void WeightedNeighborMatching<kDGLAscend, T, I>( \
    const aten::CSRMatrix&, const NDArray, IdArray)
WEIGHTED(float, int32_t);
WEIGHTED(float, int64_t);
WEIGHTED(double, int32_t);
WEIGHTED(double, int64_t);
#undef WEIGHTED
template void NeighborMatching<kDGLAscend, int32_t>(const aten::CSRMatrix&, IdArray);
template void NeighborMatching<kDGLAscend, int64_t>(const aten::CSRMatrix&, IdArray);

}  // namespace impl
}  // namespace geometry
}  // namespace dgl
#endif
