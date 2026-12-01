#ifdef DGL_USE_ASCEND
#include <acl/acl.h>

#include <limits>

#include "../kernel_decl.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_csr_weighted(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, uint32_t,
    uint32_t);

namespace dgl {
namespace aten {
namespace {
std::pair<CSRMatrix, NDArray> WeightedCSR(
    const std::vector<CSRMatrix>& mats, const std::vector<NDArray>& weights,
    bool product) {
  const auto& first = mats.front();
  const int64_t cols = mats.back().num_cols;
  const auto ctx = first.indptr->ctx;
  const auto idtype = first.indptr->dtype;
  const auto dtype = weights.front()->dtype;
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  const auto stream = runtime::getCurrentAscendStream();
  CHECK_LE(cols, (std::numeric_limits<int64_t>::max() / 24) - 64);
  const int64_t stride = ((cols + 63) / 64) * 64;
  std::vector<int64_t> table{
      first.num_rows, cols, static_cast<int64_t>(mats.size()), product, stride};
  for (size_t i = 0; i < mats.size(); ++i) {
    const auto& mat = mats[i];
    CHECK_EQ(weights[i]->ndim, 1);
    CHECK(weights[i].IsContiguous());
    CHECK_EQ(weights[i]->shape[0], mat.indices->shape[0]);
    table.push_back(
        reinterpret_cast<intptr_t>(ascend::SparsePointer(mat.indptr)));
    table.push_back(
        reinterpret_cast<intptr_t>(ascend::SparsePointer(mat.indices)));
    table.push_back(
        CSRHasData(mat)
            ? reinterpret_cast<intptr_t>(ascend::SparsePointer(mat.data))
            : 0);
    table.push_back(
        reinterpret_cast<intptr_t>(ascend::SparsePointer(weights[i])));
  }
  const bool empty =
      product
          ? (!mats[0].indices.NumElements() || !mats[1].indices.NumElements())
          : std::all_of(mats.begin(), mats.end(), [](const CSRMatrix& m) {
              return m.indices.NumElements() == 0;
            });
  if (empty) {
    auto ptr = Full(0, first.num_rows + 1, idtype.bits, ctx);
    return {
        CSRMatrix(
            first.num_rows, cols, ptr, NewIdArray(0, ctx, idtype.bits),
            NullArray(idtype, ctx)),
        NDArray::Empty({0}, dtype, ctx)};
  }
  // Limit replicated workspace for very wide sparse matrices. Always keep
  // enough space for at least one row accumulator.
  const int64_t budget = 32 * 1024 * 1024;
  const uint32_t blocks = std::min<int64_t>(
      ascend::SparseBlockCount(ctx, first.num_rows),
      std::max<int64_t>(1, budget / (stride * 24)));
  auto args = VecToIdArray(table, 64, ctx);
  auto counts = NewIdArray(first.num_rows, ctx, 64);
  auto launch = [&](NDArray scratch, NDArray ptr, NDArray cols,
                    NDArray weights) {
    // All row-stamp tables form one contiguous prefix of the workspace.
    const size_t marker_bytes = static_cast<size_t>(stride * blocks) * sizeof(int64_t);
    ascend::CheckSparseLaunch(
        aclrtMemsetAsync(scratch->data, marker_bytes, 0xff, marker_bytes, stream),
        "initialize CSR accumulator stamps");
    CHECK_EQ(
        aclrtlaunch_csr_weighted(
            blocks, stream, args->data, scratch->data, counts->data,
            ascend::SparsePointer(ptr), ascend::SparsePointer(cols),
            ascend::SparsePointer(weights), idtype.bits, dtype.bits),
        ACL_SUCCESS);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  };
  launch(NewIdArray(stride * blocks, ctx, 64), {}, {}, {});
  auto offsets = CumSum(counts, true);
  const auto nnz = IndexSelect<int64_t>(offsets, first.num_rows);
  if (idtype.bits == 32) CHECK_LE(nnz, std::numeric_limits<int32_t>::max());
  auto indices = NDArray::Empty({nnz}, idtype, ctx);
  auto values = NDArray::Empty({nnz}, dtype, ctx);
  if (nnz)
    launch(NewIdArray(stride * blocks * 3, ctx, 64), offsets, indices, values);
  auto ptr = AsNumBits(offsets, idtype.bits);
  return {
      CSRMatrix(first.num_rows, cols, ptr, indices, NullArray(idtype, ctx)),
      values};
}
}  // namespace

template <int XPU, typename I, typename W>
std::pair<CSRMatrix, NDArray> CSRMM(
    const CSRMatrix& a, NDArray aw, const CSRMatrix& b, NDArray bw) {
  return WeightedCSR({a, b}, {aw, bw}, true);
}

template <int XPU, typename I, typename W>
std::pair<CSRMatrix, NDArray> CSRSum(
    const std::vector<CSRMatrix>& mats, const std::vector<NDArray>& weights) {
  return WeightedCSR(mats, weights, false);
}

#define INSTANTIATE(I, W)                                          \
  template std::pair<CSRMatrix, NDArray> CSRMM<kDGLAscend, I, W>(  \
      const CSRMatrix&, NDArray, const CSRMatrix&, NDArray);       \
  template std::pair<CSRMatrix, NDArray> CSRSum<kDGLAscend, I, W>( \
      const std::vector<CSRMatrix>&, const std::vector<NDArray>&)
INSTANTIATE(int32_t, float);
INSTANTIATE(int64_t, float);
INSTANTIATE(int32_t, double);
INSTANTIATE(int64_t, double);
#undef INSTANTIATE
}  // namespace aten
}  // namespace dgl
#endif
