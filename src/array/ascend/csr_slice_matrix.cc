#ifdef DGL_USE_ASCEND
#include <limits>

#include "../array_op.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_csr_slice_matrix(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, int64_t, int64_t, int64_t, uint32_t);

namespace dgl {
namespace aten {
namespace impl {

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceMatrix(CSRMatrix csr, IdArray rows, IdArray cols) {
  const auto ctx = rows->ctx;
  const auto bits = rows->dtype.bits;
  const int64_t nr = rows.NumElements(), nc = cols.NumElements();
  CHECK_LE(nc, std::numeric_limits<IdType>::max());
  if (!nr) {
    return CSRMatrix(0, nc, aten::Full(0, 1, bits, ctx), NewIdArray(0, ctx, bits),
                     NewIdArray(0, ctx, bits), csr.sorted);
  }
  auto lookup = aten::Full(-1, csr.num_cols, bits, ctx);
  if (nc) aten::Scatter_(cols, aten::Range(0, nc, bits, ctx), lookup);
  const auto blocks = ascend::SparseBlockCount(ctx, nr);
  auto counts = NewIdArray(nr, ctx, 64);
  auto flags = NewIdArray(blocks, ctx, 32);
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "slice CSR matrix");
  const auto stream = runtime::getCurrentAscendStream();
  auto launch = [&](IdArray offsets, IdArray indices, IdArray data) {
    ascend::CheckSparseLaunch(aclrtlaunch_csr_slice_matrix(
        blocks, stream, ascend::SparsePointer(csr.indptr), ascend::SparsePointer(csr.indices),
        CSRHasData(csr) ? ascend::SparsePointer(csr.data) : nullptr,
        ascend::SparsePointer(rows), ascend::SparsePointer(lookup),
        ascend::SparsePointer(offsets), counts->data, flags->data,
        ascend::SparsePointer(indices), ascend::SparsePointer(data), nr, csr.num_rows,
        csr.num_cols, bits), "slice CSR matrix");
    ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize CSR slice");
  };
  launch({}, {}, {});
  for (auto invalid : flags.ToVector<int32_t>()) CHECK_EQ(invalid, 0) << "Invalid row index";
  auto offsets = aten::CumSum(counts, true);
  const auto total = aten::IndexSelect<int64_t>(offsets, nr);
  CHECK_LE(total, std::numeric_limits<IdType>::max());
  auto indices = NewIdArray(total, ctx, bits), data = NewIdArray(total, ctx, bits);
  if (total) launch(offsets, indices, data);
  return CSRMatrix(nr, nc, aten::AsNumBits(offsets, bits), indices, data, csr.sorted);
}

template CSRMatrix CSRSliceMatrix<kDGLAscend, int32_t>(CSRMatrix, IdArray, IdArray);
template CSRMatrix CSRSliceMatrix<kDGLAscend, int64_t>(CSRMatrix, IdArray, IdArray);
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
