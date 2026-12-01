#ifdef DGL_USE_ASCEND
#include <cstring>

#include "../array_op.h"
#include "sparse_launch.h"
#include "sparse_structure.h"

extern "C" uint32_t aclrtlaunch_csr_gather_data(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, uint64_t, uint32_t,
    uint32_t);

namespace dgl {
namespace aten {
namespace impl {

template <DGLDeviceType XPU, typename IdType, typename DType>
NDArray CSRGetData(
    CSRMatrix csr, NDArray rows, NDArray cols, bool return_eids,
    NDArray weights, DType filler) {
  auto ids = ascend::GetData(csr, rows, cols);
  if (return_eids && filler == static_cast<DType>(-1)) return ids;
  if (!return_eids) {
    CHECK_EQ(weights->dtype, DGLDataTypeTraits<DType>::dtype);
    CHECK_SAME_CONTEXT(weights, rows);
  }
  const auto dtype = return_eids ? ids->dtype : weights->dtype;
  const auto ctx = rows->ctx;
  const int64_t n = ids.NumElements();
  auto result = NDArray::Empty({n}, dtype, ctx);
  if (!n) return result;

  uint64_t bits = 0;
  std::memcpy(&bits, &filler, sizeof(filler));
  auto stream = runtime::getCurrentAscendStream();
  ascend::CheckSparseLaunch(
      aclrtlaunch_csr_gather_data(
          ascend::SparseBlockCount(ctx, n), stream, ascend::SparsePointer(ids),
          return_eids ? nullptr : ascend::SparsePointer(weights),
          ascend::SparsePointer(result), n, bits, ids->dtype.bits, dtype.bits),
      "CSRGetData gather");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize CSRGetData");
  return result;
}

// Explicit instantiations for the 6-arg version (return_eids=true, IdType=DType)
template NDArray CSRGetData<kDGLAscend, int32_t, int32_t>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, int32_t);
template NDArray CSRGetData<kDGLAscend, int64_t, int64_t>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, int64_t);

// Explicit instantiations for weighted version (return_eids=false, DType=float/double)
template NDArray CSRGetData<kDGLAscend, int32_t, float>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, float);
template NDArray CSRGetData<kDGLAscend, int64_t, float>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, float);
template NDArray CSRGetData<kDGLAscend, int32_t, double>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, double);
template NDArray CSRGetData<kDGLAscend, int64_t, double>(
    CSRMatrix, NDArray, NDArray, bool, NDArray, double);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
