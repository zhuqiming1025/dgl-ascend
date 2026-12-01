#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "sparse_launch.h"
#define ASCEND_CALL(func)                                                \
  {                                                                      \
    aclError e = (func);                                                 \
    CHECK(e == ACL_SUCCESS) << "Ascend Error, code: " << e;              \
  }

#ifndef ACLRT_LAUNCH_KERNEL
#define ACLRT_LAUNCH_KERNEL(kernel_func) aclrtlaunch_##kernel_func
#endif

extern "C" uint32_t aclrtlaunch_csr_slice_range(
    uint32_t, aclrtStream, void*, void*, int64_t, int64_t, uint32_t);
extern "C" uint32_t aclrtlaunch_csr_slice_prefix(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, int64_t, int64_t,
    uint32_t);
extern "C" uint32_t aclrtlaunch_csr_slice_copy(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, uint32_t);

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}
}
#endif

#include <dgl/array.h>
#include <dgl/runtime/device_api.h>
#include "../array_op.h"

namespace dgl {
namespace aten {
namespace impl {

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, int64_t start, int64_t end) {
#ifdef DGL_USE_ASCEND
  auto ctx = csr.indptr->ctx;
  CHECK(ctx.device_type == kDGLAscend);

  const int64_t num_rows = end - start;
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  const auto stream = runtime::getCurrentAscendStream();
  const int64_t base = aten::IndexSelect<int64_t>(csr.indptr, start);
  const int64_t limit = aten::IndexSelect<int64_t>(csr.indptr, end);
  CHECK(base >= 0 && base <= limit && limit <= csr.indices.NumElements());
  const int64_t nnz = limit - base;
  auto ret_indptr = NewIdArray(num_rows + 1, ctx, csr.indptr->dtype.bits);
  ASCEND_CALL(aclrtlaunch_csr_slice_range(
      ascend::SparseBlockCount(ctx, num_rows + 1), stream,
      ascend::SparsePointer(csr.indptr), ret_indptr->data, start, num_rows,
      csr.indptr->dtype.bits));
  ASCEND_CALL(aclrtSynchronizeStream(stream));

  // indices and data use CreateView (zero-copy on NPU)
  IdArray ret_indices = csr.indices.CreateView(
      {nnz}, csr.indices->dtype, base * sizeof(IdType));
  IdArray ret_data;
  if (CSRHasData(csr))
    ret_data = csr.data.CreateView(
        {nnz}, csr.data->dtype, base * sizeof(IdType));
  else
    ret_data = aten::Range(
        base, base + nnz, csr.indptr->dtype.bits, ctx);

  return CSRMatrix(
      num_rows, csr.num_cols, ret_indptr, ret_indices, ret_data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(CSRMatrix, int64_t, int64_t);

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, NDArray rows) {
#ifdef DGL_USE_ASCEND
  const auto ctx = rows->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  CHECK_EQ(rows->ndim, 1);
  CHECK_SAME_CONTEXT(rows, csr.indptr);
  const int64_t count = rows.NumElements();
  const uint32_t bits = rows->dtype.bits;
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  const auto stream = runtime::getCurrentAscendStream();
  auto offsets = NewIdArray(count + 1, ctx, bits);
  ASCEND_CALL(aclrtlaunch_csr_slice_prefix(
      1, stream, ascend::SparsePointer(csr.indptr), ascend::SparsePointer(rows),
      offsets->data, count, csr.num_rows, csr.indices.NumElements(), bits));
  ASCEND_CALL(aclrtSynchronizeStream(stream));
  const int64_t total = aten::IndexSelect<int64_t>(offsets, count);
  CHECK_NE(total, -1) << "CSRSliceRows: row or CSR range out of bounds";
  CHECK_GE(total, 0) << "CSRSliceRows: selected edge count exceeds ID dtype";
  auto indices = NewIdArray(total, ctx, bits);
  auto data = NewIdArray(total, ctx, bits);
  if (total) {
    const auto blocks = ascend::SparseBlockCount(ctx, total);
    ASCEND_CALL(aclrtlaunch_csr_slice_copy(
        blocks, stream, ascend::SparsePointer(csr.indptr),
        ascend::SparsePointer(csr.indices),
        CSRHasData(csr) ? ascend::SparsePointer(csr.data) : nullptr,
        ascend::SparsePointer(rows), offsets->data, indices->data, data->data,
        count, total, bits));
    ASCEND_CALL(aclrtSynchronizeStream(stream));
  }
  return CSRMatrix(count, csr.num_cols, offsets, indices, data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(CSRMatrix, NDArray);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(CSRMatrix, NDArray);

}  // namespace impl
}  // namespace aten
}  // namespace dgl

