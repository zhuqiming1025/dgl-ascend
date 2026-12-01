#include "index_select.h"

#include <vector>

#include "../../runtime/ascend/host_memory.h"
#include "index_select_tiling.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_index_select_rows(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*);

namespace dgl {
namespace aten {
namespace ascend {

void CopyIndexedRows(NDArray src, IdArray index, NDArray dst, bool scatter) {
  const auto linear = scatter ? src : dst;
  const auto indexed = scatter ? dst : src;
  const auto ctx = index->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  CHECK_SAME_CONTEXT(linear, index);
  CHECK(indexed->ctx == ctx || indexed->ctx.device_type == kDGLCPU);
  CHECK_SAME_DTYPE(src, dst);
  CHECK((!src.NumElements() || src.IsContiguous()) &&
        (!dst.NumElements() || dst.IsContiguous()) && index.IsContiguous());
  CHECK_EQ(src->dtype.lanes, 1);
  CHECK(
      src->dtype.bits == 8 || src->dtype.bits == 16 || src->dtype.bits == 32 ||
      src->dtype.bits == 64);
  CHECK(
      index->dtype.code == kDGLInt &&
      (index->dtype.bits == 32 || index->dtype.bits == 64));
  CHECK_EQ(index->ndim, 1);
  CHECK_GE(src->ndim, 1);
  CHECK_EQ(src->ndim, dst->ndim);
  CHECK(std::equal(src->shape + 1, src->shape + src->ndim, dst->shape + 1));
  const auto rows = index.NumElements();
  CHECK_EQ(linear->shape[0], rows);
  if (!rows) return;
  CHECK_GT(indexed->shape[0], 0) << "Index out of range.";
  const IndexSelectTiling t{
      rows,
      indexed->shape[0],
      linear.NumElements() / rows,
      index->dtype.bits / 8u,
      src->dtype.bits / 8u,
      scatter};
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set index select device");
  auto mapped = indexed.NumElements() ? runtime::AscendMappedArray(indexed, ctx) : indexed;
  void* values = SparsePointer(mapped);
  const auto blocks = SparseBlockCount(ctx, (rows - 1) / 32 + 1);
  auto device = runtime::DeviceAPI::Get(ctx);
  runtime::Workspace<void> tiling(device, ctx, sizeof(t));
  runtime::Workspace<void> status(device, ctx, blocks * sizeof(int32_t));
  const auto stream = runtime::getCurrentAscendStream();
  CheckSparseLaunch(
      aclrtMemcpy(
          tiling.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
      "copy index select tiling");
  CheckSparseLaunch(
      aclrtlaunch_index_select_rows(
          blocks, stream, scatter ? SparsePointer(src) : values,
          SparsePointer(index), scatter ? values : SparsePointer(dst),
          status.get(), tiling.get()),
      "index select");
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize index select");
  std::vector<int32_t> flags(blocks);
  const size_t bytes = flags.size() * sizeof(int32_t);
  CheckSparseLaunch(
      aclrtMemcpy(
          flags.data(), bytes, status.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
      "read index bounds");
  CHECK(std::find(flags.begin(), flags.end(), 1) == flags.end())
      << "Index out of range.";
}

NDArray GatherIndexedRows(NDArray array, IdArray index) {
  CHECK_GE(array->ndim, 1);
  std::vector<int64_t> shape(array->shape, array->shape + array->ndim);
  shape[0] = index.NumElements();
  auto out = NDArray::Empty(shape, array->dtype, index->ctx);
  CopyIndexedRows(array, index, out, false);
  return out;
}

}  // namespace ascend
namespace impl {

template <DGLDeviceType XPU, typename DType>
DType IndexSelect(NDArray array, int64_t index) {
  CHECK(array->ctx.device_type == kDGLAscend)
      << "Expected Ascend device context";
  const auto* data = static_cast<const DType*>(ascend::SparsePointer(array));
  DType ret = 0;
  auto device = runtime::DeviceAPI::Get(array->ctx);
  device->CopyDataFromTo(
      data + index, 0, &ret, 0, sizeof(DType), array->ctx,
      DGLContext{kDGLCPU, 0}, array->dtype);
  return ret;
}

template int32_t IndexSelect<kDGLAscend, int32_t>(NDArray, int64_t);
template int64_t IndexSelect<kDGLAscend, int64_t>(NDArray, int64_t);
template float IndexSelect<kDGLAscend, float>(NDArray, int64_t);
template double IndexSelect<kDGLAscend, double>(NDArray, int64_t);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
