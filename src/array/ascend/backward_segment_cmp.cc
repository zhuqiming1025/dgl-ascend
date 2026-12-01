#ifdef DGL_USE_ASCEND

#include "../kernel_decl.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_kernel_backward_segment_cmp(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, int64_t, int64_t,
    uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace {

void BackwardSegmentCmpAscend(NDArray feat, NDArray arg, NDArray out) {
  CHECK_GE(feat->ndim, 1);
  CHECK_EQ(feat->ndim, out->ndim);
  CHECK_EQ(feat->dtype, out->dtype);
  CHECK_EQ(arg->ndim, feat->ndim);
  for (int i = 0; i < feat->ndim; ++i) {
    CHECK_EQ(arg->shape[i], feat->shape[i]);
    if (i > 0) CHECK_EQ(out->shape[i], feat->shape[i]);
  }
  if (!feat.NumElements() || !out.NumElements()) return;
  const int64_t rows = feat->shape[0];
  const int64_t width = feat.NumElements() / rows;
  const auto ctx = feat->ctx;
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  auto stream = runtime::getCurrentAscendStream();
  ascend::CheckSparseLaunch(aclrtlaunch_kernel_backward_segment_cmp(
      ascend::SparseBlockCount(ctx, feat.NumElements()), stream,
      ascend::SparsePointer(feat), ascend::SparsePointer(arg), ascend::SparsePointer(out),
      rows, width, out->shape[0], arg->dtype.bits, feat->dtype.bits),
      "backward segment comparison");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize backward segment comparison");
}

}  // namespace

#define DEFINE_BACKWARD(Id, T)                                         \
  template <>                                                          \
  void BackwardSegmentCmp<kDGLAscend, Id, T>(                           \
      NDArray feat, NDArray arg, NDArray out) {                         \
    BackwardSegmentCmpAscend(feat, arg, out);                           \
  }
DEFINE_BACKWARD(int32_t, uint16_t)
DEFINE_BACKWARD(int32_t, float)
DEFINE_BACKWARD(int32_t, double)
DEFINE_BACKWARD(int64_t, uint16_t)
DEFINE_BACKWARD(int64_t, float)
DEFINE_BACKWARD(int64_t, double)
#undef DEFINE_BACKWARD

}  // namespace aten
}  // namespace dgl
#endif
