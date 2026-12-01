#ifdef DGL_USE_ASCEND

#include "../kernel_decl.h"
#include "segment_reduce_dtype.h"
#include "sparse_launch.h"

#define DECLARE_REDUCER(op)                                                  \
  extern "C" uint32_t aclrtlaunch_segment_reduce_##op(                       \
      uint32_t, aclrtStream, void*, void*, void*, void*, int64_t, int64_t,    \
      uint32_t, uint32_t)
DECLARE_REDUCER(sum);
DECLARE_REDUCER(max);
DECLARE_REDUCER(min);
#undef DECLARE_REDUCER

namespace dgl {
namespace aten {
namespace {

void SegmentReduceAscend(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg) {
  CHECK(op == "sum" || op == "max" || op == "min") << "Unsupported reduce function " << op;
  CHECK_EQ(offsets->ndim, 1);
  CHECK_GE(feat->ndim, 1);
  CHECK_EQ(feat->ndim, out->ndim);
  CHECK_EQ(feat->dtype, out->dtype);
  CHECK_EQ(offsets->shape[0], out->shape[0] + 1);
  for (int i = 1; i < feat->ndim; ++i) CHECK_EQ(feat->shape[i], out->shape[i]);
  if (op != "sum") {
    CHECK(arg.defined());
    CHECK_EQ(arg->ctx, out->ctx);
    CHECK_EQ(arg->dtype, offsets->dtype);
    CHECK(arg.IsContiguous() && arg->ndim == out->ndim);
    CHECK_EQ(arg.NumElements(), out.NumElements());
  }
  const int64_t length = out.NumElements();
  if (!length) return;

  const auto ctx = feat->ctx;
  const auto kernel = op == "sum" ? aclrtlaunch_segment_reduce_sum :
                      op == "max" ? aclrtlaunch_segment_reduce_max : aclrtlaunch_segment_reduce_min;
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  auto stream = runtime::getCurrentAscendStream();
  ascend::CheckSparseLaunch(kernel(ascend::SparseBlockCount(ctx, length), stream,
      ascend::SparsePointer(offsets), ascend::SparsePointer(feat), ascend::SparsePointer(out),
      op == "sum" ? nullptr : ascend::SparsePointer(arg), length, length / out->shape[0],
      offsets->dtype.bits, static_cast<uint32_t>(ReduceFeatureType(
          feat->dtype.bits, feat->dtype.code == kDGLBfloat))), "segment reduce");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize segment reduce");
}

}  // namespace

#define DEFINE_REDUCER(Id, T)                                                    \
  template <>                                                                     \
  void SegmentReduce<kDGLAscend, Id, T>(const std::string& op, NDArray feat,       \
      NDArray offsets, NDArray out, NDArray arg) {                                \
    SegmentReduceAscend(op, feat, offsets, out, arg);                             \
  }
DEFINE_REDUCER(int32_t, uint16_t)
DEFINE_REDUCER(int32_t, float)
DEFINE_REDUCER(int32_t, double)
DEFINE_REDUCER(int64_t, uint16_t)
DEFINE_REDUCER(int64_t, float)
DEFINE_REDUCER(int64_t, double)
#undef DEFINE_REDUCER

}  // namespace aten
}  // namespace dgl
#endif
