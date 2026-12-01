#ifdef DGL_USE_ASCEND

#include "../arith.h"
#include "../array_op.h"
#include "binary_elewise_tiling.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_binary_elewise_i32(
    uint32_t, aclrtStream, void*, void*, void*, uint64_t, int64_t, uint32_t, uint32_t);
extern "C" uint32_t aclrtlaunch_binary_elewise_i64(
    uint32_t, aclrtStream, void*, void*, void*, uint64_t, int64_t, uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace impl {
namespace {

using ascend::BinaryOp;
using ascend::BinaryOperands;

IdArray LaunchBinary(IdArray array, IdArray other, int64_t scalar,
                     BinaryOperands operands, BinaryOp op) {
  const int64_t length = array->shape[0];
  auto ctx = array->ctx;
  auto out = NewIdArray(length, ctx, array->dtype.bits);
  if (length == 0) return out;

  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "aclrtSetDevice");
  auto stream = runtime::getCurrentAscendStream();
  const uint32_t blocks =
      ascend::SparseBlockCount(ctx, 1 + (length - 1) / ascend::kBinaryTile);
  auto kernel = array->dtype.bits == 32 ? aclrtlaunch_binary_elewise_i32
                                        : aclrtlaunch_binary_elewise_i64;
  ascend::CheckSparseLaunch(
      kernel(blocks, stream, ascend::SparsePointer(array), ascend::SparsePointer(other),
             ascend::SparsePointer(out), length, scalar, static_cast<uint32_t>(operands),
             static_cast<uint32_t>(op)), "binary_elewise");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "binary_elewise sync");
  return out;
}

}  // namespace

#define DEFINE_BINARY(type, op)                                            \
  template <>                                                              \
  IdArray BinaryElewise<kDGLAscend, type, arith::op>(IdArray a, IdArray b) { \
    CHECK_EQ(a->shape[0], b->shape[0]);                                     \
    return LaunchBinary(a, b, 0, BinaryOperands::Arrays, BinaryOp::op);     \
  }                                                                        \
  template <>                                                              \
  IdArray BinaryElewise<kDGLAscend, type, arith::op>(IdArray a, type b) {   \
    return LaunchBinary(a, {}, b, BinaryOperands::ScalarRight, BinaryOp::op); \
  }                                                                        \
  template <>                                                              \
  IdArray BinaryElewise<kDGLAscend, type, arith::op>(type a, IdArray b) {   \
    return LaunchBinary(b, {}, a, BinaryOperands::ScalarLeft, BinaryOp::op); \
  }

#define DEFINE_BOTH_WIDTHS(op) DEFINE_BINARY(int32_t, op) DEFINE_BINARY(int64_t, op)
DEFINE_BOTH_WIDTHS(Add)
DEFINE_BOTH_WIDTHS(Sub)
DEFINE_BOTH_WIDTHS(Mul)
DEFINE_BOTH_WIDTHS(Div)
DEFINE_BOTH_WIDTHS(Mod)
DEFINE_BOTH_WIDTHS(LT)
DEFINE_BOTH_WIDTHS(GT)
DEFINE_BOTH_WIDTHS(LE)
DEFINE_BOTH_WIDTHS(GE)
DEFINE_BOTH_WIDTHS(EQ)
DEFINE_BOTH_WIDTHS(NE)
#undef DEFINE_BOTH_WIDTHS
#undef DEFINE_BINARY

}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif  // DGL_USE_ASCEND
