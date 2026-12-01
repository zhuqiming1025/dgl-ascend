#ifdef DGL_USE_ASCEND
#include <limits>

#include "../array_op.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_range(
    uint32_t, aclrtStream, void*, uint64_t, uint64_t, uint32_t);

namespace dgl {
namespace aten {
namespace impl {
namespace {
template <typename Id>
IdArray MakeRange(Id low, Id high, DGLContext ctx) {
  CHECK_GE(high, low);
  const uint64_t length =
      static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
  CHECK_LE(length, std::numeric_limits<int64_t>::max() / sizeof(Id));
  auto result = NewIdArray(length, ctx, sizeof(Id) * 8);
  if (!length) return result;
  ascend::CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "Range device");
  ascend::CheckSparseLaunch(
      aclrtlaunch_range(
          ascend::SparseBlockCount(ctx, 1 + (length - 1) / 1024),
          runtime::getCurrentAscendStream(), ascend::SparsePointer(result),
          length, static_cast<uint64_t>(low), sizeof(Id)),
      "Range");
  return result;
}
}  // namespace

template <>
IdArray Range<kDGLAscend, int32_t>(int32_t low, int32_t high, DGLContext ctx) {
  return MakeRange(low, high, ctx);
}
template <>
IdArray Range<kDGLAscend, int64_t>(int64_t low, int64_t high, DGLContext ctx) {
  return MakeRange(low, high, ctx);
}
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
