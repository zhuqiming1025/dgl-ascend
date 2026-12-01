#ifdef DGL_USE_ASCEND
#include "../array_op.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_as_num_bits_i32_to_i64(
    uint32_t, aclrtStream, void*, void*, uint64_t);
extern "C" uint32_t aclrtlaunch_as_num_bits_i64_to_i32(
    uint32_t, aclrtStream, void*, void*, uint64_t);

namespace dgl {
namespace aten {
namespace impl {

namespace {
IdArray ConvertIds(IdArray arr, uint8_t bits) {
  const int64_t length = arr->shape[0];
  auto result = NewIdArray(length, arr->ctx, bits);
  if (length == 0) return result;
  ascend::CheckSparseLaunch(
      aclrtSetDevice(arr->ctx.device_id), "AsNumBits device");
  auto kernel = bits == 32 ? aclrtlaunch_as_num_bits_i64_to_i32
                           : aclrtlaunch_as_num_bits_i32_to_i64;
  auto stream = runtime::getCurrentAscendStream();
  ascend::CheckSparseLaunch(
      kernel(
          ascend::SparseBlockCount(arr->ctx, 1 + (length - 1) / 1024), stream,
          ascend::SparsePointer(arr), ascend::SparsePointer(result), length),
      "AsNumBits");
  ascend::CheckSparseLaunch(aclrtSynchronizeStream(stream), "AsNumBits sync");
  return result;
}
}  // namespace

template <>
IdArray AsNumBits<kDGLAscend, int32_t>(IdArray arr, uint8_t bits) {
  return ConvertIds(arr, bits);
}
template <>
IdArray AsNumBits<kDGLAscend, int64_t>(IdArray arr, uint8_t bits) {
  return ConvertIds(arr, bits);
}
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
