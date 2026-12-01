#ifndef DGL_ARRAY_ASCEND_SPARSE_LAUNCH_H_
#define DGL_ARRAY_ASCEND_SPARSE_LAUNCH_H_

#include <acl/acl.h>
#include <dgl/array.h>

#include <algorithm>

#include "../../runtime/workspace.h"
#include "acl_attr_compat.h"

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace ascend {

inline void* SparsePointer(NDArray array) {
  if (!array.defined() || !array->data) return nullptr;
  return static_cast<char*>(array->data) + array->byte_offset;
}

inline void CheckSparseLaunch(aclError status, const char* operation) {
  CHECK_EQ(status, ACL_SUCCESS) << operation << " failed with ACL error " << status;
}

inline uint32_t SparseBlockCount(DGLContext ctx, int64_t length) {
  int64_t cores = 1;
  if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) !=
          ACL_SUCCESS || cores <= 0 || cores > 4096)
    cores = 1;
  return static_cast<uint32_t>(std::min(length, cores));
}
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
