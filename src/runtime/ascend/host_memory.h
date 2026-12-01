#ifndef DGL_RUNTIME_ASCEND_HOST_MEMORY_H_
#define DGL_RUNTIME_ASCEND_HOST_MEMORY_H_

#include <dgl/runtime/ndarray.h>

namespace dgl {
namespace runtime {

// In-place registrations belong to NDArray containers. Independent containers
// may cover overlapping pages of the same CPU allocation.
void PinAscendHostStorage(const void* owner, void* host, size_t bytes);
void UnpinAscendHostStorage(const void* owner);
bool IsAscendHostStoragePinned(void* host, size_t bytes);

// The view retains both the original CPU NDArray and its device mapping.
// Keep it alive until the launch using its address completes.
bool IsAscendMappedArray(const NDArray& array);
NDArray AscendMappedArray(NDArray array, DGLContext device);

}  // namespace runtime
}  // namespace dgl
#endif
