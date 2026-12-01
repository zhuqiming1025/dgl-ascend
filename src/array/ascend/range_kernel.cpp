#include "vector_id.h"

using namespace AscendC;

namespace {
constexpr uint32_t kTile = 1024;

template <typename T>
__aicore__ inline void RunRange(GM_ADDR dst, uint64_t length, uint64_t first) {
  GlobalTensor<T> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
  TPipe pipe;
  TQue<TPosition::VECOUT, 1> queue;
  pipe.InitBuffer(queue, 1, kTile * sizeof(T));
  for (uint64_t i = static_cast<uint64_t>(GetBlockIdx()) * kTile; i < length;
       i += static_cast<uint64_t>(GetBlockNum()) * kTile) {
    auto count = static_cast<uint32_t>(length - i < kTile ? length - i : kTile);
    auto tile = queue.AllocTensor<T>();
    dgl_ascend::Range(tile, static_cast<T>(first + i), count);
    queue.EnQue(tile);
    auto ready = queue.DeQue<T>();
    DataCopyPad(
        out[i], ready, {1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0});
    queue.FreeTensor(ready);
  }
}
}  // namespace

extern "C" __global__ __aicore__ void range(
    GM_ADDR dst, uint64_t length, uint64_t first, uint32_t bytes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (bytes == 4)
    RunRange<int32_t>(dst, length, first);
  else
    RunRange<int64_t>(dst, length, first);
}
