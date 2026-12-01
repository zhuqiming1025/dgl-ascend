#include "segment_reduce_device.h"

extern "C" __global__ __aicore__ void segment_reduce_max(
    GM_ADDR offsets, GM_ADDR feat, GM_ADDR out, GM_ADDR arg, int64_t length,
    int64_t width, uint32_t idBits, uint32_t format) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (idBits == 32)
    DispatchSegmentType<SegmentOp::Max, int32_t>(offsets, feat, out, arg, length, width, format);
  else
    DispatchSegmentType<SegmentOp::Max, int64_t>(offsets, feat, out, arg, length, width, format);
}
