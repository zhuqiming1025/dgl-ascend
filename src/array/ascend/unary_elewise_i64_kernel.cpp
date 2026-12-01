#include "unary_elewise_tiling.h"
#include "vector_id_math.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void unary_neg_i64(
    GM_ADDR x, GM_ADDR y, GM_ADDR tiling_ptr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr uint32_t kTile = 512;
  const uint32_t n = *reinterpret_cast<const __gm__ uint32_t*>(tiling_ptr);
  GlobalTensor<int64_t> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(y));
  TPipe pipe;
  TQue<TPosition::VECIN, 1> in;
  TQue<TPosition::VECOUT, 1> out;
  pipe.InitBuffer(in, 1, kTile * sizeof(int64_t));
  pipe.InitBuffer(out, 1, kTile * sizeof(int64_t));
  dgl_ascend::VectorIdMath<int64_t, kTile> math;
  math.Init(&pipe);
  for (uint64_t pos = static_cast<uint64_t>(GetBlockIdx()) * kTile; pos < n;
       pos += static_cast<uint64_t>(GetBlockNum()) * kTile) {
    const uint32_t count = n - pos < kTile ? n - pos : kTile;
    const DataCopyExtParams copy{
        1, static_cast<uint32_t>(count * sizeof(int64_t)), 0, 0, 0};
    auto t = in.AllocTensor<int64_t>();
    DataCopyPad(
        t, input[pos], copy, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    in.EnQue(t);
    auto src = in.DeQue<int64_t>();
    auto dst = out.AllocTensor<int64_t>();
    math.Negate64(dst, src, count);
    out.EnQue(dst);
    in.FreeTensor(src);
    auto ready = out.DeQue<int64_t>();
    DataCopyPad(output[pos], ready, copy);
    out.FreeTensor(ready);
  }
}
