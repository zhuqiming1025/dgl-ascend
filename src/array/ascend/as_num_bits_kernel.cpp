#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kTile = 1024;

template <typename Src, typename Dst>
__aicore__ inline void Convert(GM_ADDR src, GM_ADDR dst, uint64_t length) {
  GlobalTensor<Src> input;
  GlobalTensor<Dst> output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ Src*>(src));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ Dst*>(dst));
  TPipe pipe;
  TQue<TPosition::VECIN, 1> in;
  TQue<TPosition::VECOUT, 1> out;
  pipe.InitBuffer(in, 1, kTile * sizeof(Src));
  pipe.InitBuffer(out, 1, kTile * sizeof(Dst));
  TBuf<TPosition::VECCALC> index;
  if constexpr (sizeof(Src) == 8)
    pipe.InitBuffer(index, kTile * sizeof(uint32_t));
  // Narrow by gathering the low word. Arithmetic narrowing on this device
  // can saturate, but DGL ID casts must preserve the low 32 bits.
  if constexpr (sizeof(Src) == 8) {
    auto offsets = index.Get<int32_t>();
    CreateVecIndex(offsets, int32_t{0}, kTile);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, int32_t{8}, kTile);
    PipeBarrier<PIPE_V>();
  }
  for (uint64_t i = static_cast<uint64_t>(GetBlockIdx()) * kTile; i < length;
       i += static_cast<uint64_t>(GetBlockNum()) * kTile) {
    uint32_t n = static_cast<uint32_t>(length - i < kTile ? length - i : kTile);
    auto tile = in.AllocTensor<Src>();
    DataCopyPad(
        tile, input[i], {1, static_cast<uint32_t>(n * sizeof(Src)), 0, 0, 0},
        DataCopyPadExtParams<Src>{false, 0, 0, 0});
    in.EnQue(tile);
    auto from = in.DeQue<Src>();
    auto to = out.AllocTensor<Dst>();
    if constexpr (sizeof(Src) == 4)
      Cast(to, from, RoundMode::CAST_NONE, n);
    else
      Gather(
          to, from.template ReinterpretCast<int32_t>(), index.Get<uint32_t>(),
          0, n);
    out.EnQue(to);
    in.FreeTensor(from);
    auto ready = out.DeQue<Dst>();
    DataCopyPad(
        output[i], ready, {1, static_cast<uint32_t>(n * sizeof(Dst)), 0, 0, 0});
    out.FreeTensor(ready);
  }
}
}  // namespace

extern "C" __global__ __aicore__ void as_num_bits_i32_to_i64(
    GM_ADDR src, GM_ADDR dst, uint64_t length) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  Convert<int32_t, int64_t>(src, dst, length);
}
extern "C" __global__ __aicore__ void as_num_bits_i64_to_i32(
    GM_ADDR src, GM_ADDR dst, uint64_t length) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  Convert<int64_t, int32_t>(src, dst, length);
}
