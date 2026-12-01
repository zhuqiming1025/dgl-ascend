#include "feature_tile.h"

using namespace AscendC;

namespace {
template <typename Id, typename T>
__aicore__ inline void ScatterWinners(GM_ADDR feat, GM_ADDR arg, GM_ADDR out,
                                      int64_t rows, int64_t width, int64_t outRows) {
  const auto* grad = reinterpret_cast<const __gm__ T*>(feat);
  const auto* indices = reinterpret_cast<const __gm__ Id*>(arg);
  GlobalTensor<T> dst;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out));
  constexpr uint32_t tile = 128;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * sizeof(T));
  auto values = buffer.Get<T>();
  const int64_t tiles = (width - 1) / tile + 1;
  for (int64_t task = GetBlockIdx(); task < rows * tiles; task += GetBlockNum()) {
    const int64_t row = task / tiles, begin = task % tiles * tile;
    const int64_t end = begin + tile < width ? begin + tile : width;
    // Adjacent features often select the same input row. Copy each such run
    // exactly, including odd-sized tails, so neighboring writers never overlap.
    for (int64_t col = begin; col < end;) {
      const int64_t first = col;
      const Id target = indices[row * width + col];
      while (col < end && indices[row * width + col] == target) ++col;
      if (target < 0 || target >= outRows) continue;
      const uint32_t count = static_cast<uint32_t>(col - first);
      namespace ft = dgl::ascend::feature;
      ft::Read(values, grad + row * width + first, count);
      ft::Fence<HardEvent::MTE2_MTE3>();
      DataCopyPad(dst[static_cast<int64_t>(target) * width + first], values,
                  DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0});
      ft::Fence<HardEvent::MTE3_MTE2>();
    }
  }
}

template <typename Id>
__aicore__ inline void DispatchWidth(GM_ADDR feat, GM_ADDR arg, GM_ADDR out,
                                    int64_t rows, int64_t width,
                                    int64_t outRows, uint32_t bits) {
  if (bits == 16)
    ScatterWinners<Id, uint16_t>(feat, arg, out, rows, width, outRows);
  else if (bits == 32)
    ScatterWinners<Id, uint32_t>(feat, arg, out, rows, width, outRows);
  else
    ScatterWinners<Id, uint64_t>(feat, arg, out, rows, width, outRows);
}
}  // namespace

extern "C" __global__ __aicore__ void kernel_backward_segment_cmp(
    GM_ADDR feat, GM_ADDR arg, GM_ADDR out, int64_t rows, int64_t width,
    int64_t outRows, uint32_t idBits, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (idBits == 32)
    DispatchWidth<int32_t>(feat, arg, out, rows, width, outRows, bits);
  else
    DispatchWidth<int64_t>(feat, arg, out, rows, width, outRows, bits);
}
