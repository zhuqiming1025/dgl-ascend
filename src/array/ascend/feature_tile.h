#ifndef DGL_ARRAY_ASCEND_FEATURE_TILE_H_
#define DGL_ARRAY_ASCEND_FEATURE_TILE_H_

#include "kernel_operator.h"
#include <type_traits>

namespace dgl {
namespace ascend {
namespace feature {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Fence() {
  SetFlag<event>(0);
  WaitFlag<event>(0);
}

// All local tile starts must be 32-byte aligned. The GM address and final
// feature count may be unaligned, including a view with a nonzero byte offset.
template <typename T>
__aicore__ inline void Read(LocalTensor<T> dst, const __gm__ T* ptr, uint32_t n) {
  GlobalTensor<T> src;
  src.SetGlobalBuffer(const_cast<__gm__ T*>(ptr));
  DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
              DataCopyPadExtParams<T>{false, 0, 0, 0});
}

template <typename T>
__aicore__ inline void Write(__gm__ T* ptr, LocalTensor<T> value, uint32_t n) {
  GlobalTensor<T> dst;
  dst.SetGlobalBuffer(ptr);
  DataCopyPad(dst, value, DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0});
}

template <typename T>
__aicore__ inline void Load(LocalTensor<float> value, LocalTensor<T> staging,
                            const __gm__ T* ptr, uint32_t n) {
  Fence<HardEvent::V_MTE2>();
  if constexpr (sizeof(T) == 4) {
    Read(value, ptr, n);
    Fence<HardEvent::MTE2_V>();
  } else {
    Read(staging, ptr, n);
    Fence<HardEvent::MTE2_V>();
    if constexpr (std::is_same<T, half>::value)
      Cast(value, staging, RoundMode::CAST_NONE, n);
    else
      Cast(value, staging.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
  }
}

template <typename T>
__aicore__ inline void Narrow(LocalTensor<T> dst, LocalTensor<float> value, uint32_t n) {
  if constexpr (std::is_same<T, half>::value)
    Cast(dst, value, RoundMode::CAST_RINT, n);
  else
    Cast(dst.template ReinterpretCast<bfloat16_t>(), value, RoundMode::CAST_RINT, n);
}

template <typename T>
__aicore__ inline void Store(__gm__ T* ptr, LocalTensor<float> value,
                             LocalTensor<T> staging, uint32_t n) {
  if constexpr (sizeof(T) == 4) {
    Fence<HardEvent::V_MTE3>();
    Write(ptr, value, n);
  } else {
    Narrow(staging, value, n);
    Fence<HardEvent::V_MTE3>();
    Write(ptr, staging, n);
  }
  Fence<HardEvent::MTE3_V>();
  Fence<HardEvent::MTE3_MTE2>();
}

// Dot product of contiguous features. The vector reduction handles each
// 64-lane chunk, including the last partial repeat.
template <typename T>
__aicore__ inline float Dot(const __gm__ T* lhs, const __gm__ T* rhs, int64_t k,
                            LocalTensor<float> a, LocalTensor<float> b,
                            LocalTensor<float> reduced, LocalTensor<T> staging) {
  float sum = 0;
  for (int64_t j = 0; j < k; j += 64) {
    const uint32_t n = k - j < 64 ? k - j : 64;
    Load(a, staging, lhs + j, n);
    Load(b, staging, rhs + j, n);
    Mul(a, a, b, n);
    PipeBarrier<PIPE_V>();
    WholeReduceSum<float, true>(reduced, a, n, 1, 1, 1, 8);
    Fence<HardEvent::V_S>();
    sum += reduced.GetValue(0);
    Fence<HardEvent::S_V>();
  }
  return sum;
}

// Compare all 64 lanes of an aligned FP32 tile. Tail lanes stay private to
// the tile and are never written to GM. Strict comparison keeps the first
// winning edge, ignores NaNs, and preserves the winning signed zero.
__aicore__ inline void UpdateBest(
    LocalTensor<float> best, LocalTensor<float> input, LocalTensor<int32_t> indices,
    LocalTensor<int32_t> candidate, LocalTensor<uint8_t> mask, int32_t index,
    bool maximum) {
  Compare(mask, input, best, maximum ? CMPMODE::GT : CMPMODE::LT, 64);
  Duplicate(candidate, index, 64);
  PipeBarrier<PIPE_V>();
  Select(best, mask, input, best, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
  Select(indices.ReinterpretCast<float>(), mask, candidate.ReinterpretCast<float>(),
         indices.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
  PipeBarrier<PIPE_V>();
}

}  // namespace feature
}  // namespace ascend
}  // namespace dgl
#endif
