#ifndef DGL_ARRAY_ASCEND_EDGE_SOFTMAX_GENERAL_H_
#define DGL_ARRAY_ASCEND_EDGE_SOFTMAX_GENERAL_H_

#include "feature_tile.h"
#include "edge_softmax_tiling.h"
#include "fp64_arithmetic.h"

namespace {
using namespace AscendC;

// The A2 vector exponential operates in FP32. For FP64 keep the range
// reduction, polynomial and final scaling in binary64, including subnormals.
__aicore__ inline uint64_t SoftmaxExp64(uint64_t x) {
  constexpr uint64_t sign = 1ULL << 63;
  constexpr uint64_t inf = 0x7ff0000000000000ULL;
  constexpr uint64_t one = 0x3ff0000000000000ULL;
  const uint64_t mag = x & ~sign;
  if (mag > inf) return x | kFp64QuietBit;
  if (!mag) return one;
  // The argument is score minus the maximum, hence nonpositive.
  if (mag >= 0x4087500000000000ULL) return 0;  // |x| >= 746
  const uint64_t rounded = AddFp64Bits(
      MulFp64Bits(mag, 0x3ff71547652b82feULL), 0x3fe0000000000000ULL);
  const int exponent = static_cast<int>(rounded >> 52) - 1023;
  const uint32_t k =
      exponent < 0 ? 0
                   : static_cast<uint32_t>(
                         ((rounded & kFp64FractionMask) | kFp64HiddenBit) >>
                         (52 - exponent));
  uint64_t r = x;
  if (k) {
    const uint32_t top = 63 - CountLeadingZero(static_cast<uint64_t>(k));
    const uint64_t integer =
        (static_cast<uint64_t>(1023 + top) << 52) |
        ((static_cast<uint64_t>(k) << (52 - top)) & kFp64FractionMask);
    // ln(2) split into a high part and its residual.
    r = AddFp64Bits(x, MulFp64Bits(integer, 0x3fe62e42fee00000ULL));
    r = AddFp64Bits(r, MulFp64Bits(integer, 0x3dea39ef35793c76ULL));
  }
  // Horner evaluation of sum(r^j/j!), |r| <= ln(2)/2.
  constexpr uint64_t reciprocal_factorial[] = {
      0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x3fe0000000000000ULL,
      0x3fc5555555555555ULL, 0x3fa5555555555555ULL, 0x3f81111111111111ULL,
      0x3f56c16c16c16c17ULL, 0x3f2a01a01a01a01aULL, 0x3efa01a01a01a01aULL,
      0x3ec71de3a556c734ULL, 0x3e927e4fb7789f5cULL, 0x3e5ae64567f544e4ULL,
      0x3e21eed8eff8d898ULL, 0x3de6124613a86d09ULL, 0x3da93974a8c07c9dULL,
      0x3d6ae7f3e733b81fULL};
  uint64_t result = reciprocal_factorial[15];
  for (int j = 14; j >= 0; --j)
    result = AddFp64Bits(reciprocal_factorial[j], MulFp64Bits(r, result));
  return RoundFp64Bits(
      0, static_cast<int>(result >> 52) - static_cast<int>(k),
      ((result & kFp64FractionMask) | kFp64HiddenBit) << 3);
}

struct SoftmaxDouble {
  using Acc = uint64_t;
  __aicore__ static inline Acc Load(Acc x) { return x; }
  __aicore__ static inline Acc Store(Acc x) { return x; }
  __aicore__ static inline Acc NegativeInfinity() {
    return 0xfff0000000000000ULL;
  }
  __aicore__ static inline bool Less(Acc a, Acc b) {
    constexpr uint64_t sign = 1ULL << 63;
    const uint64_t x = a & ~sign, y = b & ~sign;
    if (x > 0x7ff0000000000000ULL || y > 0x7ff0000000000000ULL || !(x | y))
      return false;
    if ((a ^ b) & sign) return (a & sign) != 0;
    return (a & sign) ? x > y : x < y;
  }
  __aicore__ static inline Acc Add(Acc a, Acc b) { return AddFp64Bits(a, b); }
  __aicore__ static inline Acc Sub(Acc a, Acc b) { return SubFp64Bits(a, b); }
  __aicore__ static inline Acc Mul(Acc a, Acc b) { return MulFp64Bits(a, b); }
  __aicore__ static inline Acc Div(Acc a, Acc b) { return DivFp64Bits(a, b); }
  __aicore__ static inline void Exponentiate(
      LocalTensor<Acc> values, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j)
      values.SetValue(j, SoftmaxExp64(values.GetValue(j)));
  }
};

template <typename Id>
__aicore__ inline void SoftmaxDoubleTiles(
    GM_ADDR rowPtr, GM_ADDR eids, GM_ADDR in, GM_ADDR sds, GM_ADDR out,
    const __gm__ EdgeSoftmaxGeneralTiling& t) {
  using T = uint64_t;
  using Math = SoftmaxDouble;
  using Acc = T;
  const auto* ptr = reinterpret_cast<const __gm__ Id*>(rowPtr);
  const auto* ids = reinterpret_cast<const __gm__ Id*>(eids);
  const auto* scores = reinterpret_cast<const __gm__ T*>(in);
  const auto* grad = reinterpret_cast<const __gm__ T*>(sds);
  GlobalTensor<T> dst;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out));
  constexpr uint32_t tile = kEdgeSoftmaxTile;
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch, staging;
  pipe.InitBuffer(scratch, tile * 3 * sizeof(Acc));
  pipe.InitBuffer(staging, tile * sizeof(T));
  auto maximum = scratch.Get<Acc>();
  auto sum = maximum[tile];
  auto value = maximum[2 * tile];
  auto result = staging.Get<T>();
  const int64_t tiles = (t.width - 1) / tile + 1;
  for (int64_t task = GetBlockIdx(); task < t.rows * tiles;
       task += GetBlockNum()) {
    const int64_t row = task / tiles;
    const int64_t col = (task % tiles) * tile;
    const int64_t begin = ptr[row], end = ptr[row + 1];
    if (begin == end) continue;
    const uint32_t count = t.width - col < tile ? t.width - col : tile;
    for (uint32_t j = 0; j < count; ++j) {
      sum.SetValue(j, 0);
      maximum.SetValue(j, Math::NegativeInfinity());
    }
    if (!t.backward) {
      for (int64_t e = begin; e < end; ++e) {
        const int64_t pos = (ids ? ids[e] : e) * t.width + col;
        for (uint32_t j = 0; j < count; ++j) {
          const auto x = Math::Load(scores[pos + j]);
          if (Math::Less(maximum.GetValue(j), x)) maximum.SetValue(j, x);
        }
      }
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (int64_t e = begin; e < end; ++e) {
        const int64_t pos = (ids ? ids[e] : e) * t.width + col;
        for (uint32_t j = 0; j < count; ++j)
          value.SetValue(
              j, t.backward
                     ? Math::Load(grad[pos + j])
                     : Math::Sub(
                           Math::Load(scores[pos + j]), maximum.GetValue(j)));
        if (!t.backward) Math::Exponentiate(value, count);
        for (uint32_t j = 0; j < count; ++j) {
          const auto x = value.GetValue(j);
          if (pass == 0)
            sum.SetValue(j, Math::Add(sum.GetValue(j), x));
          else
            result.SetValue(
                j, Math::Store(
                       t.backward ? Math::Sub(
                                        x, Math::Mul(
                                               Math::Load(scores[pos + j]),
                                               sum.GetValue(j)))
                                  : Math::Div(x, sum.GetValue(j))));
        }
        if (pass == 1) {
          SetFlag<HardEvent::S_MTE3>(0);
          WaitFlag<HardEvent::S_MTE3>(0);
          DataCopyExtParams p{
              1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
          DataCopyPad(dst[pos], result, p);
          SetFlag<HardEvent::MTE3_S>(0);
          WaitFlag<HardEvent::MTE3_S>(0);
        }
      }
    }
  }
}

template <typename Id, typename T>
__aicore__ inline void SoftmaxVectorTiles(
    GM_ADDR rowPtr, GM_ADDR eids, GM_ADDR in, GM_ADDR sds, GM_ADDR out,
    const __gm__ EdgeSoftmaxGeneralTiling& t) {
  namespace ft = dgl::ascend::feature;
  const auto* ptr = reinterpret_cast<const __gm__ Id*>(rowPtr);
  const auto* ids = reinterpret_cast<const __gm__ Id*>(eids);
  const auto* scores = reinterpret_cast<const __gm__ T*>(in);
  const auto* gradients = reinterpret_cast<const __gm__ T*>(sds);
  auto* dst = reinterpret_cast<__gm__ T*>(out);
  constexpr uint32_t tile = kEdgeSoftmaxTile;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * (4 * sizeof(float) + sizeof(T)));
  auto maximum = buffer.Get<float>();
  auto sum = maximum[tile], x = maximum[2 * tile], y = maximum[3 * tile];
  auto staging = maximum[4 * tile].template ReinterpretCast<T>();
  const int64_t tiles = (t.width - 1) / tile + 1;
  for (int64_t task = GetBlockIdx(); task < t.rows * tiles; task += GetBlockNum()) {
    const int64_t row = task / tiles, col = task % tiles * tile;
    const int64_t begin = ptr[row], end = ptr[row + 1];
    if (begin == end) continue;
    const uint32_t n = t.width - col < tile ? t.width - col : tile;
    Duplicate(sum, 0.0f, n);
    if (!t.backward) {
      Duplicate(maximum, -__builtin_inff(), n);
      for (int64_t e = begin; e < end; ++e) {
        ft::Load(x, staging, scores + (ids ? ids[e] : e) * t.width + col, n);
        Max(maximum, maximum, x, n);
      }
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (int64_t e = begin; e < end; ++e) {
        const int64_t pos = (ids ? ids[e] : e) * t.width + col;
        ft::Load(x, staging, (t.backward ? gradients : scores) + pos, n);
        if (!t.backward) {
          Sub(x, x, maximum, n);
          PipeBarrier<PIPE_V>();
          Exp(x, x, n);
        }
        PipeBarrier<PIPE_V>();
        if (!pass) {
          Add(sum, sum, x, n);
        } else {
          if (t.backward) {
            ft::Load(y, staging, scores + pos, n);
            Mul(y, y, sum, n);
            PipeBarrier<PIPE_V>();
            Sub(x, x, y, n);
          } else {
            Div(x, x, sum, n);
          }
          PipeBarrier<PIPE_V>();
          ft::Store(dst + pos, x, staging, n);
        }
      }
    }
  }
}

template <typename Id>
__aicore__ inline void DispatchSoftmaxTiles(
    GM_ADDR ptr, GM_ADDR ids, GM_ADDR in, GM_ADDR grad, GM_ADDR out,
    const __gm__ EdgeSoftmaxGeneralTiling& t) {
  if (t.dtype == DTYPE_FP64)
    SoftmaxDoubleTiles<Id>(ptr, ids, in, grad, out, t);
  else if (t.dtype == DTYPE_BF16)
    SoftmaxVectorTiles<Id, uint16_t>(ptr, ids, in, grad, out, t);
  else if (t.dtype == DTYPE_FP16)
    SoftmaxVectorTiles<Id, half>(ptr, ids, in, grad, out, t);
  else
    SoftmaxVectorTiles<Id, float>(ptr, ids, in, grad, out, t);
}
}  // namespace
#endif
