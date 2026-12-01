#ifndef DGL_ARRAY_ASCEND_SEGMENT_REDUCE_DEVICE_H_
#define DGL_ARRAY_ASCEND_SEGMENT_REDUCE_DEVICE_H_

#include "bfloat16_bits.h"
#include "fp64_arithmetic.h"
#include "feature_tile.h"
#include "segment_reduce_dtype.h"
#include "sparse_output_buffer.h"

namespace {
enum class SegmentOp { Sum, Max, Min };

template <typename T>
struct SegmentMath {
  using Acc = float;
  __aicore__ static inline Acc Load(T x) { return static_cast<Acc>(x); }
  __aicore__ static inline T Store(Acc x) { return static_cast<T>(x); }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return x + y; }
  __aicore__ static inline bool Less(Acc x, Acc y) { return x < y; }
  __aicore__ static inline Acc Infinity(bool negative) {
    return negative ? -__builtin_inff() : __builtin_inff();
  }
};

template <>
struct SegmentMath<uint16_t> : SegmentMath<float> {
  __aicore__ static inline Acc Load(uint16_t bits) { return dgl::ascend::BFloat16ToFloat(bits); }
  __aicore__ static inline uint16_t Store(Acc x) { return dgl::ascend::FloatToBFloat16(x); }
};

// The AIV scalar unit operates on the IEEE-754 encoding for double values.
template <>
struct SegmentMath<uint64_t> {
  using Acc = uint64_t;
  __aicore__ static inline Acc Load(Acc x) { return x; }
  __aicore__ static inline Acc Store(Acc x) { return x; }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return AddFp64Bits(x, y); }
  __aicore__ static inline Acc Infinity(bool negative) {
    return negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL;
  }
  __aicore__ static inline bool Less(Acc x, Acc y) {
    constexpr Acc sign = 1ULL << 63;
    const Acc a = x & ~sign, b = y & ~sign;
    if (a > Infinity(false) || b > Infinity(false) || !(a | b)) return false;
    if ((x ^ y) & sign) return (x & sign) != 0;
    return (x & sign) ? a > b : a < b;
  }
};

template <SegmentOp op, typename T, typename Id>
__aicore__ inline void ReduceSegments(
    GM_ADDR offsets, GM_ADDR feat, GM_ADDR out, GM_ADDR arg, int64_t length,
    int64_t width) {
  const auto* limits = reinterpret_cast<const __gm__ Id*>(offsets);
  const auto* values = reinterpret_cast<const __gm__ T*>(feat);
  using Math = SegmentMath<T>;
  using Acc = typename Math::Acc;

  const int64_t perCore = (length - 1) / AscendC::GetBlockNum() + 1;
  const int64_t begin = AscendC::GetBlockIdx() * perCore;
  if (begin >= length) return;
  const int64_t end = begin + perCore < length ? begin + perCore : length;
  AscendC::TPipe pipe;
  SparseOutputBuffer<T> reduced;
  SparseOutputBuffer<Id> winners;
  reduced.Init(&pipe, out, begin);
  if (op != SegmentOp::Sum) winners.Init(&pipe, arg, begin);
  for (int64_t i = begin; i < end; ++i) {
    const int64_t segment = i / width, column = i % width;
    const Id stop = limits[segment + 1];
    Acc acc = op == SegmentOp::Sum ? Acc{0} : Math::Infinity(op == SegmentOp::Max);
    Id winner = -1;
    for (Id row = limits[segment]; row < stop; ++row) {
      const Acc value = Math::Load(values[static_cast<int64_t>(row) * width + column]);
      if (op == SegmentOp::Sum) {
        acc = Math::Add(acc, value);
      } else if (op == SegmentOp::Max ? Math::Less(acc, value) : Math::Less(value, acc)) {
        acc = value;
        winner = row;
      }
    }
    reduced.Append(Math::Store(acc));
    if (op != SegmentOp::Sum) winners.Append(winner);
  }
  reduced.Flush();
  if (op != SegmentOp::Sum) winners.Flush();
}

template <SegmentOp op, typename T, typename Id>
__aicore__ inline void ReduceSegmentTiles(
    GM_ADDR offsets, GM_ADDR feat, GM_ADDR out, GM_ADDR arg, int64_t length,
    int64_t width) {
  using namespace AscendC;
  namespace ft = dgl::ascend::feature;
  const auto* limits = reinterpret_cast<const __gm__ Id*>(offsets);
  const auto* data = reinterpret_cast<const __gm__ T*>(feat);
  auto* dst = reinterpret_cast<__gm__ T*>(out);
  auto* args = reinterpret_cast<__gm__ Id*>(arg);
  const int64_t segments = length / width;
  // Very large row IDs need the full 64-bit winner representation.
  if constexpr (op != SegmentOp::Sum && sizeof(Id) == 8) {
    if (limits[segments] > INT32_MAX) {
      ReduceSegments<op, T, Id>(offsets, feat, out, arg, length, width);
      return;
    }
  }
  constexpr uint32_t tile = 64;
  const int64_t tiles = (width - 1) / tile + 1;
  TPipe pipe;
  TBuf<TPosition::VECCALC> work;
  pipe.InitBuffer(work, tile * (4 * sizeof(float) + sizeof(T) + sizeof(Id)) + 32);
  auto acc = work.Get<float>(), x = acc[tile];
  auto winners = acc[2 * tile].ReinterpretCast<int32_t>(), rowIds = winners[tile];
  auto ids = acc[4 * tile].template ReinterpretCast<Id>();
  auto staging = ids[tile].template ReinterpretCast<T>();
  auto mask = staging[tile].template ReinterpretCast<uint8_t>();
  for (int64_t task = GetBlockIdx(); task < segments * tiles; task += GetBlockNum()) {
    const int64_t seg = task / tiles, col = task % tiles * tile;
    const uint32_t n = width - col < tile ? width - col : tile;
    const Id stop = limits[seg + 1];
    const float initial = op == SegmentOp::Sum ? 0.0f :
        (op == SegmentOp::Max ? -__builtin_inff() : __builtin_inff());
    Duplicate(acc, initial, tile);
    if constexpr (op != SegmentOp::Sum) Duplicate(winners, -1, tile);
    for (Id row = limits[seg]; row < stop; ++row) {
      ft::Load(x, staging, data + static_cast<int64_t>(row) * width + col, n);
      if constexpr (op == SegmentOp::Sum)
        Add(acc, acc, x, n);
      else
        ft::UpdateBest(acc, x, winners, rowIds, mask, row, op == SegmentOp::Max);
    }
    ft::Store(dst + seg * width + col, acc, staging, n);
    if constexpr (op != SegmentOp::Sum) {
      if constexpr (sizeof(Id) == 8)
        Cast(ids, winners, RoundMode::CAST_NONE, n);
      ft::Fence<HardEvent::V_MTE3>();
      if constexpr (sizeof(Id) == 8)
        ft::Write(args + seg * width + col, ids, n);
      else
        ft::Write(args + seg * width + col, winners, n);
      ft::Fence<HardEvent::MTE3_V>();
    }
  }
}

template <SegmentOp op, typename Id>
__aicore__ inline void DispatchSegmentType(
    GM_ADDR offsets, GM_ADDR feat, GM_ADDR out, GM_ADDR arg, int64_t length,
    int64_t width, uint32_t format) {
  const auto type = static_cast<ReduceFeature>(format);
  if (type == ReduceFeature::BF16)
    ReduceSegmentTiles<op, uint16_t, Id>(offsets, feat, out, arg, length, width);
  else if (type == ReduceFeature::FP16)
    ReduceSegmentTiles<op, half, Id>(offsets, feat, out, arg, length, width);
  else if (type == ReduceFeature::FP32)
    ReduceSegmentTiles<op, float, Id>(offsets, feat, out, arg, length, width);
  else
    ReduceSegments<op, uint64_t, Id>(offsets, feat, out, arg, length, width);
}
}  // namespace

#endif  // DGL_ARRAY_ASCEND_SEGMENT_REDUCE_DEVICE_H_
