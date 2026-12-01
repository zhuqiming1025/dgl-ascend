#include "kernel_operator.h"
#include "fp64_arithmetic.h"
#include "feature_tile.h"
#include "bfloat16_bits.h"
#include "sparse_message_tiling.h"

namespace {
using namespace AscendC;

// FP16 messages accumulate into FP32. Ascend vector cores use the existing
// integer IEEE-754 routines for FP64, including signed zeros and NaNs.
template <typename T>
struct Arithmetic {
  using Acc = float;
  __aicore__ static inline Acc Load(T x) { return static_cast<Acc>(x); }
  __aicore__ static inline T Store(Acc x) { return static_cast<T>(x); }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return x + y; }
  __aicore__ static inline Acc Sub(Acc x, Acc y) { return x - y; }
  __aicore__ static inline Acc Mul(Acc x, Acc y) { return x * y; }
  __aicore__ static inline Acc Div(Acc x, Acc y) { return x / y; }
  __aicore__ static inline bool Less(Acc x, Acc y) { return x < y; }
  __aicore__ static inline Acc Infinity(bool negative) {
    return negative ? -__builtin_inff() : __builtin_inff();
  }
};

template <>
struct Arithmetic<uint16_t> : Arithmetic<float> {
  __aicore__ static inline float Load(uint16_t x) { return dgl::ascend::BFloat16ToFloat(x); }
  __aicore__ static inline uint16_t Store(float x) { return dgl::ascend::FloatToBFloat16(x); }
};

template <>
struct Arithmetic<uint64_t> {
  using Acc = uint64_t;
  __aicore__ static inline Acc Load(Acc x) { return x; }
  __aicore__ static inline Acc Store(Acc x) { return x; }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return AddFp64Bits(x, y); }
  __aicore__ static inline Acc Sub(Acc x, Acc y) { return SubFp64Bits(x, y); }
  __aicore__ static inline Acc Mul(Acc x, Acc y) { return MulFp64Bits(x, y); }
  __aicore__ static inline Acc Div(Acc x, Acc y) { return DivFp64Bits(x, y); }
  __aicore__ static inline Acc Infinity(bool negative) {
    return negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL;
  }
  __aicore__ static inline bool Less(Acc x, Acc y) {
    constexpr Acc sign = 1ULL << 63;
    const Acc a = x & ~sign, b = y & ~sign;
    if (a > Infinity(false) || b > Infinity(false) || (a | b) == 0) return false;
    if ((x ^ y) & sign) return (x & sign) != 0;
    return (x & sign) ? a > b : a < b;
  }
};

template <typename T, typename Id>
class SparseMessageKernel {
  using Math = Arithmetic<T>;
  using Acc = typename Math::Acc;
 public:
  __aicore__ inline void Run(
      GM_ADDR rows, GM_ADDR cols, GM_ADDR edgeMap, GM_ADDR lhs, GM_ADDR rhs,
      GM_ADDR lhsOffset, GM_ADDR rhsOffset, GM_ADDR out, GM_ADDR argU,
      GM_ADDR argE, GM_ADDR argUType, GM_ADDR argEType, GM_ADDR tiling) {
    t_ = reinterpret_cast<const __gm__ SparseMessageTiling*>(tiling);
    const auto* row = reinterpret_cast<const __gm__ Id*>(rows);
    const auto* col = reinterpret_cast<const __gm__ Id*>(cols);
    const auto* map = reinterpret_cast<const __gm__ Id*>(edgeMap);
    lhs_ = reinterpret_cast<const __gm__ T*>(lhs);
    rhs_ = reinterpret_cast<const __gm__ T*>(rhs);
    lhsOffset_ = reinterpret_cast<const __gm__ int64_t*>(lhsOffset);
    rhsOffset_ = reinterpret_cast<const __gm__ int64_t*>(rhsOffset);
    auto* output = reinterpret_cast<__gm__ T*>(out);
    __gm__ Id* args[] = {reinterpret_cast<__gm__ Id*>(argU),
                         reinterpret_cast<__gm__ Id*>(argE),
                         reinterpret_cast<__gm__ Id*>(argUType),
                         reinterpret_cast<__gm__ Id*>(argEType)};

    // Each task owns one feature tile of one output row. DataCopyPad writes
    // precisely the valid tail, including when neighboring edge IDs are shuffled.
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    constexpr uint32_t argBase = MessageTileWidth * sizeof(T);
    constexpr uint32_t vectorBase = argBase + 4 * MessageTileWidth * sizeof(Id);
    constexpr uint32_t vectorBytes = MessageTileWidth * (9 * sizeof(float) + sizeof(T)) + 32;
    pipe.InitBuffer(buffer, vectorBase + (sizeof(T) == 8 ? 0 : vectorBytes));
    auto local = buffer.Get<uint8_t>();
    const bool coo = t_->reduce == MessageReduce::SampleCoo;
    const bool csr = t_->reduce == MessageReduce::SampleCsr;
    const bool sample = coo || csr;
    const bool usesSource = (t_->op != MessageOp::CopyRhs && t_->lhsTarget == 0) ||
                            (t_->op != MessageOp::CopyLhs && t_->rhsTarget == 0);
    const int64_t tiles = (t_->outWidth - 1) / MessageTileWidth + 1;
    for (int64_t task = GetBlockIdx(); task < t_->rows * tiles; task += GetBlockNum()) {
      const int64_t index = task / tiles, start = task % tiles * MessageTileWidth;
      const uint32_t count = t_->outWidth - start < MessageTileWidth
          ? static_cast<uint32_t>(t_->outWidth - start) : MessageTileWidth;
      const Id first = sample ? static_cast<Id>(index) : row[index];
      const Id last = sample ? first + 1 : row[index + 1];
      const int64_t outRow = (sample && map) ? map[index] : index;
      Id sampleSrc = 0;
      if (sample && usesSource)
        sampleSrc = coo ? row[index] : SourceRow(row, index);
      const int64_t base = outRow * t_->outWidth + start;
      auto values = local.template ReinterpretCast<T>();
      auto ids = local[argBase].template ReinterpretCast<Id>();

      if constexpr (sizeof(T) != 8) {
        if (static_cast<int64_t>(last) - first <= INT32_MAX) {
          VectorTile(local[vectorBase], ids, output, args, col, map, first, last,
                     sampleSrc, index, base, start, count, sample);
          continue;
        }
      }

      for (uint32_t f = 0; f < count; ++f) {
        const int64_t k = start + f;
        const int64_t lo = lhsOffset_ ? lhsOffset_[k] * t_->dotWidth : k * t_->dotWidth;
        const int64_t ro = rhsOffset_ ? rhsOffset_[k] * t_->dotWidth : k * t_->dotWidth;
        Acc acc = 0;
        if (!t_->initialize) acc = Math::Load(output[base + f]);
        else if (t_->reduce == MessageReduce::Max || t_->reduce == MessageReduce::Min)
          acc = Math::Infinity(t_->reduce == MessageReduce::Max);

        Id bestSrc = -1, bestEdge = -1;
        for (Id j = first; j < last; ++j) {
          const Id eid = map ? map[j] : j;
          const Id src = sample ? sampleSrc : col[j];
          const Id dst = sample ? col[j] : static_cast<Id>(index);
          const Id l = Entity(t_->lhsTarget, src, eid, dst);
          const Id r = Entity(t_->rhsTarget, src, eid, dst);
          // Compare at the feature dtype: two distinct FP32 intermediates
          // may round to the same FP16 message and must keep the first edge.
          const T value = Math::Store(Message(l * t_->lhsWidth + lo, r * t_->rhsWidth + ro));
          const Acc msg = Math::Load(value);
          if (sample) acc = msg;
          else if (t_->reduce == MessageReduce::Sum) acc = Math::Add(acc, msg);
          else if (t_->reduce == MessageReduce::Max ? Math::Less(acc, msg) : Math::Less(msg, acc)) {
            acc = msg;
            bestSrc = src;
            bestEdge = eid;
          }
        }
        values.SetValue(f, Math::Store(acc));
        const Id winners[] = {bestSrc, bestEdge, static_cast<Id>(t_->srcType),
                              static_cast<Id>(t_->edgeType)};
        for (uint32_t a = 0; a < 4; ++a) {
          if (!args[a]) continue;
          const Id previous = t_->initialize ? static_cast<Id>(a < 2 ? 0 : -1) : args[a][base + f];
          ids.SetValue(a * MessageTileWidth + f, bestSrc < 0 ? previous : winners[a]);
        }
      }
      SetFlag<HardEvent::S_MTE3>(0);
      WaitFlag<HardEvent::S_MTE3>(0);
      Store(output + base, local.template ReinterpretCast<T>(), count);
      ids = local[argBase].template ReinterpretCast<Id>();
      for (uint32_t a = 0; a < 4; ++a) {
        if (args[a]) Store(args[a] + base, ids[a * MessageTileWidth], count);
      }
      SetFlag<HardEvent::MTE3_S>(0);
      WaitFlag<HardEvent::MTE3_S>(0);
    }
  }

 private:
  struct Layout {
    int64_t offset;
    int64_t span;
    bool consecutive;
  };

  // Compute broadcast indices once per tile of a destination. Compact spans
  // are expanded by Gather; scattered spans retain exact 64-bit GM indices.
  __aicore__ inline Layout PlanRange(const __gm__ int64_t* offsets, int64_t start,
                                uint32_t n, LocalTensor<uint32_t> bytes) {
    if (!offsets) return {start, n, true};
    const int64_t base = offsets[start];
    int64_t low = base, high = base;
    bool linear = true;
    for (uint32_t i = 1; i < n; ++i) {
      const int64_t v = offsets[start + i];
      if (v < low) low = v;
      if (v > high) high = v;
      linear = linear && v == base + i;
    }
    if (!linear && high != low && high - low < MessageTileWidth) {
      for (uint32_t i = 0; i < n; ++i)
        bytes.SetValue(i, (offsets[start + i] - low) * sizeof(float));
      dgl::ascend::feature::Fence<HardEvent::S_V>();
    }
    return {low, high - low + 1, linear};
  }

  struct OperandPlan {
    Layout whole;
    // An 8-float output starts on a UB block boundary. A tile crossing a
    // broadcast dimension can therefore load its contiguous pieces directly.
    Layout blocks[MessageTileWidth / 8];
  };

  __aicore__ inline void PlanOperand(
      OperandPlan& plan, const __gm__ int64_t* offsets, int64_t start,
      uint32_t n, LocalTensor<uint32_t> bytes) {
    plan.whole = PlanRange(offsets, start, n, bytes);
    if (plan.whole.consecutive || plan.whole.span <= MessageTileWidth) return;
    for (uint32_t f = 0; f < n; f += 8) {
      const uint32_t count = n - f < 8 ? n - f : 8;
      plan.blocks[f / 8] = PlanRange(offsets, start + f, count, bytes[f]);
    }
  }

  __aicore__ inline void ReadRange(
      LocalTensor<float> value, LocalTensor<T> staging, LocalTensor<float> tmp,
      const __gm__ T* data, const __gm__ int64_t* offsets, Layout plan,
      LocalTensor<uint32_t> bytes, int64_t start, uint32_t n) {
    namespace ft = dgl::ascend::feature;
    if (plan.consecutive) {
      ft::Load(value, staging, data + plan.offset, n);
    } else if (plan.span == 1) {
      Duplicate(value, Math::Load(data[plan.offset]), n);
      PipeBarrier<PIPE_V>();
    } else if (plan.span <= MessageTileWidth) {
      ft::Load(tmp, staging, data + plan.offset, plan.span);
      Gather(value, tmp, bytes, 0, n);
      PipeBarrier<PIPE_V>();
    } else {
      ft::Fence<HardEvent::V_S>();
      for (uint32_t i = 0; i < n; ++i)
        value.SetValue(i, Math::Load(data[offsets[start + i]]));
      ft::Fence<HardEvent::S_V>();
    }
  }

  __aicore__ inline void ReadOperand(
      LocalTensor<float> value, LocalTensor<T> staging, LocalTensor<float> tmp,
      const __gm__ T* data, const __gm__ int64_t* offsets, const OperandPlan& plan,
      LocalTensor<uint32_t> bytes, int64_t start, uint32_t n) {
    if (plan.whole.consecutive || plan.whole.span <= MessageTileWidth) {
      ReadRange(value, staging, tmp, data, offsets, plan.whole, bytes, start, n);
      return;
    }
    for (uint32_t f = 0; f < n; f += 8) {
      const uint32_t count = n - f < 8 ? n - f : 8;
      ReadRange(value[f], staging, tmp, data, offsets, plan.blocks[f / 8],
                bytes[f], start + f, count);
    }
  }

  __aicore__ inline void VectorTile(
      LocalTensor<uint8_t> work, LocalTensor<Id> idOutput, __gm__ T* output,
      __gm__ Id** args, const __gm__ Id* col, const __gm__ Id* map, Id first,
      Id last, Id sampleSrc, int64_t row, int64_t base, int64_t start,
      uint32_t n, bool sample) {
    namespace ft = dgl::ascend::feature;
    constexpr uint32_t tile = MessageTileWidth;
    static_assert(tile == 64, "the winner mask represents one FP32 repeat");
    auto acc = work.template ReinterpretCast<float>(), x = acc[tile];
    auto y = acc[2 * tile], tmp = acc[3 * tile], msg = acc[4 * tile];
    auto win = acc[5 * tile].template ReinterpretCast<int32_t>(), candidate = win[tile];
    auto li = acc[7 * tile].template ReinterpretCast<uint32_t>(), ri = li[tile];
    auto staging = acc[9 * tile].template ReinterpretCast<T>();
    auto mask = staging[tile].template ReinterpretCast<uint8_t>();
    const bool max = t_->reduce == MessageReduce::Max;
    const bool compare = max || t_->reduce == MessageReduce::Min;
    const bool useL = t_->op != MessageOp::CopyRhs, useR = t_->op != MessageOp::CopyLhs;
    const bool dot = t_->op == MessageOp::Dot && t_->dotWidth != 1;
    OperandPlan lPlan, rPlan;
    if (!dot && useL) PlanOperand(lPlan, lhsOffset_, start, n, li);
    if (!dot && useR) PlanOperand(rPlan, rhsOffset_, start, n, ri);
    if (!t_->initialize)
      ft::Load(acc, staging, output + base, n);
    else
      Duplicate(acc, compare ? Math::Infinity(max) : 0.f, tile);
    if (compare) Duplicate(win, -1, tile);
    for (Id j = first; j < last; ++j) {
      const Id eid = map ? map[j] : j;
      const Id src = sample ? sampleSrc : col[j];
      const Id dst = sample ? col[j] : static_cast<Id>(row);
      const int64_t l = Entity(t_->lhsTarget, src, eid, dst) * t_->lhsWidth;
      const int64_t r = Entity(t_->rhsTarget, src, eid, dst) * t_->rhsWidth;
      if (dot) {
        ft::Fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < n; ++i) {
          const int64_t k = start + i;
          const int64_t lo = (lhsOffset_ ? lhsOffset_[k] : k) * t_->dotWidth;
          const int64_t ro = (rhsOffset_ ? rhsOffset_[k] : k) * t_->dotWidth;
          msg.SetValue(i, ft::Dot(lhs_ + l + lo, rhs_ + r + ro, t_->dotWidth,
                                  x, y, tmp, staging));
        }
        ft::Fence<HardEvent::S_V>();
      } else {
        if (useL) ReadOperand(x, staging, tmp, lhs_ + l, lhsOffset_, lPlan, li, start, n);
        if (useR) ReadOperand(y, staging, tmp, rhs_ + r, rhsOffset_, rPlan, ri, start, n);
        if (!useL) msg = y;
        else if (!useR) msg = x;
        else if (t_->op == MessageOp::Add) Add(msg, x, y, n);
        else if (t_->op == MessageOp::Sub) Sub(msg, x, y, n);
        else if (t_->op == MessageOp::Div) Div(msg, x, y, n);
        else Mul(msg, x, y, n);
        PipeBarrier<PIPE_V>();
      }
      if (sample) {
        ft::Store(output + base, msg, staging, n);
        return;
      }
      if constexpr (sizeof(T) == 2) {
        // Compare and accumulate after rounding each message to feature dtype.
        if (useL && useR) {
          ft::Narrow(staging, msg, n);
          PipeBarrier<PIPE_V>();
          if constexpr (std::is_same<T, half>::value)
            Cast(msg, staging, RoundMode::CAST_NONE, n);
          else
            Cast(msg, staging.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
          PipeBarrier<PIPE_V>();
        }
      }
      if (compare) ft::UpdateBest(acc, msg, win, candidate, mask, j - first, max);
      else Add(acc, acc, msg, n);
      PipeBarrier<PIPE_V>();
    }
    ft::Store(output + base, acc, staging, n);
    if (compare) {
      // Translate the winning sparse position to the original IDs exactly
      // once per output feature, after all incident edges have been reduced.
      ft::Fence<HardEvent::V_S>();
      for (uint32_t a = 0; a < 4; ++a) {
        if (!args[a]) continue;
        for (uint32_t i = 0; i < n; ++i) {
          const int32_t winner = win.GetValue(i);
          Id id;
          if (winner < 0) id = t_->initialize ? (a < 2 ? 0 : -1) : args[a][base + i];
          else if (a == 0) id = col[first + winner];
          else if (a == 1) id = map ? map[first + winner] : first + winner;
          else id = a == 2 ? t_->srcType : t_->edgeType;
          idOutput.SetValue(a * tile + i, id);
        }
        ft::Fence<HardEvent::S_MTE3>();
        ft::Write(args[a] + base, idOutput[a * tile], n);
        ft::Fence<HardEvent::MTE3_S>();
      }
      ft::Fence<HardEvent::S_V>();
    }
  }

  // Find the source of a CSR edge once per feature tile, skipping empty rows.
  __aicore__ inline Id SourceRow(const __gm__ Id* indptr, int64_t edge) {
    int64_t begin = 0, end = t_->csrSourceRows;
    while (begin < end) {
      const int64_t mid = begin + (end - begin) / 2;
      if (indptr[mid + 1] <= edge)
        begin = mid + 1;
      else
        end = mid;
    }
    return static_cast<Id>(begin);
  }

  __aicore__ inline Id Entity(uint32_t target, Id src, Id edge, Id dst) {
    return target == 0 ? src : (target == 1 ? edge : dst);
  }

  __aicore__ inline Acc Message(int64_t l, int64_t r) {
    if (t_->op == MessageOp::CopyLhs) return Math::Load(lhs_[l]);
    if (t_->op == MessageOp::CopyRhs) return Math::Load(rhs_[r]);
    if (t_->op == MessageOp::Dot) {
      Acc sum = 0;
      for (int64_t i = 0; i < t_->dotWidth; ++i)
        sum = Math::Add(sum, Math::Mul(Math::Load(lhs_[l+i]), Math::Load(rhs_[r+i])));
      return sum;
    }
    const Acc a = Math::Load(lhs_[l]), b = Math::Load(rhs_[r]);
    if (t_->op == MessageOp::Add) return Math::Add(a, b);
    if (t_->op == MessageOp::Sub) return Math::Sub(a, b);
    if (t_->op == MessageOp::Mul) return Math::Mul(a, b);
    return Math::Div(a, b);
  }

  template <typename U>
  __aicore__ inline void Store(__gm__ U* dst, LocalTensor<U> src, uint32_t count) {
    GlobalTensor<U> gm;
    gm.SetGlobalBuffer(dst, count);
    DataCopyPad(gm, src, DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0});
  }
  const __gm__ SparseMessageTiling* t_;
  const __gm__ T* lhs_;
  const __gm__ T* rhs_;
  const __gm__ int64_t* lhsOffset_;
  const __gm__ int64_t* rhsOffset_;
};
}  // namespace

#define DEFINE_KERNEL(Name, T, Id)                                          \
  extern "C" __global__ __aicore__ void Name(                               \
      GM_ADDR rows, GM_ADDR cols, GM_ADDR map, GM_ADDR lhs, GM_ADDR rhs,    \
      GM_ADDR lo, GM_ADDR ro, GM_ADDR out, GM_ADDR au, GM_ADDR ae,          \
      GM_ADDR ut, GM_ADDR et, GM_ADDR tiling) {                             \
    SparseMessageKernel<T, Id> kernel;                                      \
    kernel.Run(rows, cols, map, lhs, rhs, lo, ro, out, au, ae, ut, et, tiling); \
  }
DEFINE_KERNEL(sparse_message_f16_i32, half, int32_t)
DEFINE_KERNEL(sparse_message_f16_i64, half, int64_t)
DEFINE_KERNEL(sparse_message_f32_i32, float, int32_t)
DEFINE_KERNEL(sparse_message_f32_i64, float, int64_t)
DEFINE_KERNEL(sparse_message_f64_i32, uint64_t, int32_t)
DEFINE_KERNEL(sparse_message_f64_i64, uint64_t, int64_t)
DEFINE_KERNEL(sparse_message_bf16_i32, uint16_t, int32_t)
DEFINE_KERNEL(sparse_message_bf16_i64, uint16_t, int64_t)
#undef DEFINE_KERNEL
