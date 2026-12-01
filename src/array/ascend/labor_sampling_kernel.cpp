// Layer-neighbor sampling and iterative importance probabilities (LABOR).
// The row calibration and per-neighbor maximum follow cpu/labor_pick.h.
#include "fp64_arithmetic.h"
#include "kernel_operator.h"
#include "kernel_operator_cache_intf.h"
#include "labor_sampling_tiling.h"

using namespace AscendC;

namespace {

// Positive real arithmetic: FP32 uses native instructions, FP64 retains its
// IEEE encoding on vector cores without native double instructions.
template <typename T>
struct Real {
  T x;
  __aicore__ static inline Real FromCount(int64_t i) {
    if constexpr (sizeof(T) == 4) return {static_cast<float>(i)};
    else {
      if (!i) return {0};
      const uint32_t bit = 63 - CountLeadingZero(static_cast<uint64_t>(i));
      const uint64_t sig = bit <= 52 ? static_cast<uint64_t>(i) << (52 - bit)
                                     : static_cast<uint64_t>(i) >> (bit - 52);
      return {(static_cast<uint64_t>(1023 + bit) << 52) | (sig & kFp64FractionMask)};
    }
  }
  __aicore__ static inline Real FromFloat(float f) {
    if constexpr (sizeof(T) == 4) return {f};
    else {
      if (f == 0) return {0};
      union { float value; uint32_t bits; } a{f};
      return {((uint64_t(a.bits >> 23) + (1023 - 127)) << 52) |
              (uint64_t(a.bits & 0x7fffff) << 29)};
    }
  }
  __aicore__ inline Real operator+(Real b) const {
    if constexpr (sizeof(T) == 4) return {x + b.x};
    else return {AddFp64Bits(x, b.x)};
  }
  __aicore__ inline Real operator-(Real b) const {
    if constexpr (sizeof(T) == 4) return {x - b.x};
    else return {SubFp64Bits(x, b.x)};
  }
  __aicore__ inline Real operator*(Real b) const {
    if constexpr (sizeof(T) == 4) return {x * b.x};
    else return {MulFp64Bits(x, b.x)};
  }
  __aicore__ inline Real operator/(Real b) const {
    if constexpr (sizeof(T) == 4) return {x / b.x};
    else return {DivFp64Bits(x, b.x)};
  }
  __aicore__ inline bool Valid() const {
    if constexpr (sizeof(T) == 4) return x >= 0 && x < __builtin_inff();
    else return x < 0x7ff0000000000000ULL;
  }
};

class LaborRandom {
 public:
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(buf_, 32);
    sv_ = pipe->AllocEventID<HardEvent::S_V>();
    vs_ = pipe->AllocEventID<HardEvent::V_S>();
  }

  __aicore__ inline float Sample(uint64_t node, const __gm__ LaborTiling& t) {
    const uint64_t stream = (node << 1) | 1;
    uint64_t s = (t.seeds[0] + stream) * multiplier + stream;
    if (t.seeds[0] == t.seeds[1]) return Uniform(s, stream);
    uint64_t s2 = (t.seeds[1] + stream) * multiplier + stream;
    const float z = t.seedWeights[0] * Normal(s, stream) +
                    t.seedWeights[1] * Normal(s2, stream);
    // Abramowitz and Stegun 26.2.17, absolute CDF error below 8e-8.
    const float a = z < 0 ? -z : z;
    const float k = 1.0f / (1.0f + 0.2316419f * a);
    const float poly = k * (0.319381530f + k * (-0.356563782f +
        k * (1.781477937f + k * (-1.821255978f + k * 1.330274429f))));
    const float tail = 0.3989422804f * Eval<false>(-0.5f * a * a) * poly;
    return z < 0 ? tail : 1.0f - tail;
  }

 private:
  static constexpr uint64_t multiplier = 6364136223846793005ULL;
  __aicore__ inline float Uniform(uint64_t& state, uint64_t stream) {
    const uint64_t previous = state;
    state = previous * multiplier + stream;
    const uint32_t bits = ((previous >> 18) ^ previous) >> 27;
    const uint32_t rot = previous >> 59;
    const uint32_t sample = (bits >> rot) | (bits << ((32 - rot) & 31));
    const float f = (static_cast<float>(static_cast<int32_t>(sample >> 16)) * 65536.0f +
                     static_cast<float>(static_cast<int32_t>(sample & 0xffff))) * 0x1p-32f;
    return f < 1.0f ? f : 0x1.fffffep-1f;
  }
  template <bool log>
  __aicore__ inline float Eval(float v) {
    auto tmp = buf_.Get<float>();
    tmp.SetValue(0, v);
    SetFlag<HardEvent::S_V>(sv_);
    WaitFlag<HardEvent::S_V>(sv_);
    if constexpr (log) Ln(tmp, tmp, 1);
    else Exp(tmp, tmp, 1);
    SetFlag<HardEvent::V_S>(vs_);
    WaitFlag<HardEvent::V_S>(vs_);
    return tmp.GetValue(0);
  }
  __aicore__ inline float Normal(uint64_t& state, uint64_t stream) {
    float x, y, r;
    do {
      x = 2 * Uniform(state, stream) - 1;
      y = 2 * Uniform(state, stream) - 1;
      r = x*x + y*y;
    } while (r > 1.0f || r == 0);
    return y * sqrt(-2.0f * Eval<true>(r) / r);
  }
  TBuf<TPosition::VECCALC> buf_;
  int32_t sv_, vs_;
};

// Dense column probabilities are read by the subsequent scalar, indirect
// edge pass. Flush its previous GM stores before moving the vector tiles.
template <typename T>
struct LaborColumns {
  static constexpr uint32_t tile = 256;
  TBuf<TPosition::VECCALC> buffer;
  __aicore__ inline void Init(TPipe* pipe) { pipe->InitBuffer(buffer, 2 * tile * sizeof(T)); }
  __aicore__ inline void Update(__gm__ T* dst, __gm__ T* src, int64_t count,
                                bool multiply, T scale) {
    GlobalTensor<T> out, in;
    out.SetGlobalBuffer(dst);
    if (src) in.SetGlobalBuffer(src);
    DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(out);
    PipeBarrier<PIPE_ALL>();
    auto x = buffer.Get<T>(), y = x[tile];
    if (!src) Duplicate(x.template ReinterpretCast<uint32_t>(), uint32_t{0}, tile * sizeof(T) / 4);
    for (int64_t i = 0; i < count; i += tile) {
      uint32_t n = count - i < tile ? static_cast<uint32_t>(count - i) : tile;
      const DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
      const DataCopyPadExtParams<T> noPad{false, 0, 0, 0};
      if (src) DataCopyPad(x, in[i], cp, noPad);
      if constexpr (sizeof(T) == 4) {
        if (multiply) {
          if (src != dst) DataCopyPad(y, out[i], cp, noPad);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          if (src == dst) Muls(x, x, scale, n);
          else Mul(x, x, y, n);
        }
      }
      PipeBarrier<PIPE_ALL>();
      DataCopyPad(out[i], x, cp);
      PipeBarrier<PIPE_ALL>();
    }
  }
};

template <typename Id, typename T>
class Labor {
  using R = Real<T>;
 public:
  __aicore__ inline int64_t Run(
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR eid, GM_ADDR rows, GM_ADDR prob, GM_ADDR nids,
      GM_ADDR rowState, GM_ADDR colState, GM_ADDR outR, GM_ADDR outC, GM_ADDR outE, GM_ADDR outW,
      const __gm__ LaborTiling& t, TPipe* pipe) {
    ptr_ = reinterpret_cast<const __gm__ Id*>(indptr);
    cols_ = reinterpret_cast<const __gm__ Id*>(indices);
    eid_ = reinterpret_cast<const __gm__ Id*>(eid);
    rows_ = reinterpret_cast<const __gm__ Id*>(rows);
    weights_ = reinterpret_cast<const __gm__ T*>(prob);
    if (!rowState) {
      int64_t total = 0;
      for (int64_t i = 0; i < t.rows; ++i) {
        const int64_t row = rows_[i];
        if (row < 0 || row >= t.numRows) return -1;
        const int64_t b = ptr_[row], e = ptr_[row+1];
        if (b < 0 || e < b || e > t.nnz || total > INT64_MAX - (e - b)) return -1;
        total += e - b;
      }
      return total;
    }
    LaborColumns<T> dense;
    dense.Init(pipe);
    cs_ = reinterpret_cast<__gm__ T*>(rowState);
    ds_ = cs_ + t.rows;
    squares_ = ds_ + t.rows;
    scales_ = squares_ + t.rows;
    pi_ = reinterpret_cast<__gm__ T*>(colState);
    next_ = pi_ ? pi_ + t.columns : nullptr;
    const R zero = R::FromCount(0), one = R::FromCount(1);
    int64_t maxDegree = 1;
    for (int64_t i = 0; i < t.rows; ++i) {
      const int64_t b = ptr_[rows_[i]], e = ptr_[rows_[i]+1];
      if (e - b > maxDegree) maxDegree = e - b;
      R scale = zero;
      for (int64_t j = b; j < e; ++j) {
        if (cols_[j] < 0 || cols_[j] >= t.columns) return -1;
        if (weights_) {
          if (Edge(j) < 0 || Edge(j) >= t.probLength) return -1;
          R w = RawWeight(j);
          if (!w.Valid()) return -1;
          if (scale.x < w.x) scale = w;
        }
      }
      // Sampling and the normalized importance weights are invariant to a
      // positive row scale. Normalize before squaring to avoid overflow or
      // underflow when all weights in a row have extreme magnitudes.
      scales_[i] = scale.x ? scale.x : one.x;
      R sum = R::FromCount(e - b), square = sum;
      if (weights_) {
        sum = zero;
        square = zero;
        for (int64_t j = b; j < e; ++j) {
          R w = Weight(i, j);
          sum = sum + w;
          square = square + w * w;
        }
      }
      ds_[i] = sum.x;
      squares_[i] = square.x;
      cs_[i] = sum.x ? (R::FromCount(t.fanout) / sum).x : zero.x;
    }
    R previous = R::FromCount(maxDegree) * R::FromCount(t.rows);
    bool usePi = false;
    const R tol = R::FromFloat(0.9999f);
    for (int64_t it = 0; it < t.iterations || t.iterations < 0; ++it) {
      if (!weights_ || it) {
        if (t.columns >= 64) dense.Update(next_, nullptr, t.columns, false, 0);
        else for (int64_t v = 0; v < t.columns; ++v) next_[v] = 0;
        for (int64_t i = 0; i < t.rows; ++i) {
          for (int64_t j = ptr_[rows_[i]]; j < ptr_[rows_[i]+1]; ++j) {
            R factor{cs_[i]};
            if (weights_ && it == 1) factor = factor * Weight(i, j);
            const Id v = cols_[j];
            if (next_[v] < factor.x) next_[v] = factor.x;
          }
        }
        if (t.columns >= 64 && (!usePi || sizeof(T) == 4)) {
          dense.Update(pi_, next_, t.columns, usePi, 0);
        } else {
          for (int64_t v = 0; v < t.columns; ++v)
            pi_[v] = usePi ? (R{pi_[v]} * R{next_[v]}).x : next_[v];
        }
        usePi = true;
      }
      for (int64_t i = 0; i < t.rows; ++i) {
        const int64_t b = ptr_[rows_[i]], e = ptr_[rows_[i]+1], degree = e - b;
        const R d{ds_[i]};
        if (!degree || !d.x) continue;
        const R k = R::FromCount(degree < t.fanout ? degree : t.fanout);
        R target = d * d / k;
        if (weights_) target = (one / k - one / R::FromCount(degree)) * d * d + R{squares_[i]};
        R c{cs_[i]};
        for (;;) {
          R variance = zero;
          for (int64_t j = b; j < e; ++j) {
            R w = Weight(i, j);
            if (!w.x) continue;
            R p = Cap(c * (usePi ? R{pi_[cols_[j]]} : w));
            variance = variance + w * w / p;
          }
          const R next = c * (variance / target);
          if (!next.Valid()) return -1;
          const bool stable = next.x == c.x ||
              (variance.x <= target.x ? variance.x >= (tol * target).x :
                                        target.x >= (tol * variance).x);
          c = next;
          if (stable) break;
        }
        cs_[i] = c.x;
      }
      if (usePi) {
        R expected = zero;
        for (int64_t v = 0; v < t.columns; ++v) expected = expected + Cap(R{pi_[v]});
        if (expected.x >= (tol * previous).x) break;
        previous = expected;
      }
    }
    auto nidsData = reinterpret_cast<const __gm__ Id*>(nids);
    auto outRows = reinterpret_cast<__gm__ Id*>(outR);
    auto outCols = reinterpret_cast<__gm__ Id*>(outC);
    auto outEdges = reinterpret_cast<__gm__ Id*>(outE);
    auto imp = reinterpret_cast<__gm__ T*>(outW);
    LaborRandom random;
    random.Init(pipe);
    int64_t count = 0;
    for (int64_t i = 0; i < t.rows; ++i) {
      const int64_t start = count;
      R norm = zero;
      const Id row = rows_[i];
      for (int64_t j = ptr_[row]; j < ptr_[row+1]; ++j) {
        Id col = cols_[j];
        R w = Weight(i, j);
        R p = Cap(R{cs_[i]} * (usePi ? R{pi_[col]} : w));
        if (!p.x || R::FromFloat(random.Sample(nidsData ? nidsData[col] : col, t)).x > p.x)
          continue;
        outRows[count] = row;
        outCols[count] = col;
        outEdges[count] = Edge(j);
        if (imp) {
          R weight = w / p;
          norm = norm + weight;
          imp[count] = weight.x;
        }
        ++count;
      }
      if (imp && norm.x) {
        R scale = R::FromCount(count - start) / norm;
        if (sizeof(T) == 4 && count - start >= 64) {
          dense.Update(imp + start, imp + start, count - start, true, scale.x);
        } else {
          for (int64_t j = start; j < count; ++j) imp[j] = (scale * R{imp[j]}).x;
        }
      }
    }
    return count;
  }

 private:
  __aicore__ inline R Cap(R p) const { return p.x < R::FromCount(1).x ? p : R::FromCount(1); }
  __aicore__ inline int64_t Edge(int64_t j) const { return eid_ ? eid_[j] : j; }
  __aicore__ inline R RawWeight(int64_t j) const {
    T w = weights_[Edge(j)];
    if constexpr (sizeof(T) == 8) {
      if (w == (uint64_t{1} << 63)) w = 0;
    }
    return {w};
  }
  __aicore__ inline R Weight(int64_t row, int64_t j) const {
    return weights_ ? RawWeight(j) / R{scales_[row]} : R::FromCount(1);
  }
  const __gm__ Id *ptr_, *cols_, *eid_, *rows_;
  const __gm__ T* weights_;
  __gm__ T *cs_, *ds_, *squares_, *scales_, *pi_, *next_;
};

}  // namespace

extern "C" __global__ __aicore__ void labor_sampling(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR eid, GM_ADDR rows, GM_ADDR prob,
    GM_ADDR nids, GM_ADDR rowState, GM_ADDR colState, GM_ADDR outR, GM_ADDR outC,
    GM_ADDR outE, GM_ADDR outW, GM_ADDR count, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  auto& t = *reinterpret_cast<const __gm__ LaborTiling*>(tiling);
  TPipe pipe;
  int64_t n;
#define RUN_LABOR(ID, WEIGHT) do {                                            \
    Labor<ID, WEIGHT> kernel;                                                 \
    n = kernel.Run(indptr, indices, eid, rows, prob, nids, rowState, colState, \
                   outR, outC, outE, outW, t, &pipe);                         \
  } while (0)
  if (t.idBytes == 4) {
    if (t.probBytes == 4) RUN_LABOR(int32_t, float);
    else RUN_LABOR(int32_t, uint64_t);
  } else {
    if (t.probBytes == 4) RUN_LABOR(int64_t, float);
    else RUN_LABOR(int64_t, uint64_t);
  }
#undef RUN_LABOR
  GlobalTensor<int64_t> result;
  result.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(count));
  result.SetValue(0, n);
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(result);
}
