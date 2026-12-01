#include "adjacency_scan.h"
#include "fp64_arithmetic.h"
#include "random_walk_tiling.h"
#include "sparse_output_buffer.h"

using namespace AscendC;
namespace {
constexpr uint64_t kOne = 0x3ff0000000000000ULL;
constexpr uint64_t kInfinity = 0x7ff0000000000000ULL;

class WalkerRandom {
 public:
  __aicore__ inline WalkerRandom(uint64_t key, uint64_t walker) {
    state_ = key ^ Mix(walker);
  }
  __aicore__ inline uint64_t Uniform() {
    // The FP64 bit pattern of a draw on [0,1) with 52 random fraction bits.
    return SubFp64Bits(kOne | (Next() >> 12), kOne);
  }
  __aicore__ inline uint64_t Index(uint64_t bound) {
    const uint64_t minimum = (0ULL - bound) % bound;
    uint64_t x;
    do { x = Next(); } while (x < minimum);
    return x % bound;
  }
 private:
  __aicore__ static inline uint64_t Mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  __aicore__ inline uint64_t Next() {
    state_ += 0x9e3779b97f4a7c15ULL;
    return Mix(state_);
  }
  uint64_t state_;
};

// Read a nonnegative FP32/FP64 weight into the binary64 arithmetic used on
// 910B. Invalid probabilities use infinity as a sentinel. Both zeros are valid.
__aicore__ inline uint64_t Probability(uint64_t address, uint32_t bits, int64_t i) {
  if (bits == 64) {
    uint64_t x = reinterpret_cast<const __gm__ uint64_t*>(address)[i];
    return x == (1ULL << 63) ? 0 : x;
  }
  const uint32_t x = reinterpret_cast<const __gm__ uint32_t*>(address)[i];
  if ((x << 1) == 0) return 0;
  if (x >= 0x7f800000U) return kInfinity;
  const uint64_t fraction = x & 0x7fffffU;
  const int32_t exp = x >> 23;
  if (exp) return (static_cast<uint64_t>(exp + 896) << 52) | (fraction << 29);
  const int32_t highest = 63 - CountLeadingZero(fraction);
  return (static_cast<uint64_t>(874 + highest) << 52) |
         ((fraction << (52 - highest)) & kFp64FractionMask);
}

__aicore__ inline uint64_t Scale(uint64_t w, int32_t maxExp) {
  if (w == 0) return 0;
  int32_t exp;
  const uint64_t sig = NormalizeFp64Bits(w, exp);
  return RoundFp64Bits(0, 1023 + exp - maxExp, sig << 3);
}

// DGL's directed node2vec convention checks candidate -> previous, including
// when the incoming walk edge itself has no reverse edge.
template <typename Id>
__aicore__ inline bool HasReturnEdge(
    const __gm__ RandomWalkStep& step, Id candidate, Id previous,
    dgl_ascend::AdjacencyScan<Id>& scan) {
  const auto* ptr = reinterpret_cast<const __gm__ Id*>(step.indptr);
  const auto* col = reinterpret_cast<const __gm__ Id*>(step.indices);
  Id lo = ptr[candidate], hi = ptr[candidate + 1];
  if (step.sorted) {
    const Id end = hi;
    while (lo < hi) {
      const Id mid = lo + (hi - lo) / 2;
      if (col[mid] < previous) lo = mid + 1;
      else hi = mid;
    }
    return lo < end && col[lo] == previous;
  }
  return scan.Contains(col + lo, static_cast<int64_t>(hi) - lo, previous);
}

struct TransitionWeight {
  uint64_t mantissa;
  int32_t exponent;
};

template <typename Id>
__aicore__ inline TransitionWeight Weight(
    const __gm__ RandomWalkStep& step, const __gm__ Id* map, Id pos,
    Id previous, int32_t& error, dgl_ascend::AdjacencyScan<Id>& scan) {
  const uint64_t w = step.weights
      ? Probability(step.weights, step.weightBits, map ? map[pos] : pos) : kOne;
  if (!w) return {0, 0};
  if (w >= kInfinity) {
    error = 1;
    return {0, 0};
  }
  uint64_t divisor = kOne;
  if (previous >= 0 && (step.returnParam != kOne || step.exploreParam != kOne)) {
    const auto candidate = reinterpret_cast<const __gm__ Id*>(step.indices)[pos];
    if (candidate == previous) divisor = step.returnParam;
    else if (step.exploreParam != kOne && !HasReturnEdge(step, candidate, previous, scan))
      divisor = step.exploreParam;
  }
  int32_t wExp;
  const uint64_t wMantissa = kOne | (NormalizeFp64Bits(w, wExp) & kFp64FractionMask);
  if (divisor == kOne) return {wMantissa, wExp - 1023};
  // Divide significands separately so even extreme p/q cannot overflow or
  // underflow all of a row's probabilities before normalisation.
  int32_t dExp;
  const uint64_t dMantissa = kOne | (NormalizeFp64Bits(divisor, dExp) & kFp64FractionMask);
  return {DivFp64Bits(wMantissa, dMantissa), wExp - dExp};
}

template <typename Id>
__aicore__ inline Id WeightedPick(
    const __gm__ RandomWalkStep& step, const __gm__ Id* map, Id begin, Id end,
    Id previous, WalkerRandom& rng, int32_t& error, dgl_ascend::AdjacencyScan<Id>& scan) {
  constexpr int32_t empty = -4096;
  int32_t peak = empty;
  for (Id i = begin; i < end; ++i) {
    const auto w = Weight(step, map, i, previous, error, scan);
    if (error) return -1;
    if (w.mantissa && w.exponent > peak) peak = w.exponent;
  }
  if (peak == empty) return -1;
  uint64_t sum = 0;
  for (Id i = begin; i < end; ++i) {
    const auto w = Weight(step, map, i, previous, error, scan);
    sum = AddFp64Bits(sum, Scale(w.mantissa, 1023 + peak - w.exponent));
  }
  const uint64_t target = MulFp64Bits(rng.Uniform(), sum);
  uint64_t cumulative = 0;
  Id lastPositive = -1;
  for (Id i = begin; i < end; ++i) {
    const auto w = Weight(step, map, i, previous, error, scan);
    if (!w.mantissa) continue;
    lastPositive = i;
    cumulative = AddFp64Bits(cumulative, Scale(w.mantissa, 1023 + peak - w.exponent));
    if (target < cumulative) return i;
  }
  return lastPositive;
}

template <typename Id>
__aicore__ inline void Walk(
    const __gm__ RandomWalkStep* steps, const __gm__ Id* seed, GM_ADDR restart,
    GM_ADDR traces, GM_ADDR eids, GM_ADDR status, int64_t count, int64_t length,
    int64_t nodes, uint64_t key, uint64_t scalarRestart, uint32_t restartBits) {
  const uint32_t block = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t chunk = count / blocks;
  const int64_t begin = chunk * block + (block < count % blocks ? block : count % blocks);
  const int64_t end = begin + chunk + (block < count % blocks);
  TPipe pipe;
  dgl_ascend::AdjacencyScan<Id> scan;
  scan.Init(&pipe);
  SparseOutputBuffer<Id> paths, edges;
  SparseOutputBuffer<int32_t> flags;
  paths.Init(&pipe, traces, begin * (length + 1));
  edges.Init(&pipe, eids, begin * length);
  flags.Init(&pipe, status, block);
  int32_t error = 0;
  for (int64_t walker = begin; walker < end; ++walker) {
    WalkerRandom rng(key, walker);
    Id current = seed[walker], previous = -1;
    paths.Append(current);
    if (current < 0 || current >= nodes) {
      error = 1;
      current = -1;
    }
    for (int64_t i = 0; i < length; ++i) {
      if (current < 0) {
        paths.AppendRepeated(static_cast<Id>(-1), length - i);
        edges.AppendRepeated(static_cast<Id>(-1), length - i);
        break;
      }
      Id next = -1, edge = -1;
      {
        const auto& step = steps[i];
        const uint64_t stop = restartBits
            ? Probability(reinterpret_cast<uint64_t>(restart), restartBits, i) : scalarRestart;
        if (stop > kOne || current >= step.rows) error = 1;
        else if (!stop || rng.Uniform() >= stop) {
          const auto* ptr = reinterpret_cast<const __gm__ Id*>(step.indptr);
          const auto* map = reinterpret_cast<const __gm__ Id*>(step.eids);
          const Id first = ptr[current], last = ptr[current + 1];
          if (first < last) {
            const bool biased = previous >= 0 &&
                (step.returnParam != kOne || step.exploreParam != kOne);
            const Id pos = step.weights || biased
                ? WeightedPick(step, map, first, last, previous, rng, error, scan)
                : static_cast<Id>(first + rng.Index(last - first));
            if (pos >= 0) {
              next = reinterpret_cast<const __gm__ Id*>(step.indices)[pos];
              edge = map ? map[pos] : pos;
            }
          }
        }
      }
      paths.Append(next);
      edges.Append(edge);
      previous = current;
      current = next;
    }
  }
  paths.Flush();
  edges.Flush();
  flags.Append(error);
  flags.Flush();
}
}  // namespace

extern "C" __global__ __aicore__ void random_walk(
    GM_ADDR descriptors, GM_ADDR seeds, GM_ADDR restart, GM_ADDR traces,
    GM_ADDR eids, GM_ADDR status, int64_t count, int64_t steps, int64_t nodes,
    uint64_t key, uint64_t scalarRestart, uint32_t restartBits, uint32_t idBits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto* path = reinterpret_cast<const __gm__ RandomWalkStep*>(descriptors);
#define WALK(I) Walk(path, reinterpret_cast<const __gm__ I*>(seeds), restart, traces, \
                     eids, status, count, steps, nodes, key, scalarRestart, restartBits)
  if (idBits == 32) WALK(int32_t);
  else WALK(int64_t);
#undef WALK
}
