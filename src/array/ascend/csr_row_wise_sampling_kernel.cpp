/**
 * Copyright (c) 2026 by Contributors
 * @brief Parallel, weighted CSR sampling using a sum tree for each seed row.
 */
#include "csr_row_wise_sampling_tiling.h"
#include "fp64_arithmetic.h"
#include "sparse_output_buffer.h"

using namespace AscendC;
namespace {

// Positive binary weights have a 53-bit significand and a 12-bit biased
// exponent. This covers subnormal doubles and sums exceeding DBL_MAX.
constexpr uint64_t kOne = (1023ULL + 53) << 52;
__aicore__ inline uint64_t Weight(
    GM_ADDR values, int64_t i, SamplingDtype dtype) {
  if (dtype == SamplingDtype::Float64) {
    uint64_t w = reinterpret_cast<__gm__ uint64_t*>(values)[i];
    if (!w || w >= 0x7ff0000000000000ULL) return 0;
    int32_t exponent;
    auto sig = NormalizeFp64Bits(w, exponent);
    return (static_cast<uint64_t>(exponent + 53) << 52) |
           (sig & kFp64FractionMask);
  }
  if (dtype == SamplingDtype::Float32) {
    uint32_t w = reinterpret_cast<__gm__ uint32_t*>(values)[i];
    if (!w || w >= 0x7f800000U) return 0;
    int32_t exp = w >> 23;
    uint32_t sig = w & 0x7fffffU;
    if (!exp) {
      uint32_t shift =
          static_cast<uint32_t>(CountLeadingZero(static_cast<uint64_t>(sig))) -
          40;
      sig <<= shift;
      exp = 1 - static_cast<int32_t>(shift);
    }
    return (static_cast<uint64_t>(exp + 1023 - 127 + 53) << 52) |
           (static_cast<uint64_t>(sig & 0x7fffffU) << 29);
  }
  int32_t w = dtype == SamplingDtype::Uint8
                  ? reinterpret_cast<__gm__ uint8_t*>(values)[i]
                  : reinterpret_cast<__gm__ int8_t*>(values)[i];
  if (w <= 0) return 0;
  uint32_t exp =
      63 - static_cast<uint32_t>(CountLeadingZero(static_cast<uint64_t>(w)));
  return kOne + (static_cast<uint64_t>(exp) << 52) +
         ((static_cast<uint64_t>(w) << (52 - exp)) & kFp64FractionMask);
}

__aicore__ inline uint64_t Aligned(uint64_t w, uint64_t exponent) {
  if (!w) return 0;
  uint64_t shift = exponent - (w >> 52);
  return shift > 52 ? 0 : (kFp64HiddenBit | (w & kFp64FractionMask)) >> shift;
}

__aicore__ inline uint64_t Sum(uint64_t a, uint64_t b) {
  if (!a || !b) return a | b;
  uint64_t exp = (a > b ? a : b) >> 52;
  uint64_t sum = Aligned(a, exp) + Aligned(b, exp);
  if (sum >= (kFp64HiddenBit << 1)) {
    sum >>= 1;
    ++exp;
  }
  return (exp << 52) | (sum & kFp64FractionMask);
}

__aicore__ inline uint64_t Random(uint64_t& state) {
  uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__aicore__ inline bool PickRight(uint64_t a, uint64_t b, uint64_t& state) {
  if (!a || !b) return b != 0;
  const uint64_t exp = (a > b ? a : b) >> 52;
  const uint64_t left = Aligned(a, exp), total = left + Aligned(b, exp);
  // Rejection removes modulo bias for non-power-of-two totals.
  uint64_t lower = (uint64_t(0) - total) % total, r;
  do {
    r = Random(state);
  } while (r < lower);
  return (r % total) >= left;
}

template <typename I>
__aicore__ inline uint64_t EdgeWeight(
    GM_ADDR weights, __gm__ I* data, __gm__ I* tagRow, int64_t start, int64_t j,
    const __gm__ WeightedSamplingTiling& t) {
  int64_t idx = data ? data[start + j] : start + j;
  if (tagRow) {
    // upper_bound handles empty buckets between two occupied tags.
    int64_t lo = 0, hi = t.weights;
    while (lo < hi) {
      int64_t mid = lo + (hi - lo) / 2;
      if (tagRow[mid + 1] <= j)
        lo = mid + 1;
      else
        hi = mid;
    }
    idx = lo;
  }
  return idx >= 0 && idx < t.weights ? Weight(weights, idx, t.dtype) : 0;
}

template <typename I>
__aicore__ inline void Sample(
    __gm__ I* ptr, __gm__ I* col, __gm__ I* eid, __gm__ I* rows,
    GM_ADDR weights, __gm__ I* tags, GM_ADDR count, GM_ADDR sizes,
    GM_ADDR scratch, GM_ADDR outRow, GM_ADDR outCol, GM_ADDR outId,
    const __gm__ WeightedSamplingTiling& t, bool prepare, TPipe* pipe) {
  int64_t block = GetBlockIdx(), blocks = GetBlockNum();
  int64_t begin = t.rows * block / blocks, end = t.rows * (block + 1) / blocks;
  SparseOutputBuffer<int64_t> counts, requested;
  SparseOutputBuffer<I> rowOut, colOut, idOut;
  __gm__ int64_t* offsets = reinterpret_cast<__gm__ int64_t*>(count);
  __gm__ int64_t* storage = reinterpret_cast<__gm__ int64_t*>(sizes);
  __gm__ uint64_t* tree = nullptr;
  if (prepare) {
    counts.Init(pipe, count, begin);
    requested.Init(pipe, sizes, block);
  } else {
    rowOut.Init(pipe, outRow, offsets[begin]);
    colOut.Init(pipe, outCol, offsets[begin]);
    idOut.Init(pipe, outId, offsets[begin]);
    if (scratch)
      tree = reinterpret_cast<__gm__ uint64_t*>(scratch) + storage[block];
  }
  int64_t maxDegree = 0;
  for (int64_t i = begin; i < end; ++i) {
    I row = rows[i];
    if (row < 0 || row >= t.graphRows) {
      if (prepare) counts.Append(0);
      continue;
    }
    int64_t start = ptr[row],
            degree = static_cast<int64_t>(ptr[row + 1]) - start;
    __gm__ I* tagRow = tags ? tags + row * (t.weights + 1) : nullptr;
    if (prepare) {
      int64_t active = 0;
      for (int64_t j = 0; j < degree; ++j)
        active += EdgeWeight(weights, eid, tagRow, start, j, t) != 0;
      int64_t picks =
          t.fanout < 0
              ? active
              : (t.replace && active ? t.fanout
                                     : (active < t.fanout ? active : t.fanout));
      counts.Append(picks);
      if (picks && t.fanout >= 0 && (t.replace || picks == t.fanout) &&
          degree > maxDegree)
        maxDegree = degree;
      continue;
    }
    const int64_t picks = offsets[i + 1] - offsets[i];
    if (!picks) continue;
    rowOut.AppendRepeated(row, picks);
    if (t.fanout < 0 || (!t.replace && picks < t.fanout)) {
      for (int64_t j = 0; j < degree; ++j) {
        if (!EdgeWeight(weights, eid, tagRow, start, j, t)) continue;
        colOut.Append(col[start + j]);
        idOut.Append(eid ? eid[start + j] : start + j);
      }
      continue;
    }
    for (int64_t j = 0; j < degree; ++j)
      tree[degree + j] = EdgeWeight(weights, eid, tagRow, start, j, t);
    for (int64_t n = degree - 1; n > 0; --n)
      tree[n] = Sum(tree[2 * n], tree[2 * n + 1]);
    uint64_t state =
        t.seed ^ (static_cast<uint64_t>(i) * 0x94d049bb133111ebULL);
    for (int64_t p = 0; p < picks; ++p) {
      int64_t n = 1;
      while (n < degree)
        n = 2 * n + PickRight(tree[2 * n], tree[2 * n + 1], state);
      int64_t edge = start + n - degree;
      colOut.Append(col[edge]);
      idOut.Append(eid ? eid[edge] : edge);
      if (!t.replace) {
        tree[n] = 0;
        for (n /= 2; n; n /= 2) tree[n] = Sum(tree[2 * n], tree[2 * n + 1]);
      }
    }
  }
  if (prepare) {
    counts.Flush();
    requested.Append(((2 * maxDegree + 15) / 16) * 16);
    requested.Flush();
  } else {
    rowOut.Flush();
    colOut.Flush();
    idOut.Flush();
  }
}
}  // namespace

extern "C" __global__ __aicore__ void csr_sample_weighted(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR rows, GM_ADDR weights,
    GM_ADDR tags, GM_ADDR counts, GM_ADDR sizes, GM_ADDR scratch,
    GM_ADDR outRow, GM_ADDR outCol, GM_ADDR outId, GM_ADDR tiling,
    uint32_t bits, uint32_t prepare) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  const __gm__ WeightedSamplingTiling& t =
      *reinterpret_cast<__gm__ WeightedSamplingTiling*>(tiling);
#define SAMPLE(I)                                                          \
  Sample(                                                                  \
      reinterpret_cast<__gm__ I*>(ptr), reinterpret_cast<__gm__ I*>(col),  \
      reinterpret_cast<__gm__ I*>(eid), reinterpret_cast<__gm__ I*>(rows), \
      weights, reinterpret_cast<__gm__ I*>(tags), counts, sizes, scratch,  \
      outRow, outCol, outId, t, prepare, &pipe)
  if (bits == 32)
    SAMPLE(int32_t);
  else
    SAMPLE(int64_t);
#undef SAMPLE
}
