#include "bfloat16_bits.h"
#include "fp64_arithmetic.h"
#include "feature_tile.h"
#include "grouped_mm_tiling.h"
#include "sparse_output_buffer.h"

namespace {
using namespace AscendC;
using dgl::aten::ascend::GroupedMM;
using dgl::aten::ascend::GroupedMMTiling;

__aicore__ inline int64_t RowIndex(GM_ADDR ptr, uint32_t bits, int64_t i) {
  if (!ptr) return i;
  return bits == 64 ? reinterpret_cast<const __gm__ int64_t*>(ptr)[i]
                    : reinterpret_cast<const __gm__ int32_t*>(ptr)[i];
}

__aicore__ inline int64_t LowerBound(GM_ADDR ptr, uint32_t bits, int64_t n, int64_t value) {
  int64_t l = 0, r = n;
  while (l < r) {
    const auto mid = l + (r - l) / 2;
    if (RowIndex(ptr, bits, mid) < value) l = mid + 1;
    else r = mid;
  }
  return l;
}

template <typename T>
struct MatmulMath {
  using Acc = float;
  __aicore__ static inline Acc Add(Acc x, Acc y) { return x + y; }
  __aicore__ static inline Acc Product(T x, T y) { return static_cast<float>(x) * static_cast<float>(y); }
  __aicore__ static inline T Store(Acc x) { return static_cast<T>(x); }
};
template <>
struct MatmulMath<uint16_t> : MatmulMath<float> {
  __aicore__ static inline Acc Product(uint16_t x, uint16_t y) {
    return dgl::ascend::BFloat16ToFloat(x) * dgl::ascend::BFloat16ToFloat(y);
  }
  __aicore__ static inline uint16_t Store(Acc x) { return dgl::ascend::FloatToBFloat16(x); }
};
template <>
struct MatmulMath<uint64_t> {
  using Acc = uint64_t;
  __aicore__ static inline Acc Add(Acc x, Acc y) { return AddFp64Bits(x, y); }
  __aicore__ static inline Acc Product(Acc x, Acc y) { return MulFp64Bits(x, y); }
  __aicore__ static inline uint64_t Store(Acc x) { return x; }
};

template <typename T>
__aicore__ inline void MatmulElements(
    const __gm__ GroupedMMTiling& p, GM_ADDR a_base, GM_ADDR b_base, GM_ADDR output,
    GM_ADDR ia, GM_ADDR ib, GM_ADDR sorted_c, GM_ADDR order,
    const __gm__ int64_t* offsets) {
  using Math = MatmulMath<T>;
  const auto* a = reinterpret_cast<const __gm__ T*>(a_base);
  const auto* b = reinterpret_cast<const __gm__ T*>(b_base);
  const int64_t size = p.outputs, width = p.n, inner = p.k;
  const bool outer = p.mode == GroupedMM::GatherOuter || p.mode == GroupedMM::SegmentOuter;
  const int64_t stride = outer ? inner * width : width;
  const int64_t chunk = (size + GetBlockNum() - 1) / GetBlockNum();
  const int64_t first = chunk * GetBlockIdx();
  const int64_t last = first + chunk < size ? first + chunk : size;
  TPipe pipe;
  SparseOutputBuffer<T> result;
  result.Init(&pipe, output, first);
  int64_t prev = -1, from = 0, to = 0, segment = 0;
  for (int64_t i = first; i < last; ++i) {
    const int64_t group = i / stride, col = i % width;
    if (group != prev) {
      if (p.mode == GroupedMM::SegmentOuter) {
        from = offsets[group];
        to = offsets[group + 1];
      } else if (sorted_c) {
        from = LowerBound(sorted_c, p.c_bits, p.rows, group);
        to = LowerBound(sorted_c, p.c_bits, p.rows, group + 1);
      } else {
        from = group;
        to = group + 1;
        if (offsets) {
          segment = LowerBound(reinterpret_cast<GM_ADDR>(const_cast<__gm__ int64_t*>(offsets)),
                               64, p.b_rows + 1, group + 1) - 1;
        }
      }
      prev = group;
    }
    typename Math::Acc acc = 0;
    for (int64_t pos = from; pos < to; ++pos) {
      const int64_t row = RowIndex(order, 64, pos);
      const int64_t left = RowIndex(ia, p.a_bits, row);
      const int64_t right = offsets && !outer ? segment : RowIndex(ib, p.b_bits, row);
      if (outer) {
        const auto feature = (i % stride) / width;
        acc = Math::Add(acc, Math::Product(a[left * inner + feature], b[right * width + col]));
      } else {
        typename Math::Acc dot = 0;
        for (int64_t j = 0; j < inner; ++j) {
          const auto b_index = p.mode == GroupedMM::SegmentTranspose ? col * inner + j : j * width + col;
          dot = Math::Add(dot, Math::Product(a[left * inner + j], b[right * inner * width + b_index]));
        }
        acc = Math::Add(acc, dot);
      }
    }
    result.Append(Math::Store(acc));
  }
  result.Flush();
}

template <typename T>
__aicore__ inline float ScalarFeature(T x) {
  if constexpr (std::is_same<T, uint16_t>::value)
    return dgl::ascend::BFloat16ToFloat(x);
  else
    return static_cast<float>(x);
}

// Adjacent output columns share the gathered row pair and its left factor.
// The transpose case instead reduces contiguous inner-product tiles.
template <typename T>
__aicore__ inline void MatmulTiles(
    const __gm__ GroupedMMTiling& p, GM_ADDR aBase, GM_ADDR bBase, GM_ADDR output,
    GM_ADDR ia, GM_ADDR ib, GM_ADDR sorted, GM_ADDR order,
    const __gm__ int64_t* offsets) {
  namespace ft = dgl::ascend::feature;
  const auto* a = reinterpret_cast<const __gm__ T*>(aBase);
  const auto* b = reinterpret_cast<const __gm__ T*>(bBase);
  auto* dst = reinterpret_cast<__gm__ T*>(output);
  const bool outer = p.mode == GroupedMM::GatherOuter || p.mode == GroupedMM::SegmentOuter;
  constexpr uint32_t tile = 64;
  const int64_t tiles = (p.n - 1) / tile + 1, outputRows = p.outputs / p.n;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * (5 * sizeof(float) + sizeof(T)));
  auto acc = buffer.Get<float>(), x = acc[tile], dot = acc[2 * tile];
  auto y = acc[3 * tile], reduce = acc[4 * tile];
  auto staging = acc[5 * tile].template ReinterpretCast<T>();
  for (int64_t task = GetBlockIdx(); task < outputRows * tiles; task += GetBlockNum()) {
    const int64_t outRow = task / tiles, col = task % tiles * tile;
    const int64_t group = outer ? outRow / p.k : outRow;
    const uint32_t n = p.n - col < tile ? p.n - col : tile;
    int64_t from = group, to = group + 1, segment = 0;
    if (p.mode == GroupedMM::SegmentOuter) {
      from = offsets[group];
      to = offsets[group + 1];
    } else if (sorted) {
      from = LowerBound(sorted, p.c_bits, p.rows, group);
      to = LowerBound(sorted, p.c_bits, p.rows, group + 1);
    } else if (offsets) {
      segment = LowerBound(reinterpret_cast<GM_ADDR>(const_cast<__gm__ int64_t*>(offsets)),
                           64, p.b_rows + 1, group + 1) - 1;
    }
    Duplicate(acc, 0.0f, n);
    for (int64_t pos = from; pos < to; ++pos) {
      const int64_t row = RowIndex(order, 64, pos);
      const int64_t left = RowIndex(ia, p.a_bits, row);
      const int64_t right = offsets && !outer ? segment : RowIndex(ib, p.b_bits, row);
      if (outer) {
        ft::Load(x, staging, b + right * p.n + col, n);
        Muls(x, x, ScalarFeature(a[left * p.k + outRow % p.k]), n);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, x, n);
      } else if (p.mode == GroupedMM::SegmentTranspose) {
        for (uint32_t lane = 0; lane < n; ++lane) {
          const float value = ft::Dot(a + left * p.k,
              b + (right * p.n + col + lane) * p.k, p.k, x, y, reduce, staging);
          dot.SetValue(lane, value);
        }
        ft::Fence<HardEvent::S_V>();
        Add(acc, acc, dot, n);
        ft::Fence<HardEvent::V_S>();
      } else {
        Duplicate(dot, 0.0f, n);
        for (int64_t j = 0; j < p.k; ++j) {
          ft::Load(x, staging, b + (right * p.k + j) * p.n + col, n);
          Muls(x, x, ScalarFeature(a[left * p.k + j]), n);
          PipeBarrier<PIPE_V>();
          Add(dot, dot, x, n);
        }
        PipeBarrier<PIPE_V>();
        Add(acc, acc, dot, n);
      }
      PipeBarrier<PIPE_V>();
    }
    ft::Store(dst + outRow * p.n + col, acc, staging, n);
  }
}

__aicore__ inline void ValidateMM(
    const __gm__ GroupedMMTiling& p, GM_ADDR ia, GM_ADDR ib, GM_ADDR ic,
    const __gm__ int64_t* offsets, GM_ADDR errors) {
  const auto block = GetBlockIdx();
  int64_t bad = 0;
  if (offsets) {
    const auto groups = p.mode == GroupedMM::SegmentOuter ? p.c_rows : p.b_rows;
    for (int64_t i = block; i < groups; i += GetBlockNum()) {
      bad |= offsets[i] < 0 || offsets[i] > offsets[i + 1] || offsets[i + 1] > p.a_rows;
    }
    bad |= offsets[groups] != p.a_rows;
  } else {
    for (int64_t i = block; i < p.rows; i += GetBlockNum()) {
      const auto a = RowIndex(ia, p.a_bits, i), b = RowIndex(ib, p.b_bits, i);
      const auto c = RowIndex(ic, p.c_bits, i);
      bad |= a < 0 || a >= p.a_rows || b < 0 || b >= p.b_rows || c < 0 || c >= p.c_rows;
    }
  }
  TPipe pipe;
  SparseOutputBuffer<int64_t> result;
  result.Init(&pipe, errors, block * 4);
  result.Append(bad);
  result.Flush();
}
}  // namespace

extern "C" __global__ __aicore__ void grouped_mm(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ia, GM_ADDR ib, GM_ADDR ic,
    GM_ADDR order, GM_ADDR limits, GM_ADDR config, GM_ADDR errors) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& p = *reinterpret_cast<const __gm__ GroupedMMTiling*>(config);
  auto offsets = reinterpret_cast<const __gm__ int64_t*>(limits);
  if (errors) ValidateMM(p, ia, ib, ic, offsets, errors);
  else if (p.feature == 16) MatmulTiles<half>(p, a, b, c, ia, ib, ic, order, offsets);
  else if (p.feature == 17) MatmulTiles<uint16_t>(p, a, b, c, ia, ib, ic, order, offsets);
  else if (p.feature == 32) MatmulTiles<float>(p, a, b, c, ia, ib, ic, order, offsets);
  else MatmulElements<uint64_t>(p, a, b, c, ia, ib, ic, order, offsets);
}

// The Cube kernels process one group at a time. Build its sorted range from
// the device permutation, including groups without any participating rows.
extern "C" __global__ __aicore__ void grouped_mm_groups(
    GM_ADDR keys, GM_ADDR starts, GM_ADDR lengths, int64_t rows, int64_t groups) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t chunk = (groups + GetBlockNum() - 1) / GetBlockNum();
  const int64_t first = GetBlockIdx() * chunk;
  const int64_t end = first + chunk < groups ? first + chunk : groups;
  TPipe pipe;
  SparseOutputBuffer<int32_t> offsets, counts;
  offsets.Init(&pipe, starts, first);
  counts.Init(&pipe, lengths, first);
  int64_t lo = LowerBound(keys, 32, rows, first);
  for (int64_t g = first; g < end; ++g) {
    const auto hi = LowerBound(keys, 32, rows, g + 1);
    offsets.Append(lo);
    counts.Append(hi - lo);
    lo = hi;
  }
  counts.Flush();
  offsets.Flush();
}
