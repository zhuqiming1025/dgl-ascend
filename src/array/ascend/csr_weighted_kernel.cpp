#include "fp64_arithmetic.h"
#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {
template <typename T>
__aicore__ inline T Add(T a, T b) {
  return a + b;
}
template <>
__aicore__ inline uint64_t Add(uint64_t a, uint64_t b) {
  return AddFp64Bits(a, b);
}
template <typename T>
__aicore__ inline T Mul(T a, T b) {
  return a * b;
}
template <>
__aicore__ inline uint64_t Mul(uint64_t a, uint64_t b) {
  return MulFp64Bits(a, b);
}

template <typename I, typename W>
struct Matrix {
  __gm__ I *ptr, *col, *eid;
  __gm__ W* weight;

  __aicore__ inline void Init(__gm__ uint64_t* table) {
    ptr = reinterpret_cast<__gm__ I*>(table[0]);
    col = reinterpret_cast<__gm__ I*>(table[1]);
    eid = reinterpret_cast<__gm__ I*>(table[2]);
    weight = reinterpret_cast<__gm__ W*>(table[3]);
  }
  __aicore__ inline W Weight(I edge) { return weight[eid ? eid[edge] : edge]; }
};

// One core owns a contiguous block of rows and a private sparse accumulator.
// The row stamp avoids clearing the marker table between rows.
template <typename I, typename W>
struct RowAccumulator {
  __gm__ int64_t* stamp;
  __gm__ I* touched;
  __gm__ W* sums;
  int64_t row, size;

  __aicore__ inline void Insert(I col, W value) {
    if (stamp[col] != row) {
      stamp[col] = row;
      if (touched) {
        touched[size] = col;
        sums[col] = Add(W{0}, value);
      }
      ++size;
    } else if (touched) {
      sums[col] = Add(sums[col], value);
    }
  }
};

template <typename I, typename W>
__aicore__ inline void Compute(
    GM_ADDR input, GM_ADDR scratch, GM_ADDR counts, GM_ADDR indptr, GM_ADDR col,
    GM_ADDR weight) {
  auto table = reinterpret_cast<__gm__ uint64_t*>(input);
  const int64_t rows = table[0], matrices = table[2];
  const bool product = table[3];
  const int64_t stride = table[4];
  const int64_t block = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t begin = rows * block / blocks,
                end = rows * (block + 1) / blocks;
  auto workspace = reinterpret_cast<__gm__ int64_t*>(scratch) +
                   block * stride;
  RowAccumulator<I, W> acc;
  acc.stamp = workspace;
  acc.touched = col ? reinterpret_cast<__gm__ I*>(workspace + blocks * stride) : nullptr;
  acc.sums =
      col ? reinterpret_cast<__gm__ W*>(workspace + 2 * blocks * stride) : nullptr;

  TPipe pipe;
  SparseOutputBuffer<int64_t> lengths;
  SparseOutputBuffer<I> indices;
  SparseOutputBuffer<W> values;
  if (col) {
    const auto offset = reinterpret_cast<__gm__ int64_t*>(indptr)[begin];
    indices.Init(&pipe, col, offset);
    values.Init(&pipe, weight, offset);
  } else {
    lengths.Init(&pipe, counts, begin);
  }

  constexpr uint32_t tile = 256;
  TBuf<TPosition::VECCALC> weight_buf;
  if constexpr (sizeof(W) == 4) {
    if (product && col) pipe.InitBuffer(weight_buf, tile * sizeof(float));
  }
  Matrix<I, W> a, b;
  a.Init(table + 5);
  if (product) b.Init(table + 9);
  for (int64_t r = begin; r < end; ++r) {
    acc.row = r;
    acc.size = 0;
    if (product) {
      for (I j = a.ptr[r]; j < a.ptr[r + 1]; ++j) {
        const I k = a.col[j];
        const W lhs = col ? a.Weight(j) : 0;
        const I lo = b.ptr[k], hi = b.ptr[k + 1];
        if constexpr (sizeof(W) == 4) {
          if (col && hi - lo >= 32) {
            // Preserve the per-column accumulation order, and batch the
            // independent products from this adjacency list on the vector pipe.
            auto weights = weight_buf.Get<float>();
            GlobalTensor<float> input;
            input.SetGlobalBuffer(b.weight);
            for (int64_t pos = lo; pos < hi; pos += tile) {
              const uint32_t n = hi - pos < tile ? hi - pos : tile;
              if (b.eid) {
                for (uint32_t i = 0; i < n; ++i) weights.SetValue(i, b.Weight(pos + i));
              } else {
                DataCopyPad(weights, input[pos],
                    DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
              }
              PipeBarrier<PIPE_ALL>();
              Muls(weights, weights, lhs, n);
              SetFlag<HardEvent::V_S>(0);
              WaitFlag<HardEvent::V_S>(0);
              for (uint32_t i = 0; i < n; ++i) acc.Insert(b.col[pos + i], weights.GetValue(i));
            }
            continue;
          }
        }
        for (I t = lo; t < hi; ++t)
          acc.Insert(b.col[t], col ? Mul(lhs, b.Weight(t)) : 0);
      }
    } else {
      for (int64_t m = 0; m < matrices; ++m) {
        a.Init(table + 5 + m * 4);
        for (I j = a.ptr[r]; j < a.ptr[r + 1]; ++j)
          acc.Insert(a.col[j], col ? a.Weight(j) : 0);
      }
    }
    if (col) {
      for (int64_t i = 0; i < acc.size; ++i) {
        const I target = acc.touched[i];
        indices.Append(target);
        values.Append(acc.sums[target]);
      }
    } else {
      lengths.Append(acc.size);
    }
  }
  if (col) {
    indices.Flush();
    values.Flush();
  } else {
    lengths.Flush();
  }
}
}  // namespace

extern "C" __global__ __aicore__ void csr_weighted(
    GM_ADDR table, GM_ADDR scratch, GM_ADDR counts, GM_ADDR indptr, GM_ADDR col,
    GM_ADDR weight, uint32_t id_bits, uint32_t weight_bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (id_bits == 32) {
    if (weight_bits == 32)
      Compute<int32_t, float>(table, scratch, counts, indptr, col, weight);
    else
      Compute<int32_t, uint64_t>(table, scratch, counts, indptr, col, weight);
  } else {
    if (weight_bits == 32)
      Compute<int64_t, float>(table, scratch, counts, indptr, col, weight);
    else
      Compute<int64_t, uint64_t>(table, scratch, counts, indptr, col, weight);
  }
}
