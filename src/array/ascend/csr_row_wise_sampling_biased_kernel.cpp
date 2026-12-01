/**
 * Copyright (c) 2024 by Contributors
 * @file csr_row_wise_sampling_biased_kernel.cpp
 * @brief Multi-core AIV kernels for tag-bucketed biased CSR row-wise
 *        sampling on Ascend NPU.
 *
 * With replacement, one row-local CDF over occupied tags costs O(tags)
 * to build. Select each tag by binary search and draw an edge within it.
 */

#include "csr_row_wise_sampling_biased_tiling.h"
#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {

__aicore__ inline uint32_t Xorshift32(uint32_t& x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

__aicore__ inline uint32_t RandBelow(uint32_t& state, uint32_t n) {
  if (n == 0) return 0;
  uint32_t r = Xorshift32(state);
  return static_cast<uint32_t>((static_cast<uint64_t>(r) * n) >> 32);
}

// Scale all positive weights by a common row exponent before multiplying
// by bucket populations. Bit decoding also handles subnormal FP32 inputs.
__aicore__ inline int32_t Exponent(uint32_t value) {
  if (value >> 23) return value >> 23;
  return 41 -
         static_cast<int32_t>(CountLeadingZero(static_cast<uint64_t>(value)));
}
__aicore__ inline float RelativeWeight(uint32_t value, int32_t maximum) {
  if (!value || value >= 0x7f800000U) return 0;
  const int32_t exponent = Exponent(value);
  const int32_t shift = exponent - maximum + 127;
  if (shift <= 0) return 0;
  uint32_t sig = value & 0x7fffffU;
  if (!(value >> 23)) sig <<= 1 - exponent;
  union {
    uint32_t u;
    float f;
  } bits;
  bits.u = (static_cast<uint32_t>(shift) << 23) | (sig & 0x7fffffU);
  return bits.f;
}

}  // namespace

namespace {
template <typename I>
__aicore__ inline void Count(
    __gm__ I* ptr, __gm__ I* rows, __gm__ I* tags, __gm__ uint32_t* bias,
    GM_ADDR count, const __gm__ CsrRowWiseSamplingBiasedTiling& t,
    TPipe* pipe) {
  const int64_t begin = t.rows * GetBlockIdx() / GetBlockNum();
  const int64_t end = t.rows * (GetBlockIdx() + 1) / GetBlockNum();
  SparseOutputBuffer<int32_t> result;
  result.Init(pipe, count, begin);
  for (int64_t i = begin; i < end; ++i) {
    I row = rows[i];
    bool active = false;
    if (row >= 0 && row < t.graphRows) {
      auto* bounds = tags + static_cast<int64_t>(row) * (t.tags + 1);
      I degree = ptr[row + 1] - ptr[row];
      for (uint32_t j = 0; j < t.tags && !active; ++j) {
        auto w = bias[j];
        active = w && w < 0x7f800000U && bounds[j + 1] > bounds[j] &&
                 bounds[j + 1] > 0 && bounds[j] < degree;
      }
    }
    result.Append(active ? t.fanout : 0);
  }
  result.Flush();
}

__aicore__ inline int64_t Partition(
    __gm__ int32_t* offsets, int64_t rows, uint32_t block, uint32_t blocks) {
  if (!block) return 0;
  if (block == blocks) return rows;
  int64_t target = (int64_t(offsets[rows]) * block + blocks - 1) / blocks;
  int64_t lo = 0, hi = rows;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (offsets[mid] < target)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
template <typename IdT>
class KernelCsrRowWiseSamplingBiased {
 public:
  __aicore__ inline void Init(
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows,
      GM_ADDR tag_offset, GM_ADDR bias, GM_ADDR out_rows, GM_ADDR out_cols,
      GM_ADDR out_idxs, GM_ADDR out_starts, GM_ADDR tiling, TPipe* pipe) {
    const auto* config =
        reinterpret_cast<__gm__ CsrRowWiseSamplingBiasedTiling*>(tiling);
    tags_ = config->tags;
    seed_ = config->seed;
    ptr_ = reinterpret_cast<__gm__ IdT*>(indptr);
    col_ = reinterpret_cast<__gm__ IdT*>(indices);
    eid_ = reinterpret_cast<__gm__ IdT*>(data);
    rows_ = reinterpret_cast<__gm__ IdT*>(rows);
    offsets_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(tag_offset));
    bias_ = reinterpret_cast<__gm__ uint32_t*>(bias);
    outStarts_ = reinterpret_cast<__gm__ int32_t*>(out_starts);
    begin_ = Partition(outStarts_, config->rows, GetBlockIdx(), GetBlockNum());
    end_ =
        Partition(outStarts_, config->rows, GetBlockIdx() + 1, GetBlockNum());
    pipe->InitBuffer(tagQueue_, 1, ((tags_ + 1) * sizeof(IdT) + 31) / 32 * 32);
    pipe->InitBuffer(cdfBuffer_, (tags_ * sizeof(float) + 31) / 32 * 32);
    cdf_ = cdfBuffer_.Get<float>();
    rowOut_.Init(pipe, out_rows, outStarts_[begin_]);
    colOut_.Init(pipe, out_cols, outStarts_[begin_]);
    idOut_.Init(pipe, out_idxs, outStarts_[begin_]);
  }

  __aicore__ inline void Process() {
    for (int64_t i = begin_; i < end_; ++i) {
      uint32_t draws = outStarts_[i + 1] - outStarts_[i];
      if (!draws) continue;
      IdT row = rows_[i], start = ptr_[row];
      LocalTensor<IdT> buf = tagQueue_.AllocTensor<IdT>();
      DataCopyExtParams copy{
          1, static_cast<uint32_t>((tags_ + 1) * sizeof(IdT)), 0, 0, 0};
      DataCopyPadExtParams<IdT> pad{false, 0, 0, 0};
      DataCopyPad(
          buf, offsets_[static_cast<int64_t>(row) * (tags_ + 1)], copy, pad);
      tagQueue_.EnQue(buf);
      auto bounds = tagQueue_.DeQue<IdT>();

      IdT degree = ptr_[row + 1] - start;
      if constexpr (sizeof(IdT) == 4) {
        Maxs(bounds, bounds, IdT{0}, tags_ + 1);
        PipeBarrier<PIPE_V>();
        Mins(bounds, bounds, degree, tags_ + 1);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
      } else {
        for (uint32_t j = 0; j <= tags_; ++j) {
          const IdT v = bounds.GetValue(j);
          bounds.SetValue(j, v < 0 ? 0 : (v > degree ? degree : v));
        }
      }
      uint32_t maximum = 0;
      for (uint32_t t = 0; t < tags_; ++t) {
        auto w = bias_[t];
        if (bounds.GetValue(t + 1) > bounds.GetValue(t) && w < 0x7f800000U &&
            w > maximum)
          maximum = w;
      }
      const int exponent = Exponent(maximum);
      float total = 0;
      for (uint32_t t = 0; t < tags_; ++t) {
        const auto size = bounds.GetValue(t + 1) - bounds.GetValue(t);
        if (size > 0)
          total += static_cast<float>(static_cast<int32_t>(size)) *
                   RelativeWeight(bias_[t], exponent);
        cdf_.SetValue(t, total);
      }
      uint32_t state = seed_ ^ (i * 2654435761u + 0x9e3779b9u);
      if (!state) state = 0x12345678u;
      rowOut_.AppendRepeated(row, draws);
      for (uint32_t j = 0; j < draws; ++j) {
        const float u =
            static_cast<float>(static_cast<int32_t>(Xorshift32(state) >> 8)) *
            (1.0f / 16777216.0f);
        float target = u * total;
        uint32_t lo = 0, hi = tags_ - 1;
        while (lo < hi) {
          uint32_t mid = lo + (hi - lo) / 2;
          if (cdf_.GetValue(mid) <= target)
            lo = mid + 1;
          else
            hi = mid;
        }
        IdT head = bounds.GetValue(lo);
        IdT edge =
            start + head + RandBelow(state, bounds.GetValue(lo + 1) - head);
        colOut_.Append(col_[edge]);
        idOut_.Append(eid_ ? eid_[edge] : edge);
      }
      tagQueue_.FreeTensor(bounds);
    }
    rowOut_.Flush();
    colOut_.Flush();
    idOut_.Flush();
  }

 private:
  uint32_t tags_, seed_;
  int64_t begin_, end_;
  __gm__ IdT *ptr_, *col_, *eid_, *rows_;
  __gm__ uint32_t* bias_;
  __gm__ int32_t* outStarts_;
  GlobalTensor<IdT> offsets_;
  TQue<TPosition::VECIN, 1> tagQueue_;
  TBuf<TPosition::VECCALC> cdfBuffer_;
  LocalTensor<float> cdf_;
  SparseOutputBuffer<IdT> rowOut_, colOut_, idOut_;
};

}  // namespace

extern "C" __global__ __aicore__ void csr_sample_biased(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR data, GM_ADDR rows, GM_ADDR tags,
    GM_ADDR weights, GM_ADDR offsets, GM_ADDR outRow, GM_ADDR outCol,
    GM_ADDR outEid, GM_ADDR tiling, uint32_t bits, uint32_t prepare) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  const auto& t =
      *reinterpret_cast<__gm__ CsrRowWiseSamplingBiasedTiling*>(tiling);
#define RUN(I)                                                                \
  if (prepare) {                                                              \
    Count(                                                                    \
        reinterpret_cast<__gm__ I*>(ptr), reinterpret_cast<__gm__ I*>(rows),  \
        reinterpret_cast<__gm__ I*>(tags),                                    \
        reinterpret_cast<__gm__ uint32_t*>(weights), offsets, t, &pipe);      \
  } else {                                                                    \
    KernelCsrRowWiseSamplingBiased<I> op;                                     \
    op.Init(                                                                  \
        ptr, col, data, rows, tags, weights, outRow, outCol, outEid, offsets, \
        tiling, &pipe);                                                       \
    op.Process();                                                             \
  }
  if (bits == 32) {
    RUN(int32_t)
  } else {
    RUN(int64_t)
  }
#undef RUN
}
