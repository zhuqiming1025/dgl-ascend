/**
 * Copyright (c) 2024 by Contributors
 * @file csr_row_wise_sampling_uniform_fused_prep_kernel.cpp
 * @brief Single-core preparation kernel for uniform CSR fused sampling.
 *
 * Replaces the host-side pick/partition chain (degree D2H → CPU pick
 * computation → balanced partition → block-offset prefix sums → packed
 * table upload) with one device pass over the degree array that
 * CSRGetRowNNZ already produced. Single core on purpose: the workload is
 * a linear 100k-element scan (~1ms), far below the multi-block
 * coordination cost, and a single writer keeps row_split/out_starts
 * trivially consistent.
 *
 * Outputs (all device-resident, consumed directly by the sampling
 * kernel through typed __gm__ pointers):
 *   picks[num_rows]      per-row pick counts (uint32)
 *   row_split[block_dim + 1]  nnz-balanced row-range boundaries
 *   out_starts[block_dim + 1] per-block output offsets; the final entry
 *                             doubles as max_output for the host's
 *                             output allocation (one scalar D2H)
 *
 * The balancing mirrors BuildBalancedPartitionsFused exactly: prefix
 * targets at total*part/block_dim, first index whose prefix >= target,
 * ties resolved to the same boundary (lower_bound semantics).
 */

#include "csr_row_wise_sampling_uniform_fused_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Degrees and the 16-bit reduction limbs fit in a single AIV UB.
constexpr uint32_t kPrepWindow = 4096;

}  // namespace

template <typename DegT>
class KernelFusedPrep {
 public:
  __aicore__ inline KernelFusedPrep() {}

  __aicore__ inline void Init(
      GM_ADDR deg, GM_ADDR picks, GM_ADDR row_split, GM_ADDR out_starts,
      GM_ADDR tiling_ptr, TPipe* pipe) {
    const __gm__ uint32_t* tiling = (const __gm__ uint32_t*)tiling_ptr;
    num_rows_ = tiling[0];
    fanout_ = tiling[1];
    replace_ = tiling[2];
    select_all_ = tiling[3];
    block_dim_ = tiling[4] <= kMaxBlocks ? tiling[4] : kMaxBlocks;

    // Degrees arrive with the graph's idtype (int32/int64) — read them
    // through the matching type or every other word is garbage.
    deg_gm_.SetGlobalBuffer((__gm__ DegT*)deg, num_rows_);
    picks_gm_.SetGlobalBuffer((__gm__ uint32_t*)picks, num_rows_);
    row_split_gm_.SetGlobalBuffer((__gm__ uint32_t*)row_split, block_dim_ + 1);
    out_starts_gm_.SetGlobalBuffer(
        (__gm__ uint32_t*)out_starts, block_dim_ + 2);

    pipe->InitBuffer(degreeBuf_, kPrepWindow * sizeof(DegT));
    pipe->InitBuffer(pickBuf_, kPrepWindow * sizeof(uint32_t));
    pipe->InitBuffer(sumBuf_, 2 * kPrepWindow * sizeof(uint32_t));
    pipe->InitBuffer(split_buf_, (kMaxBlocks + 1) * sizeof(uint32_t));
    pipe->InitBuffer(starts_buf_, (kMaxBlocks + 2) * sizeof(uint32_t));
  }

  __aicore__ inline void Process() {
    auto picks = pickBuf_.Get<uint32_t>();
    auto split = split_buf_.Get<uint32_t>();
    auto starts = starts_buf_.Get<uint32_t>();
    uint64_t total = 0;
    for (uint64_t row = 0; row < num_rows_; row += kPrepWindow) {
      const uint32_t n = TileCount(row);
      LoadPicks(row, n);
      total += TileSum(n);
      DataCopyPad(picks_gm_[row], picks, DataCopyExtParams{
          1, static_cast<uint32_t>(n * sizeof(uint32_t)), 0, 0, 0});
      PipeBarrier<PIPE_ALL>();
    }

    split.SetValue(0, 0);
    starts.SetValue(0, 0);
    if (total == 0 || total > UINT32_MAX) {
      // A zero total partitions evenly by rows. The host rejects overflow
      // from the high word below before it consumes either table.
      for (uint32_t b = 1; b < block_dim_; ++b) {
        split.SetValue(b, static_cast<uint64_t>(num_rows_) * b / block_dim_);
        starts.SetValue(b, 0);
      }
    } else {
      uint64_t prefix = 0;
      uint32_t b = 1;
      for (uint64_t row = 0; row < num_rows_ && b < block_dim_; row += kPrepWindow) {
        const uint32_t n = TileCount(row);
        LoadPicks(row, n);
        const uint64_t end = prefix + TileSum(n);
        uint32_t consumed = 0;
        // Inspect individual counts only in tiles containing a split. Equal
        // thresholds can produce several empty rank-local row intervals.
        while (b < block_dim_) {
          const uint64_t target = total * b / block_dim_;
          if (target > end) break;
          while (prefix < target) prefix += picks.GetValue(consumed++);
          split.SetValue(b, row + consumed);
          starts.SetValue(b++, prefix);
        }
        prefix = end;
      }
    }
    split.SetValue(block_dim_, num_rows_);
    starts.SetValue(block_dim_, static_cast<uint32_t>(total));
    starts.SetValue(block_dim_ + 1, static_cast<uint32_t>(total >> 32));
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(row_split_gm_, split, DataCopyExtParams{
        1, static_cast<uint32_t>((block_dim_ + 1) * sizeof(uint32_t)), 0, 0, 0});
    DataCopyPad(out_starts_gm_, starts, DataCopyExtParams{
        1, static_cast<uint32_t>((block_dim_ + 2) * sizeof(uint32_t)), 0, 0, 0});
  }

 private:
  __aicore__ inline uint32_t TileCount(uint64_t row) {
    return num_rows_ - row < kPrepWindow ? static_cast<uint32_t>(num_rows_ - row) : kPrepWindow;
  }

  __aicore__ inline void LoadPicks(uint64_t row, uint32_t n) {
    auto deg = degreeBuf_.Get<DegT>();
    auto picks = pickBuf_.Get<int32_t>();
    DataCopyPad(deg, deg_gm_[row], DataCopyExtParams{
        1, static_cast<uint32_t>(n * sizeof(DegT)), 0, 0, 0},
        DataCopyPadExtParams<DegT>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (sizeof(DegT) == 4) {
      Adds(picks, deg.template ReinterpretCast<int32_t>(), int32_t{0}, n);
    } else {
      uint64_t actual = 0;
      GatherMask(picks, deg.template ReinterpretCast<int32_t>(), uint8_t{1}, false, 0,
                 GatherMaskParams{1, static_cast<uint16_t>((n + 31) / 32), 8, 0}, actual);
    }
    PipeBarrier<PIPE_V>();
    if (!select_all_) {
      // Bias unsigned degree/fanout comparisons into signed int32 order.
      const uint32_t limit = replace_ ? 1 : fanout_;
      Adds(picks, picks, int32_t{INT32_MIN}, n);
      PipeBarrier<PIPE_V>();
      Mins(picks, picks, static_cast<int32_t>(limit ^ 0x80000000u), n);
      PipeBarrier<PIPE_V>();
      Adds(picks, picks, int32_t{INT32_MIN}, n);
      PipeBarrier<PIPE_V>();
      if (replace_) Muls(picks, picks, static_cast<int32_t>(fanout_), n);
      PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline uint64_t TileSum(uint32_t n) {
    // Sum the low/high 16-bit limbs independently: 4096 * 65535 fits in
    // int32, including when the true output size needs the overflow word.
    auto picks = pickBuf_.Get<uint32_t>();
    auto lo = sumBuf_.Get<uint32_t>(), hi = lo[kPrepWindow];
    uint32_t width = 8;
    while (width < n) width *= 2;
    Duplicate(lo, uint32_t{0}, width);
    Duplicate(hi, uint32_t{0}, width);
    PipeBarrier<PIPE_V>();
    ShiftLeft(lo, picks, uint32_t{16}, n);
    ShiftRight(hi, picks, uint32_t{16}, n);
    PipeBarrier<PIPE_V>();
    ShiftRight(lo, lo, uint32_t{16}, n);
    auto l = lo.template ReinterpretCast<int32_t>(), h = hi.template ReinterpretCast<int32_t>();
    for (uint32_t half = width / 2; half >= 8; half /= 2) {
      PipeBarrier<PIPE_V>();
      Add(l, l, l[half], half);
      Add(h, h, h[half], half);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    uint64_t sum = 0;
    for (uint32_t i = 0; i < 8; ++i) sum += lo.GetValue(i) + (uint64_t{hi.GetValue(i)} << 16);
    return sum;
  }

  // row_split capacity guard, shared with the host launcher (which
  // clamps the launched block count to it). The kernel-side clamp below
  // is belt-and-braces: the UB tables hold kMaxSamplingBlocksFused + 1
  // entries, so a hostile tiling could otherwise overflow them silently.
  static constexpr uint32_t kMaxBlocks = kMaxSamplingBlocksFused;

  GlobalTensor<DegT> deg_gm_;
  GlobalTensor<uint32_t> picks_gm_, row_split_gm_, out_starts_gm_;
  uint32_t num_rows_ = 0, fanout_ = 0, replace_ = 0, select_all_ = 0,
           block_dim_ = 0;
  TBuf<TPosition::VECCALC> degreeBuf_, pickBuf_, sumBuf_;
  TBuf<TPosition::VECCALC> split_buf_, starts_buf_;
};

extern "C" __global__ __aicore__ void
csr_row_wise_sampling_uniform_fused_prep_int32(
    GM_ADDR deg, GM_ADDR picks, GM_ADDR row_split, GM_ADDR out_starts,
    GM_ADDR tiling_ptr) {
  KernelFusedPrep<int32_t> op;
  TPipe pipe;
  op.Init(deg, picks, row_split, out_starts, tiling_ptr, &pipe);
  op.Process();
}

extern "C" __global__ __aicore__ void
csr_row_wise_sampling_uniform_fused_prep_int64(
    GM_ADDR deg, GM_ADDR picks, GM_ADDR row_split, GM_ADDR out_starts,
    GM_ADDR tiling_ptr) {
  KernelFusedPrep<int64_t> op;
  TPipe pipe;
  op.Init(deg, picks, row_split, out_starts, tiling_ptr, &pipe);
  op.Process();
}
