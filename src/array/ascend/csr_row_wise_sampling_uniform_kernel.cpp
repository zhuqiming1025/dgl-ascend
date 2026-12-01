/**
 * Copyright (c) 2024 by Contributors
 * @file csr_row_wise_sampling_uniform_kernel.cpp
 * @brief Multi-core AIV kernel for uniform CSR row-wise sampling on Ascend NPU.
 *
 * The host partitions rows across AIV cores. A resident adjacency window
 * supplies both output gathers. Oversized rows stream continuous ranges
 * and preserve the per-row random state for sampled edges.
 */

#include "sampling_window.h"
#include "csr_row_wise_sampling_uniform_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

template <typename IdT>
class KernelCsrRowWiseSamplingUniform {
 public:
  __aicore__ inline KernelCsrRowWiseSamplingUniform() {}

  __aicore__ inline void Init(
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows,
      GM_ADDR out_ptr, GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_idxs,
      GM_ADDR row_split, GM_ADDR out_starts, GM_ADDR tiling_ptr, TPipe* pipe) {

    // Struct-pointer tiling access (spmm pattern): field loads through a
    // typed __gm__ pointer are consistently visible across blocks, unlike
    // per-word GetValue on a shared GlobalTensor.
    const __gm__ CsrRowWiseSamplingUniformTiling* tiling =
        (const __gm__ CsrRowWiseSamplingUniformTiling*)tiling_ptr;
    num_rows_ = tiling->num_rows;
    num_samples_ = tiling->num_samples;
    replace_ = tiling->replace;
    has_data_ = tiling->has_data;
    seed_ = tiling->seed;
    select_all_ = tiling->select_all;
    num_total_rows_ = tiling->num_total_rows;
    const uint32_t ub_available = tiling->ub_available;  // runtime-queried

    indptr_gm_.SetGlobalBuffer((__gm__ IdT*)indptr, num_total_rows_ + 1);
    indices_gm_.SetGlobalBuffer((__gm__ IdT*)indices);
    if (has_data_) data_gm_.SetGlobalBuffer((__gm__ IdT*)data);
    rows_gm_.SetGlobalBuffer((__gm__ IdT*)rows, num_rows_);
    out_ptr_gm_.SetGlobalBuffer((__gm__ IdT*)out_ptr, num_rows_ + 1);
    out_rows_gm_.SetGlobalBuffer((__gm__ IdT*)out_rows);
    out_cols_gm_.SetGlobalBuffer((__gm__ IdT*)out_cols);
    out_idxs_gm_.SetGlobalBuffer((__gm__ IdT*)out_idxs);

    const uint32_t block_idx = AscendC::GetBlockIdx();
    const uint32_t block_num = AscendC::GetBlockNum();
    block_idx_ = block_idx;
    (void)block_num;  // tables are sized by the same value on the host

    // Row-range and output-slot tables are separate GM parameters, read
    // through typed __gm__ pointers (spmm rowSplit pattern).
    const __gm__ uint32_t* row_split_p = (const __gm__ uint32_t*)row_split;
    const __gm__ uint32_t* out_starts_p = (const __gm__ uint32_t*)out_starts;
    row_begin_ = row_split_p[block_idx];
    row_end_ = row_split_p[block_idx + 1];
    out_start_ = out_starts_p[block_idx];

    // Two double-buffered inputs, a reservoir and three output tiles.
    constexpr uint32_t kUbInstances = 2 * kQueueDepth + 4;
    window_elems_ = ub_available / kUbInstances / sizeof(IdT);
    if (window_elems_ > 4096) window_elems_ = 4096;
    pipe->InitBuffer(win_idx_q_, kQueueDepth, window_elems_ * sizeof(IdT));
    pipe->InitBuffer(win_data_q_, kQueueDepth, window_elems_ * sizeof(IdT));
    pipe->InitBuffer(pick_buf_, window_elems_ * sizeof(uint32_t));
    pipe->InitBuffer(out_r_buf_, window_elems_ * sizeof(IdT));
    pipe->InitBuffer(out_c_buf_, window_elems_ * sizeof(IdT));
    pipe->InitBuffer(out_e_buf_, window_elems_ * sizeof(IdT));
  }

  __aicore__ inline void Process() {
    // Idle blocks (when num_rows_ < block_num) exit immediately.
    if (row_begin_ >= row_end_) return;

    uint32_t offset = 0;
    for (uint32_t i = row_begin_; i < row_end_; ++i) {
      out_ptr_gm_.SetValue(i, static_cast<IdT>(out_start_ + offset));
      IdT rid = rows_gm_.GetValue(i);
      if (rid < 0 || rid >= static_cast<IdT>(num_total_rows_)) {
        continue;  // defense in depth: drop invalid seed rows
      }
      IdT off = indptr_gm_.GetValue(static_cast<uint32_t>(rid));
      IdT end = indptr_gm_.GetValue(static_cast<uint32_t>(rid) + 1);
      uint32_t deg = static_cast<uint32_t>(end - off);
      uint32_t num_picks =
          select_all_ ? deg
                      : (replace_ ? (deg == 0 ? 0 : num_samples_)
                                  : (deg < num_samples_ ? deg : num_samples_));

      if (num_picks > 0) {
        uint32_t state = seed_ ^ (i * kGoldenRatioHash + kGoldenRatioOffset);
        if (state == 0) state = kRngFallbackSeed;
        offset +=
            SampleRow(out_start_ + offset, rid, off, deg, num_picks, state);
      }
    }
    if (row_end_ == num_rows_) {
      out_ptr_gm_.SetValue(num_rows_, static_cast<IdT>(out_start_ + offset));
    }
  }

 private:
  // Samples one row. Small-degree rows go through UB (bulk copy in,
  // scalar sampling, bulk copy out); huge-degree rows read GM directly.
  __aicore__ inline uint32_t SampleRow(
      uint32_t out_pos, IdT rid, IdT off, uint32_t deg, uint32_t num_picks,
      uint32_t& state) {
    if (deg <= window_elems_) {
      return SampleRowThroughUb(out_pos, rid, off, deg, num_picks, state);
    }
    return SampleRowDirectGm(out_pos, rid, off, deg, num_picks, state);
  }

  __aicore__ inline uint32_t SampleRowThroughUb(
      uint32_t out_pos, IdT rid, IdT off, uint32_t deg, uint32_t num_picks,
      uint32_t& state) {
    const uint32_t copy_bytes = deg * sizeof(IdT);
    DataCopyExtParams cp{1, copy_bytes, 0, 0, 0};
    DataCopyPadExtParams<IdT> pad{false, 0, 0, 0};

    // Load the indices window (and data window if present).
    LocalTensor<IdT> win_idx = win_idx_q_.AllocTensor<IdT>();
    DataCopyPad(win_idx, indices_gm_[off], cp, pad);
    win_idx_q_.EnQue(win_idx);
    win_idx = win_idx_q_.DeQue<IdT>();

    auto win_data = win_data_q_.AllocTensor<IdT>();
    if (has_data_) {
      DataCopyPad(win_data, data_gm_[off], cp, pad);
    } else {
      dgl_ascend::Range(win_data, off, deg);
      PipeBarrier<PIPE_ALL>();
    }
    win_data_q_.EnQue(win_data);
    win_data = win_data_q_.DeQue<IdT>();

    dgl_ascend::SampleRowWindow<IdT> window{
        win_idx, win_data, out_r_buf_.Get<IdT>(), out_c_buf_.Get<IdT>(), out_e_buf_.Get<IdT>(),
        pick_buf_.Get<uint32_t>(), out_rows_gm_, out_cols_gm_, out_idxs_gm_};
    window.Write(out_pos, rid, deg, num_picks, select_all_ || (!replace_ && num_picks == deg),
                 replace_, window_elems_, state);
    win_idx_q_.FreeTensor(win_idx);
    win_data_q_.FreeTensor(win_data);
    return num_picks;
  }

  // Oversized rows use bounded output tiles; an oversized reservoir lives in GM.
  __aicore__ inline uint32_t SampleRowDirectGm(
      uint32_t out_pos, IdT rid, IdT off, uint32_t deg, uint32_t num_picks,
      uint32_t& state) {
    if (select_all_ || (!replace_ && num_picks == deg)) {
      for (uint32_t at = 0; at < deg;) {
        const uint32_t n = deg - at < window_elems_ ? deg - at : window_elems_;
        SampleRowThroughUb(out_pos + at, rid, off + at, n, n, state);
        at += n;
      }
      return num_picks;
    }
    auto reservoir = pick_buf_.Get<uint32_t>();
    const bool inUb = num_picks <= window_elems_;
    if (!replace_) {
      if (inUb) {
        dgl_ascend::Range(reservoir, uint32_t{0}, num_picks);
        PipeBarrier<PIPE_ALL>();
      } else {
        // Random replacements need the entire reservoir. Keep state in
        // the caller's output slots for this row until all draws finish.
        for (uint32_t j = 0; j < num_picks; ++j)
          out_idxs_gm_.SetValue(out_pos + j, static_cast<IdT>(j));
      }
      for (uint32_t i = num_picks; i < deg; ++i) {
        const uint32_t slot = dgl_ascend::SampleBelow(state, i + 1);
        if (slot < num_picks) {
          if (inUb) reservoir.SetValue(slot, i);
          else out_idxs_gm_.SetValue(out_pos + slot, static_cast<IdT>(i));
        }
      }
    }
    auto rows = out_r_buf_.Get<IdT>(), cols = out_c_buf_.Get<IdT>(), eids = out_e_buf_.Get<IdT>();
    for (uint32_t at = 0; at < num_picks;) {
      const uint32_t n = num_picks - at < window_elems_ ? num_picks - at : window_elems_;
      dgl_ascend::Fill(rows, rid, n);
      for (uint32_t j = 0; j < n; ++j) {
        const IdT local = replace_ ? dgl_ascend::SampleBelow(state, deg) :
            (inUb ? static_cast<IdT>(reservoir.GetValue(j)) : out_idxs_gm_.GetValue(out_pos + at + j));
        const IdT picked = off + local;
        cols.SetValue(j, indices_gm_.GetValue(picked));
        if (!replace_ && !inUb) {
          // Preserve the scalar cache holding adjacent reservoir entries.
          out_idxs_gm_.SetValue(out_pos + at + j, has_data_ ? data_gm_.GetValue(picked) : picked);
        } else {
          eids.SetValue(j, has_data_ ? data_gm_.GetValue(picked) : picked);
        }
      }
      dgl_ascend::StoreWindow(out_rows_gm_[out_pos + at], rows, n);
      dgl_ascend::StoreWindow(out_cols_gm_[out_pos + at], cols, n);
      if (replace_ || inUb) dgl_ascend::StoreWindow(out_idxs_gm_[out_pos + at], eids, n);
      at += n;
    }
    return num_picks;
  }

  static constexpr uint32_t kQueueDepth = 2;
  GlobalTensor<IdT> indptr_gm_, indices_gm_, data_gm_, rows_gm_;
  GlobalTensor<IdT> out_ptr_gm_, out_rows_gm_, out_cols_gm_, out_idxs_gm_;
  TQue<TPosition::VECIN, kQueueDepth> win_idx_q_, win_data_q_;
  TBuf<TPosition::VECCALC> pick_buf_;
  TBuf<TPosition::VECCALC> out_r_buf_, out_c_buf_, out_e_buf_;
  uint32_t num_rows_ = 0, num_samples_ = 0, replace_ = 0, has_data_ = 0;
  uint32_t seed_ = 0, select_all_ = 0, num_total_rows_ = 0, out_start_ = 0;
  uint32_t row_begin_ = 0, row_end_ = 0, window_elems_ = 0;
  uint32_t block_idx_ = 0;
};

extern "C" __global__ __aicore__ void csr_row_wise_sampling_uniform(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows,
    GM_ADDR out_ptr, GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_idxs,
    GM_ADDR row_split, GM_ADDR out_starts, GM_ADDR tiling_ptr) {
  const __gm__ CsrRowWiseSamplingUniformTiling* tiling =
      (const __gm__ CsrRowWiseSamplingUniformTiling*)tiling_ptr;
  if (tiling->dtype_bytes == 4) {
    KernelCsrRowWiseSamplingUniform<int32_t> op;
    TPipe pipe;
    op.Init(indptr, indices, data, rows, out_ptr, out_rows, out_cols, out_idxs,
            row_split, out_starts, tiling_ptr, &pipe);
    op.Process();
  } else {
    KernelCsrRowWiseSamplingUniform<int64_t> op;
    TPipe pipe;
    op.Init(indptr, indices, data, rows, out_ptr, out_rows, out_cols, out_idxs,
            row_split, out_starts, tiling_ptr, &pipe);
    op.Process();
  }
}
