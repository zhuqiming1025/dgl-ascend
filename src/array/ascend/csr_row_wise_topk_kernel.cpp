/**
 * Copyright (c) 2024 by Contributors
 * @file csr_row_wise_topk_kernel.cpp
 * @brief Streaming exact top-k over CSR rows with per-core heaps.
 */
#include "csr_row_wise_topk_tiling.h"
#include "sparse_output_buffer.h"
#include "kernel_operator_cache_intf.h"

using namespace AscendC;
using namespace dgl::aten::ascend;

namespace {

// Convert the original bit pattern to an unsigned key, without FP arithmetic.
// Signed zeros compare equal. NaNs sort after numeric weights in either direction.
__aicore__ inline uint64_t WeightKey(
    GM_ADDR weights, int64_t i, TopkWeight kind, bool ascending) {
  uint64_t key;
  if (kind == TopkWeight::Int32 || kind == TopkWeight::Float32) {
    uint32_t bits = reinterpret_cast<const __gm__ uint32_t*>(weights)[i];
    constexpr uint32_t sign = 0x80000000U;
    if (kind == TopkWeight::Float32) {
      if ((bits & ~sign) > 0x7f800000U) return UINT64_MAX;
      if ((bits & ~sign) == 0) bits = 0;
      key = bits & sign ? ~bits : bits ^ sign;
    } else {
      key = bits ^ sign;
    }
  } else {
    uint64_t bits = reinterpret_cast<const __gm__ uint64_t*>(weights)[i];
    constexpr uint64_t sign = uint64_t{1} << 63;
    if (kind == TopkWeight::Float64) {
      if ((bits & ~sign) > 0x7ff0000000000000ULL) return UINT64_MAX;
      if ((bits & ~sign) == 0) bits = 0;
      key = bits & sign ? ~bits : bits ^ sign;
    } else {
      key = bits ^ sign;
    }
  }
  return ascending ? key : ~key;
}

struct Entry {
  uint64_t key;
  int64_t position;  // CSR position also breaks ties deterministically.
};

__aicore__ inline bool Better(Entry a, Entry b) {
  return a.key < b.key || (a.key == b.key && a.position < b.position);
}

// Small selections stay in UB. Each core reuses one private, cache-line-aligned
// GM region when k exceeds UB; the number of neighbors is unrestricted.
template <bool Local>
struct Heap {
  LocalTensor<uint64_t> local;
  __gm__ uint64_t* global;

  __aicore__ inline Entry Read(int64_t i) {
    if constexpr (Local)
      return {local.GetValue(2 * i), static_cast<int64_t>(local.GetValue(2 * i + 1))};
    else
      return {global[2 * i], static_cast<int64_t>(global[2 * i + 1])};
  }
  __aicore__ inline void Write(int64_t i, Entry entry) {
    if constexpr (Local) {
      local.SetValue(2 * i, entry.key);
      local.SetValue(2 * i + 1, entry.position);
    } else {
      global[2 * i] = entry.key;
      global[2 * i + 1] = entry.position;
    }
  }

  // Move the worse child up until value fits. The root is the worst retained edge.
  __aicore__ inline void SiftDown(int64_t i, int64_t length, Entry value) {
    while (i < length / 2) {
      int64_t child = 2 * i + 1;
      Entry worse = Read(child);
      if (child + 1 < length) {
        const Entry right = Read(child + 1);
        if (Better(worse, right)) {
          ++child;
          worse = right;
        }
      }
      if (!Better(value, worse)) break;
      Write(i, worse);
      i = child;
    }
    Write(i, value);
  }
};

// Reject whole groups of candidates against the current heap root. For
// 64-bit weights the high word gives a conservative filter; survivors
// still use the full original key (including low bits and the EID tie).
struct CandidateBlock {
  static constexpr uint32_t tile = 256;
  TBuf<TPosition::VECCALC> buffer;
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(buffer, 4 * tile * sizeof(int32_t) + tile / 8);
  }
  __aicore__ inline LocalTensor<uint64_t> Filter(
      GM_ADDR weights, int64_t start, uint32_t n, TopkWeight kind,
      bool ascending, Entry worst, bool& invert) {
    const bool wide = kind == TopkWeight::Int64 || kind == TopkWeight::Float64;
    const bool fp = kind == TopkWeight::Float32 || kind == TopkWeight::Float64;
    auto raw = buffer.Get<int32_t>(), high = raw[2 * tile], clamped = high[tile];
    auto mask = buffer.Get<uint8_t>()[4 * tile * sizeof(int32_t)];
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(weights));
    const uint32_t words = wide ? 2 : 1;
    DataCopyPad(raw, gm[start * words], DataCopyExtParams{
        1, static_cast<uint32_t>(n * words * sizeof(int32_t)), 0, 0, 0},
        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (wide) {
      uint64_t actual = 0;
      GatherMask(high, raw, uint8_t{2}, false, 0,
                 GatherMaskParams{1, static_cast<uint16_t>((n + 31) / 32), 8, 0}, actual);
      PipeBarrier<PIPE_V>();
    } else {
      high = raw;
    }
    int32_t bound = reinterpret_cast<const __gm__ int32_t*>(weights)[
        worst.position * words + words - 1];
    int32_t lower = INT32_MIN, upper = INT32_MAX;
    invert = false;
    // IEEE bit patterns increase for positive numbers and decrease for
    // negative numbers. Any NaNs passing this filter lose in Better().
    if (fp && worst.key == UINT64_MAX) {
      // A numeric candidate can replace a NaN of either sign.
    } else if (fp && bound < 0) {
      if (ascending) { lower = bound; upper = -1; }
      else { lower = bound + 1; upper = -1; invert = true; }
    } else if (ascending) upper = bound;
    else lower = bound;
    Maxs(clamped, high, lower, n);
    PipeBarrier<PIPE_V>();
    Mins(clamped, clamped, upper, n);
    PipeBarrier<PIPE_V>();
    Compare(mask, clamped, high, CMPMODE::EQ, tile);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    return mask.template ReinterpretCast<uint64_t>();
  }
};

template <typename IdT, bool Local>
__aicore__ inline void SelectRow(
    Heap<Local>& heap, CandidateBlock& candidates, int64_t start, int64_t end, int64_t picks, GM_ADDR weights,
    TopkWeight kind, bool ascending, const __gm__ IdT* eid, const __gm__ IdT* cols,
    IdT row, SparseOutputBuffer<IdT>& rr, SparseOutputBuffer<IdT>& cc,
    SparseOutputBuffer<IdT>& ee) {
  for (int64_t i = 0; i < picks; ++i) {
    const auto j = start + i;
    heap.Write(i, {WeightKey(weights, eid ? eid[j] : j, kind, ascending), j});
  }
  for (int64_t i = picks / 2; i > 0; --i)
    heap.SiftDown(i - 1, picks, heap.Read(i - 1));
  Entry worst = heap.Read(0);
  if (!eid && end - start - picks >= CandidateBlock::tile) {
    for (int64_t j = start + picks; j < end; j += CandidateBlock::tile) {
      const uint32_t n = end - j < CandidateBlock::tile ? static_cast<uint32_t>(end - j)
                                                        : CandidateBlock::tile;
      bool invert;
      auto mask = candidates.Filter(weights, j, n, kind, ascending, worst, invert);
      for (uint32_t lane = 0; lane < n; lane += 64) {
        uint64_t bits = mask.GetValue(lane / 64);
        if (invert) bits = ~bits;
        if (n - lane < 64) bits &= (uint64_t{1} << (n - lane)) - 1;
        while (bits) {
          const int64_t pos = j + lane + 63 - CountLeadingZero(bits & (0ULL - bits));
          Entry item{WeightKey(weights, pos, kind, ascending), pos};
          if (Better(item, worst)) {
            heap.SiftDown(0, picks, item);
            worst = heap.Read(0);
          }
          bits &= bits - 1;
        }
      }
    }
  } else {
    for (int64_t j = start + picks; j < end; ++j) {
      Entry item{WeightKey(weights, eid ? eid[j] : j, kind, ascending), j};
      if (Better(item, worst)) {
        heap.SiftDown(0, picks, item);
        worst = heap.Read(0);
      }
    }
  }
  for (int64_t i = picks - 1; i > 0; --i) {
    const Entry root = heap.Read(0);
    heap.SiftDown(0, i, heap.Read(i));
    heap.Write(i, root);
  }
  rr.AppendRepeated(row, picks);
  for (int64_t i = 0; i < picks; ++i) {
    const auto j = heap.Read(i).position;
    cc.Append(cols[j]);
    ee.Append(eid ? eid[j] : static_cast<IdT>(j));
  }
}

template <typename IdT>
__aicore__ inline void RowWiseTopk(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows, GM_ADDR weight,
    GM_ADDR out_r, GM_ADDR out_c, GM_ADDR out_e, GM_ADDR scratch, GM_ADDR metadata,
    uint64_t n, int64_t num_rows, int64_t k, TopkWeight kind, bool ascending) {
  const auto* ptr = reinterpret_cast<const __gm__ IdT*>(indptr);
  const auto* query = reinterpret_cast<const __gm__ IdT*>(rows);
  const auto* cols = reinterpret_cast<const __gm__ IdT*>(indices);
  const auto* eid = reinterpret_cast<const __gm__ IdT*>(data);
  const auto* info = reinterpret_cast<const __gm__ int64_t*>(metadata);
  const uint64_t block = GetBlockIdx(), blocks = GetBlockNum();
  const uint64_t chunk = (n + blocks - 1) / blocks;
  const uint64_t first = chunk * block;
  const uint64_t last = first + chunk < n ? first + chunk : n;
  const uint64_t slot = block * kTopkBlockWords;
  TPipe pipe;
  TBuf<TPosition::VECCALC> entries;
  CandidateBlock candidates;
  SparseOutputBuffer<IdT> rr, cc, ee;
  __gm__ uint64_t* workspace = nullptr;
  if (out_r) {
    candidates.Init(&pipe);
    pipe.InitBuffer(entries, 2 * kTopkLocalEntries * sizeof(uint64_t));
    rr.Init(&pipe, out_r, info[slot]);
    cc.Init(&pipe, out_c, info[slot]);
    ee.Init(&pipe, out_e, info[slot]);
    if (scratch) workspace = reinterpret_cast<__gm__ uint64_t*>(scratch) + info[slot + 1];
  }
  int64_t count = 0, largest = 0;
  for (uint64_t i = first; i < last; ++i) {
    const IdT row = query[i];
    if (row < 0 || row >= num_rows) continue;
    const int64_t start = ptr[row], end = ptr[static_cast<int64_t>(row) + 1];
    const int64_t degree = end - start;
    const int64_t picks = k == -1 || degree < k ? degree : k;
    if (!picks) continue;
    if (!out_r) {
      if (picks > INT64_MAX - count) { count = -1; break; }
      count += picks;
      if (largest < picks) largest = picks;
    } else if (picks <= kTopkLocalEntries) {
      Heap<true> heap{entries.Get<uint64_t>(), nullptr};
      SelectRow(heap, candidates, start, end, picks, weight, kind, ascending, eid, cols, row, rr, cc, ee);
    } else {
      Heap<false> heap{entries.Get<uint64_t>(), workspace};
      SelectRow(heap, candidates, start, end, picks, weight, kind, ascending, eid, cols, row, rr, cc, ee);
    }
  }
  if (!out_r) {
    SparseOutputBuffer<int64_t> result;
    result.Init(&pipe, metadata, slot);
    result.Append(count);
    result.Append(largest);
    result.Flush();
  } else {
    rr.Flush();
    cc.Flush();
    ee.Flush();
    if (scratch) {
      GlobalTensor<uint64_t> gm;
      gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(scratch));
      DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE,
                               DcciDst::CACHELINE_ALL>(gm);
    }
  }
}
}  // namespace

#define TOPK_ENTRY(name, type)                                                    \
  extern "C" __global__ __aicore__ void name(                                     \
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows, GM_ADDR weight, \
      GM_ADDR out_r, GM_ADDR out_c, GM_ADDR out_e, GM_ADDR scratch, GM_ADDR info,  \
      uint64_t n, int64_t num_rows, int64_t k, uint32_t kind, uint32_t ascending) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                               \
    RowWiseTopk<type>(indptr, indices, data, rows, weight, out_r, out_c, out_e,    \
                      scratch, info, n, num_rows, k, static_cast<TopkWeight>(kind), \
                      ascending != 0);                                            \
  }
TOPK_ENTRY(csr_row_wise_topk_int32, int32_t)
TOPK_ENTRY(csr_row_wise_topk_int64, int64_t)
