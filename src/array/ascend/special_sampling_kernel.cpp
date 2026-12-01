#include "adjacency_scan.h"
#include "sampling_window.h"

using namespace AscendC;
namespace {
__aicore__ inline uint64_t Mix(uint64_t v) {
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
  return v ^ (v >> 31);
}

template <typename I>
__aicore__ inline void Negative(
    __gm__ I* ptr, __gm__ I* indices, __gm__ I* row, __gm__ I* col,
    __gm__ int64_t* slots, __gm__ int64_t* count, __gm__ int64_t* config) {
  const int64_t rows = config[0], cols = config[1], limit = config[2];
  const int64_t attempts = config[3], trials = config[4], capacity = config[5];
  const bool exclude_self = config[6];
  uint64_t rng = config[7];
  TPipe pipe;
  dgl_ascend::AdjacencyScan<I> scan;
  scan.Init(&pipe);
  int64_t size = 0;
  for (int64_t i = 0; i < attempts && size < limit; ++i) {
    for (int64_t j = 0; j < trials; ++j) {
      const I u = Mix(++rng) % rows, v = Mix(++rng) % cols;
      if (exclude_self && u == v) continue;
      const I begin = ptr[u], end = ptr[u + 1];
      if (scan.Contains(indices + begin, static_cast<int64_t>(end) - begin, v)) continue;
      if (capacity) {
        uint64_t h = Mix(Mix(u) + v) & (capacity - 1);
        while (slots[h] >= 0 && (row[slots[h]] != u || col[slots[h]] != v))
          h = (h + 1) & (capacity - 1);
        if (slots[h] >= 0) break;
        slots[h] = size;
      }
      row[size] = u;
      col[size++] = v;
      break;
    }
  }
  *count = size;
}

template <typename I>
__aicore__ inline void FilterEtype(
    __gm__ I* ptr, __gm__ I* col, __gm__ I* eid, __gm__ I* out_ptr,
    __gm__ I* out_col, __gm__ I* out_id, int64_t rows, int64_t lo, int64_t hi) {
  constexpr uint32_t tile = 256;
  TPipe pipe;
  I size = 0;
  out_ptr[0] = 0;
  // Without an EID array, each row already contains an interval of
  // increasing edge IDs. Only its intersection with [lo,hi) is materialized.
  if (!eid) {
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 2 * tile * sizeof(I));
    auto cols = buffer.Get<I>(), ids = cols[tile];
    GlobalTensor<I> input, columns, edges;
    input.SetGlobalBuffer(col);
    columns.SetGlobalBuffer(out_col);
    edges.SetGlobalBuffer(out_id);
    for (int64_t r = 0; r < rows; ++r) {
      const int64_t begin = ptr[r] > lo ? ptr[r] : lo;
      const int64_t end = ptr[r + 1] < hi ? ptr[r + 1] : hi;
      for (int64_t i = begin; i < end; i += tile) {
        const uint32_t n = end - i < tile ? static_cast<uint32_t>(end - i) : tile;
        DataCopyPad(cols, input[i], DataCopyExtParams{
            1, static_cast<uint32_t>(n * sizeof(I)), 0, 0, 0},
            DataCopyPadExtParams<I>{false, 0, 0, 0});
        dgl_ascend::Range(ids, static_cast<I>(i - lo), n);
        dgl_ascend::StoreWindow(columns[size], cols, n);
        dgl_ascend::StoreWindow(edges[size], ids, n);
        size += n;
      }
      out_ptr[r + 1] = size;
    }
    return;
  }
  if constexpr (sizeof(I) == 4) {
    if (lo >= 0 && lo < hi && hi <= INT32_MAX && rows && ptr[rows] / rows >= 16) {
      TBuf<TPosition::VECCALC> buffer;
      pipe.InitBuffer(buffer, 4 * tile * sizeof(I) + tile / 8);
      auto cols = buffer.Get<I>(), ids = cols[tile], tmp = ids[tile], selected = tmp[tile];
      auto mask = buffer.Get<uint8_t>()[4 * tile * sizeof(I)];
      GlobalTensor<I> input, inputIds, columns, edges;
      input.SetGlobalBuffer(col);
      inputIds.SetGlobalBuffer(eid);
      columns.SetGlobalBuffer(out_col);
      edges.SetGlobalBuffer(out_id);
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = ptr[r]; i < ptr[r + 1]; i += tile) {
          const uint32_t n = ptr[r + 1] - i < tile ? static_cast<uint32_t>(ptr[r + 1] - i) : tile;
          const DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(I)), 0, 0, 0};
          const DataCopyPadExtParams<I> pad{false, 0, 0, 0};
          DataCopyPad(cols, input[i], cp, pad);
          DataCopyPad(ids, inputIds[i], cp, pad);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          Maxs(tmp, ids, static_cast<I>(lo), n);
          PipeBarrier<PIPE_V>();
          Mins(tmp, tmp, static_cast<I>(hi - 1), n);
          PipeBarrier<PIPE_V>();
          Compare(mask, ids, tmp, CMPMODE::EQ, tile);
          PipeBarrier<PIPE_V>();
          Adds(tmp, ids, static_cast<I>(-lo), n);
          uint64_t count = 0;
          const GatherMaskParams compact{1, 1, 8, 8};
          GatherMask(selected, cols, mask.template ReinterpretCast<uint32_t>(), true, n, compact, count);
          dgl_ascend::StoreWindow(columns[size], selected, count);
          GatherMask(selected, tmp, mask.template ReinterpretCast<uint32_t>(), true, n, compact, count);
          dgl_ascend::StoreWindow(edges[size], selected, count);
          size += count;
        }
        out_ptr[r + 1] = size;
      }
      return;
    }
  }
  for (int64_t r = 0; r < rows; ++r) {
    for (I e = ptr[r]; e < ptr[r + 1]; ++e) {
      I id = eid[e];
      if (id >= lo && id < hi) {
        out_col[size] = col[e];
        out_id[size++] = id - lo;
      }
    }
    out_ptr[r + 1] = size;
  }
}
}  // namespace

extern "C" __global__ __aicore__ void global_negative(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR out_row, GM_ADDR out_col, GM_ADDR slots,
    GM_ADDR count, GM_ADDR config, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define SAMPLE(I)                                                             \
  Negative(                                                                   \
      (__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)out_row, (__gm__ I*)out_col, \
      (__gm__ int64_t*)slots, (__gm__ int64_t*)count, (__gm__ int64_t*)config)
  if (bits == 32)
    SAMPLE(int32_t);
  else
    SAMPLE(int64_t);
#undef SAMPLE
}

extern "C" __global__ __aicore__ void filter_etype(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR out_ptr, GM_ADDR out_col,
    GM_ADDR out_id, int64_t rows, int64_t lo, int64_t hi, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define FILTER(I)                                                         \
  FilterEtype(                                                            \
      (__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)eid, (__gm__ I*)out_ptr, \
      (__gm__ I*)out_col, (__gm__ I*)out_id, rows, lo, hi)
  if (bits == 32)
    FILTER(int32_t);
  else
    FILTER(int64_t);
#undef FILTER
}
