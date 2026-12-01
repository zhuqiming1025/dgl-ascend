#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {
template <typename Id>
__aicore__ inline void SliceMatrix(
    GM_ADDR ptr, GM_ADDR indices, GM_ADDR edge_ids, GM_ADDR selected_rows,
    GM_ADDR lookup, GM_ADDR offsets, GM_ADDR counts, GM_ADDR flags,
    GM_ADDR out_col, GM_ADDR out_data, int64_t count, int64_t rows, int64_t cols) {
  constexpr uint32_t tile = 256;
  constexpr uint32_t lanes = sizeof(Id) / sizeof(int32_t), per_word = 64 / lanes;
  constexpr int64_t cache_limit = 4096;
  const int64_t chunk = (count - 1) / GetBlockNum() + 1;
  const int64_t first = GetBlockIdx() * chunk;
  const int64_t end = first + chunk < count ? first + chunk : count;
  const bool emit = offsets != nullptr;
  const auto* indptr = reinterpret_cast<const __gm__ Id*>(ptr);
  const auto* seeds = reinterpret_cast<const __gm__ Id*>(selected_rows);
  const auto* eids = reinterpret_cast<const __gm__ Id*>(edge_ids);
  GlobalTensor<Id> source, map;
  source.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(indices));
  map.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(lookup));
  TPipe pipe;
  SparseOutputBuffer<int64_t> lengths;
  SparseOutputBuffer<int32_t> status;
  SparseOutputBuffer<Id> out, data;
  if (emit) {
    if (first >= end) return;
    const int64_t start = reinterpret_cast<const __gm__ int64_t*>(offsets)[first];
    out.Init(&pipe, out_col, start);
    data.Init(&pipe, out_data, start);
  } else {
    status.Init(&pipe, flags, GetBlockIdx());
    lengths.Init(&pipe, counts, first);
  }
  TBuf<TPosition::VECCALC> tmp, cache_buf;
  pipe.InitBuffer(tmp, 4 * tile * sizeof(Id));
  auto ids = tmp.Get<Id>(), mapped = ids[tile];
  auto addr = ids[2 * tile].template ReinterpretCast<uint32_t>();
  auto mask = ids[3 * tile].template ReinterpretCast<uint8_t>();
  const auto pad = DataCopyPadExtParams<Id>{false, 0, 0, 0};
  const bool cached = cols > 0 && cols <= cache_limit;
  LocalTensor<Id> cache;
  if (cached) {
    // One extra invalid entry, isolated from the DMA's padded last block.
    pipe.InitBuffer(cache_buf, (cols + 16) * sizeof(Id));
    cache = cache_buf.Get<Id>();
    DataCopyPad(cache, map, DataCopyExtParams{1, static_cast<uint32_t>(cols * sizeof(Id)), 0, 0, 0}, pad);
    cache.SetValue(cols + 8, static_cast<Id>(-1));
    PipeBarrier<PIPE_ALL>();
  }
  int32_t invalid = 0;
  for (int64_t i = first; i < end; ++i) {
    const Id row = seeds[i];
    int64_t kept = 0;
    if (row < 0 || row >= rows) {
      invalid = 1;
    } else {
      const int64_t begin = indptr[row], limit = indptr[row + 1];
      for (int64_t pos = begin; pos < limit; pos += tile) {
        const uint32_t n = limit - pos < tile ? limit - pos : tile;
        if (n < 16) {
          for (uint32_t j = 0; j < n; ++j) {
            const Id id = source.GetValue(pos + j);
            const Id value = id < 0 || id >= cols ? Id{-1} :
                (cached ? cache.GetValue(id) : map.GetValue(id));
            if (value < 0) continue;
            if (emit) {
              out.Append(value);
              data.Append(eids ? eids[pos + j] : static_cast<Id>(pos + j));
            }
            ++kept;
          }
          continue;
        }
        DataCopyPad(ids, source[pos],
                    DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(Id)), 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        for (uint32_t j = 0; j < n; ++j) {
          const Id id = ids.GetValue(j);
          if (cached) {
            const uint32_t offset = (id < 0 || id >= cols ? cols + 8 : id) * sizeof(Id);
            addr.SetValue(j * lanes, offset);
            if constexpr (lanes == 2) addr.SetValue(j * lanes + 1, offset + 4);
          } else {
            mapped.SetValue(j, id < 0 || id >= cols ? Id{-1} : map.GetValue(id));
          }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        if (cached) {
          Gather(mapped.template ReinterpretCast<uint32_t>(), cache.template ReinterpretCast<uint32_t>(),
                 addr, 0, n * lanes);
          PipeBarrier<PIPE_V>();
        }
        // The high word suffices to distinguish nonnegative int64 IDs from -1.
        CompareScalar(mask, mapped.template ReinterpretCast<int32_t>(), int32_t{-1},
                      CMPMODE::EQ, ((n * lanes + 63) / 64) * 64);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        auto words = mask.template ReinterpretCast<uint64_t>();
        for (uint32_t j = 0; j < n; j += per_word) {
          uint64_t hits = ~words.GetValue(j / per_word);
          if constexpr (lanes == 2) hits = (hits >> 1) & 0x5555555555555555ULL;
          if (n - j < per_word) hits &= (uint64_t{1} << ((n - j) * lanes)) - 1;
          kept += GetBitCount<1>(hits);
          while (emit && hits) {
            const uint32_t k = j + __builtin_ctzll(hits) / lanes;
            out.Append(mapped.GetValue(k));
            data.Append(eids ? eids[pos + k] : static_cast<Id>(pos + k));
            hits &= hits - 1;
          }
        }
      }
    }
    if (!emit) lengths.Append(kept);
  }
  if (emit) {
    out.Flush();
    data.Flush();
  } else {
    lengths.Flush();
    status.Append(invalid);
    status.Flush();
  }
}
}  // namespace

extern "C" __global__ __aicore__ void csr_slice_matrix(
    GM_ADDR ptr, GM_ADDR indices, GM_ADDR edge_ids, GM_ADDR selected_rows,
    GM_ADDR lookup, GM_ADDR offsets, GM_ADDR counts, GM_ADDR flags,
    GM_ADDR out_col, GM_ADDR out_data, int64_t count, int64_t rows,
    int64_t cols, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define SLICE(Id) SliceMatrix<Id>(ptr, indices, edge_ids, selected_rows, lookup, offsets, counts, flags, out_col, out_data, count, rows, cols)
  if (bits == 32) SLICE(int32_t);
  else SLICE(int64_t);
#undef SLICE
}
