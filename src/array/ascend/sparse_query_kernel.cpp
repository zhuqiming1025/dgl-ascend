#include "sparse_output_buffer.h"
#include "sparse_structure_tiling.h"

using namespace AscendC;

namespace {
// Packed equality mask of one CSR adjacency tile. For int64, pairs of
// adjacent 32-bit comparisons represent the low and high halves of each ID.
template <typename Id>
class MatchTile {
 public:
  static constexpr uint32_t capacity = 256;
  static constexpr uint32_t lanes = sizeof(Id) / sizeof(int32_t);
  static constexpr uint32_t per_word = 64 / lanes;

  __aicore__ inline void Init(TPipe* pipe, const __gm__ Id* indices) {
    input_.SetGlobalBuffer(const_cast<__gm__ Id*>(indices));
    pipe->InitBuffer(input_buf_, capacity * sizeof(Id));
    pipe->InitBuffer(mask_buf_, 2 * capacity * lanes / 8);
  }

  __aicore__ inline void CompareAt(int64_t start, uint32_t count, Id key) {
    auto values = input_buf_.Get<Id>();
    auto mask = mask_buf_.Get<uint8_t>();
    DataCopyPad(values, input_[start],
                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(Id)), 0, 0, 0},
                DataCopyPadExtParams<Id>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    auto words = values.template ReinterpretCast<int32_t>();
    // CompareScalar requires a whole number of vector repeats. Unloaded
    // lanes only affect the tail bits discarded by Bits().
    const uint32_t width = (count * lanes + 63) / 64 * 64;
    CompareScalar(mask, words, static_cast<int32_t>(key), CMPMODE::EQ, width);
    if constexpr (lanes == 2) {
      CompareScalar(mask[capacity * lanes / 8], words,
                    static_cast<int32_t>(static_cast<uint64_t>(key) >> 32),
                    CMPMODE::EQ, width);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
  }

  __aicore__ inline uint64_t Bits(uint32_t base, uint32_t count) {
    auto mask = mask_buf_.Get<uint64_t>();
    const uint32_t word = base / per_word;
    uint64_t bits = mask.GetValue(word);
    if constexpr (lanes == 2) {
      bits &= mask.GetValue(capacity * lanes / 64 + word) >> 1;
      bits &= 0x5555555555555555ULL;
    }
    const uint32_t remaining = count - base;
    if (remaining < per_word) bits &= (uint64_t{1} << (lanes * remaining)) - 1;
    return bits;
  }

 private:
  GlobalTensor<Id> input_;
  TBuf<TPosition::VECCALC> input_buf_, mask_buf_;
};
}  // namespace

// Count and emit use identical partitions and predicates. Each core receives
// an exclusive offset, preserving query order and every parallel edge.
template <typename T>
__aicore__ inline void SparseQueryKernel(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows, GM_ADDR cols,
    GM_ADDR offsets, GM_ADDR counts, GM_ADDR out_row, GM_ADDR out_col,
    GM_ADDR out_data, GM_ADDR control) {
  const auto* p = reinterpret_cast<const __gm__ SparseQueryTiling*>(control);
  const auto* ptr = reinterpret_cast<const __gm__ T*>(indptr);
  const auto* idx = reinterpret_cast<const __gm__ T*>(indices);
  const auto* ids = reinterpret_cast<const __gm__ T*>(data);
  const auto* qr = reinterpret_cast<const __gm__ T*>(rows);
  const auto* qc = reinterpret_cast<const __gm__ T*>(cols);
  const auto block = GetBlockIdx();
  const auto chunk = (p->queries + GetBlockNum() - 1) / GetBlockNum();
  const int64_t begin = block * chunk;
  const int64_t end = begin + chunk < p->queries ? begin + chunk : p->queries;
  const auto op = p->operation;
  const bool first = op == SparseQuery::First || op == SparseQuery::FirstCSR;
  const bool list = op == SparseQuery::Matches || op == SparseQuery::Successors;
  TPipe pipe;
  SparseOutputBuffer<T> rr, cc, dd;
  if (!list) {
    dd.Init(&pipe, out_data, begin);
  } else if (offsets) {
    const auto start = reinterpret_cast<const __gm__ int64_t*>(offsets)[block];
    rr.Init(&pipe, out_row, start);
    cc.Init(&pipe, out_col, start);
    if (op == SparseQuery::Matches) dd.Init(&pipe, out_data, start);
  }
  MatchTile<T> matches;
  matches.Init(&pipe, idx);
  int64_t count = 0;
  bool invalid = false;
  for (int64_t q = begin; q < end; ++q) {
    const T r = qr[q * p->row_stride];
    const T c = qc[q * p->col_stride];
    T value = first ? -1 : 0;
    if (r >= 0 && r < p->num_rows) {
      const int64_t lo = ptr[r], hi = ptr[r + 1];
      if (hi - lo >= 64 && op != SparseQuery::Successors) {
        // Count whole mask words and enumerate only their set bits on emit.
        bool done = false;
        for (int64_t base = lo; base < hi && !done; base += MatchTile<T>::capacity) {
          const uint32_t n = hi - base < MatchTile<T>::capacity ? hi - base : MatchTile<T>::capacity;
          matches.CompareAt(base, n, c);
          for (uint32_t off = 0; off < n; off += MatchTile<T>::per_word) {
            auto bits = matches.Bits(off, n);
            if (!bits) continue;
            if (list && !offsets) {
              count += GetBitCount<1>(bits);
              continue;
            }
            while (bits) {
              const int64_t j = base + off + __builtin_ctzll(bits) / MatchTile<T>::lanes;
              const T eid = ids ? ids[j] : static_cast<T>(j);
              if (!list) {
                value = first ? eid : 1;
                done = true;
                break;
              }
              rr.Append(r);
              cc.Append(c);
              dd.Append(eid);
              ++count;
              bits &= bits - 1;
            }
            if (done) break;
          }
        }
      } else {
        for (int64_t j = lo; j < hi; ++j) {
          const T eid = ids ? ids[j] : static_cast<T>(j);
          if (op == SparseQuery::Successors) {
            if (eid == q || (!p->backtracking && idx[j] == c)) continue;
          } else if (idx[j] != c) {
            continue;
          }
          if (!list) {
            value = first ? eid : 1;
            break;
          }
          if (offsets) {
            rr.Append(op == SparseQuery::Matches ? r : static_cast<T>(q));
            cc.Append(op == SparseQuery::Matches ? c : eid);
            if (op == SparseQuery::Matches) dd.Append(eid);
          }
          ++count;
        }
      }
    }
    if (op == SparseQuery::Matches || op == SparseQuery::Exists || op == SparseQuery::FirstCSR) {
      invalid |= r < 0 || r >= p->num_rows || c < 0 || c >= p->num_cols;
    }
    if (!list) dd.Append(value);
  }
  if (counts) {
    SparseOutputBuffer<int64_t> result;
    result.Init(&pipe, counts, block * 4);
    result.Append(invalid ? -1 : count);
    result.Flush();
  }
  if (offsets) {
    rr.Flush();
    cc.Flush();
  }
  if (!list || (offsets && op == SparseQuery::Matches)) dd.Flush();
}

#define SPARSE_QUERY_ENTRY(name, type)                                       \
  extern "C" __global__ __aicore__ void name(                                \
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows,           \
      GM_ADDR cols, GM_ADDR offsets, GM_ADDR counts, GM_ADDR out_row,        \
      GM_ADDR out_col, GM_ADDR out_data, GM_ADDR control) {                   \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                          \
    SparseQueryKernel<type>(indptr, indices, data, rows, cols, offsets,      \
                            counts, out_row, out_col, out_data, control);    \
  }

SPARSE_QUERY_ENTRY(sparse_query_i32, int32_t)
SPARSE_QUERY_ENTRY(sparse_query_i64, int64_t)
