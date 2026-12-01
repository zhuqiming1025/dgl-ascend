#pragma once

#include "array_sequence_tiling.h"
#include "vector_id.h"
#include "vector_id_math.h"

namespace sequence_device {
using namespace AscendC;
constexpr uint32_t kTile = 256;

template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr) {
  GlobalTensor<T> result;
  result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  return result;
}

template <typename T>
__aicore__ inline void Read(
    LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
  DataCopyPad(
      dst, src, {1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
      DataCopyPadExtParams<T>{false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_V>(0);
  WaitFlag<HardEvent::MTE2_V>(0);
}

template <typename T>
__aicore__ inline void Write(
    GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
  SetFlag<HardEvent::V_MTE3>(0);
  WaitFlag<HardEvent::V_MTE3>(0);
  DataCopyPad(dst, src, {1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0});
  PipeBarrier<PIPE_ALL>();  // The next tile may reuse the same UB storage.
}

template <typename Word, typename Id>
__aicore__ inline void CopySlices(
    GM_ADDR input, GM_ADDR output, const __gm__ Id* offsets,
    const __gm__ ArraySequenceTiling& t, int64_t begin, int64_t end) {
  if (begin == end) return;
  int64_t row = 0, hi = t.rows;
  while (row + 1 < hi) {
    const int64_t mid = row + (hi - row) / 2;
    if (offsets[mid] <= begin)
      row = mid;
    else
      hi = mid;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, kTile * sizeof(Word));
  auto tile = buf.Get<Word>();
  auto src = Global<Word>(input), dst = Global<Word>(output);
  for (int64_t pos = begin; pos < end; ++row) {
    const int64_t row_end =
        row + 1 < t.rows ? offsets[row + 1] : t.outputLength;
    const int64_t stop = row_end < end ? row_end : end;
    if (stop == pos) continue;
    Word repeated = 0;
    int64_t input_base = 0;
    if (t.stride < 0)
      repeated = src.GetValue(row);
    else
      input_base = row * t.stride - offsets[row];
    while (pos < stop) {
      const uint32_t n = stop - pos < kTile ? stop - pos : kTile;
      if (t.stride < 0)
        dgl_ascend::Fill(tile, repeated, n);
      else {
        Read(tile, src[input_base + pos], n);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
      }
      Write(dst[pos], tile, n);
      pos += n;
    }
  }
}

// Compute one bit per element. Int64 values use both words, including when
// the low word is zero. Compare writes whole 64-bit masks at a time.
template <typename T, uint32_t Tile>
__aicore__ inline void Bitmap(
    dgl_ascend::VectorIdMath<T, Tile>& math, LocalTensor<T> src,
    LocalTensor<T> target, LocalTensor<T> flags, LocalTensor<int32_t> small,
    LocalTensor<int32_t> ones, LocalTensor<uint8_t> bits, uint32_t n,
    dgl_ascend::BinaryOp op) {
  math.Apply(flags, src, target, n, op);
  if constexpr (sizeof(T) == 8) {
    Cast(
        small, flags.template ReinterpretCast<int64_t>(), RoundMode::CAST_NONE,
        n);
    PipeBarrier<PIPE_V>();
  } else {
    small = flags.template ReinterpretCast<int32_t>();
  }
  Compare(bits, small, ones, CMPMODE::EQ, (n + 63) / 64 * 64);
  PipeBarrier<PIPE_V>();
}

// Search one packed word at a time. Mask off uninitialized lanes after a
// partial last repeat before reporting a match.
__aicore__ inline uint32_t FirstSet(LocalTensor<uint8_t> bits, uint32_t n) {
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  auto words = bits.ReinterpretCast<uint64_t>();
  for (uint32_t i = 0; i < n; i += 64) {
    uint64_t mask = words.GetValue(i / 64);
    if (n - i < 64) mask &= ~uint64_t{0} >> (64 - (n - i));
    if (mask) return i + __builtin_ctzll(mask);
  }
  return n;
}

template <typename T>
__aicore__ inline void Padding(
    GM_ADDR input, GM_ADDR output, const __gm__ ArraySequenceTiling& t,
    int64_t begin, int64_t end) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(
      buf, 4 * kTile * sizeof(T) + 2 * kTile * sizeof(int32_t) + 32);
  auto src = buf.Get<T>(), target = src[kTile], flags = src[2 * kTile];
  auto filter = src[3 * kTile];
  auto small = src[4 * kTile].template ReinterpretCast<int32_t>();
  auto ones = small[kTile];
  auto bitmap = ones[kTile].template ReinterpretCast<uint8_t>();
  auto data = Global<T>(input);
  auto result = Global<int64_t>(output);
  dgl_ascend::VectorIdMath<T, kTile> math;
  math.Init(&pipe);
  dgl_ascend::Fill(target, static_cast<T>(t.padBits), kTile);
  dgl_ascend::Fill(filter, static_cast<T>(t.padMask), kTile);
  Duplicate(ones, int32_t{1}, kTile);
  PipeBarrier<PIPE_V>();
  if (t.padIsNan || !t.columns) {
    // These rows all have the same length.
    auto lengths = src.template ReinterpretCast<int64_t>();
    constexpr uint32_t capacity = kTile * sizeof(T) / sizeof(int64_t);
    dgl_ascend::Fill(lengths, t.columns, capacity);
    for (int64_t i = begin; i < end; i += capacity) {
      Write(result[i], lengths, end - i < capacity ? end - i : capacity);
    }
    return;
  }
  const bool signed_zero =
      static_cast<T>(t.padMask) != static_cast<T>(~uint64_t{0});
  for (int64_t row = begin; row < end; ++row) {
    int64_t col = 0;
    while (col < t.columns) {
      uint32_t n = t.columns - col < kTile ? t.columns - col : kTile;
      Read(src, data[row * t.columns + col], n);
      if (signed_zero) {
        auto words = src.template ReinterpretCast<uint16_t>();
        And(words, words, filter.template ReinterpretCast<uint16_t>(),
            n * sizeof(T) / 2);
        PipeBarrier<PIPE_V>();
      }
      Bitmap(
          math, src, target, flags, small, ones, bitmap, n,
          dgl_ascend::BinaryOp::EQ);
      uint32_t first = FirstSet(bitmap, n);
      col += first;
      if (first < n) break;
    }
    result.SetValue(row, col);
  }
}

template <typename Word, typename Id>
__aicore__ inline void Scatter(
    GM_ADDR input, GM_ADDR index, GM_ADDR output, GM_ADDR count,
    const __gm__ ArraySequenceTiling& t) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(
      buf, 4 * kTile * sizeof(Id) + 2 * kTile * sizeof(int32_t) + 32);
  auto key = buf.Get<Id>(), limit = key[kTile], flags = key[2 * kTile];
  auto upper = key[3 * kTile];
  auto small = key[4 * kTile].template ReinterpretCast<int32_t>(),
       ones = small[kTile];
  auto bits = ones[kTile].template ReinterpretCast<uint8_t>();
  auto ids = Global<Id>(index);
  auto values = Global<Word>(input), dst = Global<Word>(output);
  dgl_ascend::VectorIdMath<Id, kTile> math;
  math.Init(&pipe);
  dgl_ascend::Fill(limit, Id{0}, kTile);
  const int64_t max_id = sizeof(Id) == 4 ? INT32_MAX : INT64_MAX;
  dgl_ascend::Fill(
      upper,
      static_cast<Id>(
          t.outputLength - 1 < max_id ? t.outputLength - 1 : max_id),
      kTile);
  Duplicate(ones, int32_t{1}, kTile);
  PipeBarrier<PIPE_V>();
  // Validate the entire request before writing into a possibly existing array.
  for (int64_t i = 0; i < t.rows; i += kTile) {
    uint32_t n = t.rows - i < kTile ? t.rows - i : kTile;
    Read(key, ids[i], n);
    Bitmap(
        math, key, limit, flags, small, ones, bits, n,
        dgl_ascend::BinaryOp::LT);
    if (FirstSet(bits, n) != n) {
      *reinterpret_cast<__gm__ int64_t*>(count) = -1;
      return;
    }
    Bitmap(
        math, key, upper, flags, small, ones, bits, n,
        dgl_ascend::BinaryOp::GT);
    if (FirstSet(bits, n) != n) {
      *reinterpret_cast<__gm__ int64_t*>(count) = -1;
      return;
    }
  }
  // Updates to repeated destinations must remain in input order. DMA the
  // source and IDs into UB; only destination addressing remains scalar.
  TBuf<TPosition::VECCALC> source_buffer;
  pipe.InitBuffer(source_buffer, kTile * sizeof(Word));
  auto payload = source_buffer.Get<Word>();
  for (int64_t i = 0; i < t.rows; i += kTile) {
    uint32_t n = t.rows - i < kTile ? t.rows - i : kTile;
    Read(key, ids[i], n);
    Read(payload, values[i], n);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    for (uint32_t j = 0; j < n; ++j)
      dst.SetValue(key.GetValue(j), payload.GetValue(j));
  }
  *reinterpret_cast<__gm__ int64_t*>(count) = 0;
}

template <typename T>
__aicore__ inline void Prefix(
    GM_ADDR input, GM_ADDR output, GM_ADDR count, int64_t rows, int64_t columns,
    bool prepend, bool offsets) {
  const auto src = Global<T>(input);
  auto dst = Global<T>(output);
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 9 * kTile * sizeof(T) + 32);
  auto storage = buf.Get<T>();
  // The zero region before each bank supplies zero for negative scan indices.
  auto a = storage[kTile], b = storage[3 * kTile], shifted = storage[4 * kTile];
  auto extra = storage[5 * kTile], flags = storage[6 * kTile];
  auto indices = storage[7 * kTile].template ReinterpretCast<int32_t>();
  auto ones = storage[8 * kTile].template ReinterpretCast<int32_t>();
  auto bitmap = storage[9 * kTile].template ReinterpretCast<uint8_t>();
  auto small = shifted.template ReinterpretCast<int32_t>();
  dgl_ascend::VectorIdMath<T, kTile> math;
  math.Init(&pipe);
  Duplicate(
      storage.template ReinterpretCast<int32_t>(), int32_t{0},
      kTile * sizeof(T) / 4);
  Duplicate(
      storage[2 * kTile].template ReinterpretCast<int32_t>(), int32_t{0},
      kTile * sizeof(T) / 4);
  CreateVecIndex(indices, int32_t{0}, kTile * sizeof(T) / 4);
  Muls(indices, indices, int32_t{4}, kTile * sizeof(T) / 4);
  Duplicate(ones, int32_t{1}, kTile);
  PipeBarrier<PIPE_V>();
  if (!offsets && prepend) Write(dst, storage, 1);
  T carry = 0;
  for (int64_t pos = 0; pos < rows; pos += kTile) {
    uint32_t n = rows - pos < kTile ? rows - pos : kTile;
    Read(a, src[pos], n);
    if (offsets) {
      // Unsigned packing is only valid for lengths in [0, columns].
      T upper =
          columns < static_cast<int64_t>(sizeof(T) == 4 ? INT32_MAX : INT64_MAX)
              ? static_cast<T>(columns)
              : static_cast<T>(sizeof(T) == 4 ? INT32_MAX : INT64_MAX);
      for (uint32_t bound = 0; bound < 2; ++bound) {
        dgl_ascend::Fill(extra, bound ? upper : T{0}, n);
        Bitmap(
            math, a, extra, flags, small, ones, bitmap, n,
            bound ? dgl_ascend::BinaryOp::GT : dgl_ascend::BinaryOp::LT);
        if (FirstSet(bitmap, n) != n) {
          *reinterpret_cast<__gm__ int64_t*>(count) = -1;
          return;
        }
      }
    }
    auto cur = a, next = b, base = storage, other = storage[2 * kTile];
    for (uint32_t shift = 1; shift < n; shift *= 2) {
      Gather(
          shifted.template ReinterpretCast<int32_t>(),
          base.template ReinterpretCast<int32_t>(),
          indices.template ReinterpretCast<uint32_t>(),
          (kTile - shift) * sizeof(T), n * sizeof(T) / 4);
      PipeBarrier<PIPE_V>();
      math.Apply(next, cur, shifted, n, dgl_ascend::BinaryOp::Add);
      auto tmp = cur;
      cur = next;
      next = tmp;
      tmp = base;
      base = other;
      other = tmp;
    }
    dgl_ascend::Fill(extra, carry, n);
    math.Apply(next, cur, extra, n, dgl_ascend::BinaryOp::Add);
    if (offsets) {
      // Each input fits in signed T. At the first overflowing prefix the
      // modular sum becomes negative, even if a later prefix wraps again.
      dgl_ascend::Fill(extra, T{0}, n);
      Bitmap(
          math, next, extra, flags, small, ones, bitmap, n,
          dgl_ascend::BinaryOp::LT);
      if (FirstSet(bitmap, n) != n) {
        *reinterpret_cast<__gm__ int64_t*>(count) = -1;
        return;
      }
      if (!pos) Write(dst, storage, 1);
      uint32_t written = pos + n == rows ? n - 1 : n;
      if (written) Write(dst[pos + 1], next, written);
    } else {
      Write(dst[pos + prepend], next, n);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    carry = next.GetValue(n - 1);
  }
  if (count)
    *reinterpret_cast<__gm__ int64_t*>(count) = static_cast<int64_t>(carry);
}

template <typename T, bool CountOnly = false>
__aicore__ inline void NonZero(
    GM_ADDR input, GM_ADDR output, GM_ADDR count, int64_t rows,
    int64_t first_row = 0) {
  constexpr uint32_t lanes = 64;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 9 * lanes * sizeof(int64_t) + 32);
  auto base = buf.Get<int64_t>();
  auto src = base.template ReinterpretCast<T>();
  auto zero = base[lanes].template ReinterpretCast<T>();
  auto flags = base[2 * lanes].template ReinterpretCast<T>();
  auto small = base[3 * lanes].template ReinterpretCast<int32_t>();
  auto ones = base[4 * lanes].template ReinterpretCast<int32_t>();
  auto indices = base[5 * lanes].template ReinterpretCast<int32_t>();
  auto compact = base[6 * lanes].template ReinterpretCast<int32_t>();
  auto extended = base[7 * lanes], positions = base[8 * lanes];
  auto bits = base[9 * lanes].template ReinterpretCast<uint8_t>();
  dgl_ascend::VectorIdMath<T, lanes> math;
  dgl_ascend::VectorIdMath<int64_t, lanes> add_base;
  math.Init(&pipe);
  if constexpr (!CountOnly) add_base.Init(&pipe);
  dgl_ascend::Fill(zero, T{0}, lanes);
  Duplicate(ones, int32_t{1}, lanes);
  if constexpr (!CountOnly) CreateVecIndex(indices, int32_t{0}, lanes);
  auto values = Global<T>(input);
  auto result = Global<int64_t>(output);
  int64_t total = 0;
  for (int64_t pos = 0; pos < rows; pos += lanes) {
    uint32_t n = rows - pos < lanes ? rows - pos : lanes;
    Read(src, values[pos], n);
    Bitmap(
        math, src, zero, flags, small, ones, bits, n, dgl_ascend::BinaryOp::NE);
    if constexpr (CountOnly) {
      SetFlag<HardEvent::V_S>(0);
      WaitFlag<HardEvent::V_S>(0);
      uint64_t mask = bits.template ReinterpretCast<uint64_t>().GetValue(0);
      if (n < 64) mask &= ~uint64_t{0} >> (64 - n);
      total += __builtin_popcountll(mask);
      continue;
    }
    uint64_t kept = 0;
    GatherMask(
        compact, indices, bits.template ReinterpretCast<uint32_t>(), true, n,
        {1, 1, 8, 0}, kept);
    if (!kept) continue;
    PipeBarrier<PIPE_V>();
    Cast(extended, compact, RoundMode::CAST_NONE, kept);
    // src is dead after compaction. Reuse its buffer for the 64-bit base.
    dgl_ascend::Fill(base, first_row + pos, kept);
    add_base.Apply(positions, extended, base, kept, dgl_ascend::BinaryOp::Add);
    Write(result[total], positions, kept);
    total += kept;
  }
  if (count) *reinterpret_cast<__gm__ int64_t*>(count) = total;
}
// After independent per-core scans, adjust the contiguous output tiles by
// the preceding cores' totals. Only the short (one entry per core) metadata
// prefix is scalar. NonZero copies already compacted tiles to their final
// offsets.
template <typename T>
__aicore__ inline void FinishBlocks(
    GM_ADDR input, GM_ADDR totals, GM_ADDR output, GM_ADDR count,
    const __gm__ ArraySequenceTiling& t, int64_t begin, int64_t end) {
  auto sizes = reinterpret_cast<const __gm__ int64_t*>(totals);
  uint64_t base = 0, total = 0;
  const uint32_t core = GetBlockIdx();
  for (uint32_t i = 0; i < GetBlockNum(); ++i) {
    int64_t size = sizes[i * kSequenceCountStride];
    if (t.op == SequenceOp::FinishOffsets &&
        (size < 0 || static_cast<uint64_t>(size) >
                         static_cast<uint64_t>(t.outputLength) - total)) {
      if (!core) *reinterpret_cast<__gm__ int64_t*>(count) = -1;
      return;
    }
    if (i == core) base = total;
    total += static_cast<uint64_t>(size);
  }
  if (!core && count)
    *reinterpret_cast<__gm__ int64_t*>(count) = static_cast<int64_t>(total);
  if (t.op == SequenceOp::MergeNonZero) {
    NonZero<T>(
        input + begin * sizeof(T), output + base * sizeof(int64_t), nullptr,
        end - begin, begin);
    return;
  }
  if (!base) return;
  auto src = Global<T>(input), dst = Global<T>(output);
  int64_t n = end - begin;
  int64_t start = begin + (t.op == SequenceOp::AddBlockSums && t.prependZero);
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 3 * kTile * sizeof(T));
  auto tile = buf.Get<T>(), offset = tile[kTile], adjusted = tile[2 * kTile];
  dgl_ascend::VectorIdMath<T, kTile> math;
  math.Init(&pipe);
  dgl_ascend::Fill(offset, static_cast<T>(base), kTile);
  PipeBarrier<PIPE_V>();
  for (int64_t i = 0; i < n; i += kTile) {
    uint32_t size = n - i < kTile ? n - i : kTile;
    Read(tile, src[start + i], size);
    math.Apply(adjusted, tile, offset, size, dgl_ascend::BinaryOp::Add);
    Write(dst[start + i], adjusted, size);
  }
}
}  // namespace sequence_device
