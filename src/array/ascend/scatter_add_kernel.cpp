/*
 * @file src/array/ascend/scatter_add_kernel.cpp
 * @brief Ascend C device kernel for Scatter Add on first dimension.
 *
 * Math: out[idx[i], *] += feat[i, *]
 *
 * - SIMD / MemBase paradigm, mirroring segment_reduce_sum_kernel.cpp.
 * - Accumulation: SetAtomicAdd<float>() + DataCopyPad UB->GM (atomic +=),
 *   kernel does NOT zero out; caller pre-zeros out (matches CPU/CUDA contract).
 * - SetAtomicAdd / SetAtomicNone paired to manage the device-persistent atomic
 *   mode register lifecycle (SetAtomicAdd is per-MTE3-pipe / per-core; the
 *   reset after this core's MTE3 is drained does not race with other cores'
 *   in-flight atomic writes).
 * - Multi-core split over N (feat rows); blockDim = min(N, 40) set on host.
 *
 * Key synchronization mechanisms:
 * - idx pre-loaded to UB via TBuf + DataCopyPad, followed by
 *   PipeBarrier<PIPE_ALL> for explicit MTE2->S (Scalar) synchronization
 *   (one-shot load outside the main loop, non-hot-path).
 * - In ProcessBatch, after feat DeQue, SetFlag/WaitFlag<HardEvent::MTE2_MTE3>
 *   event synchronization (hot-path single cross-pipe dependency; Set enqueued
 *   on MTE2 after DataCopyPad, Wait enqueued on MTE3 before DataCopyPad so MTE3
 *   blocks until MTE2 completes — covers the dependency that EnQue/DeQue's
 *   MTE2->V-only sync does not).
 * - Before FreeTensor in ProcessBatch, PipeBarrier<PIPE_ALL> for multi-queue
 *   convergence (MTE3 atomic write + V pipe TQue internal events + MTE2 buffer
 *   reuse). PIPE_ALL is the only reliable option here; narrower
 *   PipeBarrier<PIPE_MTE3> or SetFlag/WaitFlag<MTE3_MTE2> exhibit intermittent
 *   races (V pipe TQue internal events not drained causes AllocTensor
 *   wait_flag<V_MTE2> to return early).
 * - At the end of Process(), PipeBarrier<PIPE_ALL> followed by SetAtomicNone()
 *   to reset the device atomic-add mode (outside the main loop, non-hot-path).
 */
#include "kernel_operator.h"

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_TOTAL_SIZE = 192 * 1024;
constexpr uint32_t UB_RESERVED = 2048;
constexpr uint32_t UB_AVAILABLE = UB_TOTAL_SIZE - UB_RESERVED;
constexpr uint32_t BYTE_ALIGN = 32;
constexpr uint32_t BLOCK_COUNT_MAX = 4095;

class KernelScatterAdd {
public:
    __aicore__ inline void Init(GM_ADDR feat, GM_ADDR idx, GM_ADDR output,
                                GM_ADDR tiling_ptr) {

        AscendC::GlobalTensor<uint32_t> tilingGm;
        tilingGm.SetGlobalBuffer((__gm__ uint32_t*)tiling_ptr, 3);
        this->N = tilingGm.GetValue(0);
        this->M = tilingGm.GetValue(1);
        this->featDim = tilingGm.GetValue(2);

        this->rowBytes = this->featDim * sizeof(float);
        uint32_t rowAlignedBytes =
            (this->rowBytes + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN;
        this->rowAlignedElems = rowAlignedBytes / sizeof(float);
        this->rightPadding = this->rowAlignedElems - this->featDim;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        this->rowsPerCore = (this->N + blockNum - 1) / blockNum;
        this->startRow = blockIdx * this->rowsPerCore;
        this->endRow = (this->startRow + this->rowsPerCore > this->N)
                           ? this->N
                           : (this->startRow + this->rowsPerCore);

        idxGm.SetGlobalBuffer((__gm__ uint32_t*)idx, this->N);
        featGm.SetGlobalBuffer((__gm__ float*)feat, this->N * this->featDim);
        outputGm.SetGlobalBuffer((__gm__ float*)output, this->M * this->featDim);

        uint32_t myRows = (this->endRow > this->startRow)
                              ? (this->endRow - this->startRow)
                              : 0;
        this->myRows = myRows;
        uint32_t idxRowsForBuf = myRows > 0 ? myRows : 1;
        uint32_t idxAlignedBytes =
            ((idxRowsForBuf * sizeof(uint32_t) + BYTE_ALIGN - 1) / BYTE_ALIGN)
            * BYTE_ALIGN;

        uint32_t ubForFeat = (UB_AVAILABLE > idxAlignedBytes)
                                 ? (UB_AVAILABLE - idxAlignedBytes)
                                 : 0;
        this->batchItems = ubForFeat / (BUFFER_NUM * rowAlignedBytes);
        if (this->batchItems == 0) {
            this->batchItems = 1;
        }
        if (this->batchItems > BLOCK_COUNT_MAX) {
            this->batchItems = BLOCK_COUNT_MAX;
        }

        pipe.InitBuffer(featQueue, BUFFER_NUM,
                        this->batchItems * rowAlignedBytes);
        pipe.InitBuffer(idxBuf, idxAlignedBytes);

        // Event ID for MTE2->MTE3 cross-pipe sync.
        evtMte2ToMte3_ = static_cast<int32_t>(
            pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE3>());
    }

    __aicore__ inline void Process() {
        if (this->myRows == 0) {
            return;
        }
        AscendC::LocalTensor<uint32_t> idxLocal = idxBuf.Get<uint32_t>();
        AscendC::DataCopyExtParams idxParams = {
            1, this->myRows * (uint32_t)sizeof(uint32_t), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint32_t> idxPad = {false, 0, 0, 0};
        AscendC::DataCopyPad<uint32_t>(
            idxLocal, idxGm[this->startRow], idxParams, idxPad);
        // MTE2->S sync: ensure idx DataCopyPad completes before scalar GetValue.
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SetAtomicAdd<float>();
        for (uint32_t row = this->startRow; row < this->endRow;
             row += this->batchItems) {
            uint32_t remaining = this->endRow - row;
            uint32_t itemCount = remaining > this->batchItems
                                      ? this->batchItems
                                      : remaining;
            ProcessBatch(row, itemCount, idxLocal);
        }
        // Drain MTE3 before resetting atomic mode.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicNone();

        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evtMte2ToMte3_);
    }

private:
    __aicore__ inline void ProcessBatch(
        uint32_t startRow, uint32_t itemCount,
        const AscendC::LocalTensor<uint32_t>& idxLocal) {
        AscendC::LocalTensor<float> featBatch = featQueue.AllocTensor<float>();

        AscendC::DataCopyExtParams copyParams = {
            (uint16_t)itemCount, this->rowBytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams = {
            true, 0, (uint8_t)this->rightPadding, 0.0f};
        AscendC::DataCopyPad<float>(
            featBatch, featGm[startRow * this->featDim], copyParams, padParams);
        featQueue.EnQue(featBatch);

        AscendC::LocalTensor<float> featBuf = featQueue.DeQue<float>();
        // MTE2->MTE3 sync: MTE3 atomic writes wait for MTE2 source load.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evtMte2ToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evtMte2ToMte3_);
        for (uint32_t i = 0; i < itemCount; ++i) {
            uint32_t writeRow = idxLocal.GetValue(startRow - this->startRow + i);
            if (writeRow >= this->M) continue;
            AscendC::DataCopyExtParams outParams = {1, this->rowBytes, 0, 0, 0};
            AscendC::DataCopyPad<float>(
                outputGm[writeRow * this->featDim],
                featBuf[i * this->rowAlignedElems], outParams);
        }
        // Multi-queue convergence: drain MTE3+V before FreeTensor.
        AscendC::PipeBarrier<PIPE_ALL>();
        featQueue.FreeTensor(featBuf);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> featQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
    AscendC::GlobalTensor<uint32_t> idxGm;
    AscendC::GlobalTensor<float> featGm;
    AscendC::GlobalTensor<float> outputGm;
    int32_t evtMte2ToMte3_;  // MTE2->MTE3 cross-pipe event ID.
    uint32_t N;
    uint32_t M;
    uint32_t featDim;
    uint32_t rowBytes;
    uint32_t rowAlignedElems;
    uint32_t rightPadding;
    uint32_t batchItems;
    uint32_t rowsPerCore;
    uint32_t startRow;
    uint32_t endRow;
    uint32_t myRows;
};

extern "C" __global__ __aicore__ void kernel_scatter_add(
    GM_ADDR feat, GM_ADDR idx, GM_ADDR output, GM_ADDR tiling_ptr) {
    KernelScatterAdd op;
    op.Init(feat, idx, output, tiling_ptr);
    op.Process();
}

#include "bfloat16_bits.h"
#include "feature_tile.h"
#include "fp64_arithmetic.h"
#include "segment_reduce_dtype.h"
#include "scatter_add_tiling.h"

namespace {
template <typename T>
struct ScatterAccumulator {
  using Acc = float;
  __aicore__ static inline Acc Load(T x) { return static_cast<Acc>(x); }
  __aicore__ static inline T Store(Acc x) { return static_cast<T>(x); }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return x + y; }
};
template <>
struct ScatterAccumulator<uint16_t> : ScatterAccumulator<float> {
  __aicore__ static inline Acc Load(uint16_t bits) { return dgl::ascend::BFloat16ToFloat(bits); }
  __aicore__ static inline uint16_t Store(Acc x) { return dgl::ascend::FloatToBFloat16(x); }
};
template <>
struct ScatterAccumulator<uint64_t> {
  using Acc = uint64_t;
  __aicore__ static inline Acc Load(Acc x) { return x; }
  __aicore__ static inline Acc Store(Acc x) { return x; }
  __aicore__ static inline Acc Add(Acc x, Acc y) { return AddFp64Bits(x, y); }
};

// Each core owns a disjoint range of columns across every row. Its private
// GM slab keeps repeated updates and different relations in input order.
// FP16 gradients accumulate in FP32 until the single final conversion.
template <typename T, typename Id>
__aicore__ inline void AccumulateScatter(
    GM_ADDR records, GM_ADDR output, GM_ADDR scratch, int64_t count,
    int64_t rows, int64_t width, int64_t type, int64_t blockStride) {
  using namespace AscendC;
  using Math = ScatterAccumulator<T>;
  using Acc = typename Math::Acc;
  const int64_t perCore = (width - 1) / GetBlockNum() + 1;
  const int64_t first = perCore * GetBlockIdx();
  if (first >= width) return;
  const int64_t columns = width - first < perCore ? width - first : perCore;
  const auto* src = reinterpret_cast<const __gm__ ScatterSource*>(records);
  auto* sums = reinterpret_cast<__gm__ Acc*>(scratch) + GetBlockIdx() * blockStride;
  auto* dst = reinterpret_cast<__gm__ T*>(output);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t j = 0; j < columns; ++j)
      sums[r * columns + j] = Math::Load(dst[r * width + first + j]);
  for (int64_t s = 0; s < count; ++s) {
    const auto* feat = reinterpret_cast<const __gm__ T*>(src[s].features);
    const auto* index = reinterpret_cast<const __gm__ Id*>(src[s].indices);
    const auto* types = reinterpret_cast<const __gm__ Id*>(src[s].types);
    for (int64_t r = 0; r < src[s].rows; ++r) {
      for (int64_t j = 0; j < columns; ++j) {
        const int64_t pos = r * width + first + j;
        if (types && types[pos] != type) continue;
        const Id dest = types ? index[pos] : index[r];
        if (dest < 0 || dest >= rows) continue;
        const int64_t p = static_cast<int64_t>(dest) * columns + j;
        sums[p] = Math::Add(sums[p], Math::Load(feat[pos]));
      }
    }
  }

  constexpr uint32_t tile = 256;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * sizeof(T));
  auto local = buffer.Get<T>();
  GlobalTensor<T> out;
  out.SetGlobalBuffer(dst);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t j = 0; j < columns; j += tile) {
      const uint32_t n = columns - j < tile ? static_cast<uint32_t>(columns - j) : tile;
      for (uint32_t i = 0; i < n; ++i)
        local.SetValue(i, Math::Store(sums[r * columns + j + i]));
      SetFlag<HardEvent::S_MTE3>(0);
      WaitFlag<HardEvent::S_MTE3>(0);
      DataCopyPad(out[r * width + first + j], local,
                  DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0});
      SetFlag<HardEvent::MTE3_S>(0);
      WaitFlag<HardEvent::MTE3_S>(0);
    }
  }
}

// Keep the accumulator for a column strip in UB when all destinations fit.
// A 2D DMA reads a batch of input rows. Only the row IDs are scalar.
template <typename T, typename Id>
__aicore__ inline void ScatterCached(
    const __gm__ ScatterSource* inputs, __gm__ T* dst, int64_t count,
    int64_t rows, int64_t width, int64_t first, uint32_t columns, uint32_t stride) {
  using namespace AscendC;
  namespace ft = dgl::ascend::feature;
  constexpr uint32_t batch = 32;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, (rows + batch) * stride * sizeof(float) + batch * stride * sizeof(T));
  auto sums = buffer.Get<float>(), data = sums[rows * stride];
  auto raw = data[batch * stride].template ReinterpretCast<T>();
  const uint32_t bytes = columns * sizeof(T), gap = (width - columns) * sizeof(T);
  const DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(stride - columns), 0};
  GlobalTensor<T> out;
  out.SetGlobalBuffer(dst + first);
  for (int64_t input = -1; input < count; ++input) {
    const int64_t size = input < 0 ? rows : inputs[input].rows;
    const auto* idx = input < 0 ? nullptr : reinterpret_cast<const __gm__ Id*>(inputs[input].indices);
    GlobalTensor<T> src;
    src.SetGlobalBuffer(input < 0 ? dst + first : reinterpret_cast<__gm__ T*>(inputs[input].features) + first);
    for (int64_t start = 0; start < size; start += batch) {
      const uint16_t n = size - start < batch ? size - start : batch;
      const DataCopyExtParams cp{n, bytes, gap, 0, 0};
      ft::Fence<HardEvent::V_MTE2>();
      auto values = input < 0 ? sums[start * stride] : data;
      if constexpr (sizeof(T) == 4) {
        DataCopyPad(values, src[start * width], cp, pad);
        ft::Fence<HardEvent::MTE2_V>();
      } else {
        DataCopyPad(raw, src[start * width], cp, pad);
        ft::Fence<HardEvent::MTE2_V>();
        if constexpr (std::is_same<T, half>::value)
          Cast(values, raw, RoundMode::CAST_NONE, n * stride);
        else
          Cast(values, raw.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n * stride);
        PipeBarrier<PIPE_V>();
      }
      if (input < 0) continue;
      for (uint32_t j = 0; j < n; ++j) {
        const Id target = idx[start + j];
        if (target < 0 || target >= rows) continue;
        auto acc = sums[static_cast<int64_t>(target) * stride];
        Add(acc, acc, data[j * stride], columns);
        PipeBarrier<PIPE_V>();
      }
    }
  }
  for (int64_t start = 0; start < rows; start += batch) {
    const uint16_t n = rows - start < batch ? rows - start : batch;
    auto values = sums[start * stride];
    const DataCopyExtParams cp{n, bytes, 0, gap, 0};
    if constexpr (sizeof(T) == 4) {
      ft::Fence<HardEvent::V_MTE3>();
      DataCopyPad(out[start * width], values, cp);
    } else {
      ft::Narrow(raw, values, n * stride);
      ft::Fence<HardEvent::V_MTE3>();
      DataCopyPad(out[start * width], raw, cp);
    }
    ft::Fence<HardEvent::MTE3_V>();
  }
}

// Each core owns an independent FP32 scratch slab. Accumulate whole runs of
// adjacent features, retaining input row order and a single final rounding.
template <typename T, typename Id>
__aicore__ inline void AccumulateScatterTiles(
    GM_ADDR records, GM_ADDR output, GM_ADDR scratch, int64_t count,
    int64_t rows, int64_t width, int64_t type, int64_t blockStride) {
  using namespace AscendC;
  namespace ft = dgl::ascend::feature;
  const int64_t perCore = (width - 1) / GetBlockNum() + 1;
  const int64_t first = perCore * GetBlockIdx();
  if (first >= width) return;
  const int64_t columns = width - first < perCore ? width - first : perCore;
  const auto* inputs = reinterpret_cast<const __gm__ ScatterSource*>(records);
  auto* dst = reinterpret_cast<__gm__ T*>(output);
  auto* sums = reinterpret_cast<__gm__ float*>(scratch) + GetBlockIdx() * blockStride;
  const uint32_t alignment = 32 / sizeof(T);
  const int64_t stride = (columns + alignment - 1) / alignment * alignment;
  bool cached = columns <= 128 && rows <= 16384 / stride && width <= UINT32_MAX / sizeof(T);
  for (int64_t s = 0; cached && s < count; ++s) cached = !inputs[s].types;
  if (cached) {
    ScatterCached<T, Id>(inputs, dst, count, rows, width, first, columns, stride);
    return;
  }
  constexpr uint32_t tile = 128;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * (2 * sizeof(float) + sizeof(T)));
  auto x = buffer.Get<float>(), acc = x[tile];
  auto staging = x[2 * tile].template ReinterpretCast<T>();
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t j = 0; j < columns; j += tile) {
      const uint32_t n = columns - j < tile ? columns - j : tile;
      ft::Load(x, staging, dst + r * width + first + j, n);
      ft::Store(sums + r * columns + j, x, acc, n);
    }
  }
  for (int64_t s = 0; s < count; ++s) {
    const auto* feat = reinterpret_cast<const __gm__ T*>(inputs[s].features);
    const auto* idx = reinterpret_cast<const __gm__ Id*>(inputs[s].indices);
    const auto* types = reinterpret_cast<const __gm__ Id*>(inputs[s].types);
    for (int64_t r = 0; r < inputs[s].rows; ++r) {
      const int64_t base = r * width + first;
      for (int64_t j = 0; j < columns;) {
        const int64_t start = j++;
        if (types && types[base + start] != type) continue;
        const Id dest = types ? idx[base + start] : idx[r];
        if (dest < 0 || dest >= rows) continue;
        const int64_t end = columns - start < tile ? columns : start + tile;
        if (types) {
          while (j < end && types[base + j] == type && idx[base + j] == dest) ++j;
        } else {
          j = end;
        }
        const uint32_t n = j - start;
        auto* target = sums + static_cast<int64_t>(dest) * columns + start;
        ft::Load(x, staging, feat + base + start, n);
        ft::Load(acc, acc, target, n);
        Add(acc, acc, x, n);
        ft::Store(target, acc, x, n);
      }
    }
  }
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t j = 0; j < columns; j += tile) {
      const uint32_t n = columns - j < tile ? columns - j : tile;
      ft::Load(acc, x, sums + r * columns + j, n);
      ft::Store(dst + r * width + first + j, acc, staging, n);
    }
  }
}

template <typename Id>
__aicore__ inline void DispatchScatter(
    GM_ADDR records, GM_ADDR output, GM_ADDR scratch, int64_t count,
    int64_t rows, int64_t width, int64_t type, int64_t stride, uint32_t format) {
  const auto typeCode = static_cast<ReduceFeature>(format);
  if (typeCode == ReduceFeature::BF16)
    AccumulateScatterTiles<uint16_t, Id>(records, output, scratch, count, rows, width, type, stride);
  else if (typeCode == ReduceFeature::FP16)
    AccumulateScatterTiles<half, Id>(records, output, scratch, count, rows, width, type, stride);
  else if (typeCode == ReduceFeature::FP32)
    AccumulateScatterTiles<float, Id>(records, output, scratch, count, rows, width, type, stride);
  else
    AccumulateScatter<uint64_t, Id>(records, output, scratch, count, rows, width, type, stride);
}
}  // namespace

extern "C" __global__ __aicore__ void scatter_accumulate(
    GM_ADDR records, GM_ADDR output, GM_ADDR scratch, int64_t count,
    int64_t rows, int64_t width, int64_t type, int64_t stride,
    uint32_t idBits, uint32_t format) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (idBits == 32)
    DispatchScatter<int32_t>(records, output, scratch, count, rows, width, type, stride, format);
  else
    DispatchScatter<int64_t>(records, output, scratch, count, rows, width, type, stride, format);
}
