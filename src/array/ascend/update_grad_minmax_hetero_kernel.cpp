// Conditional FP32 scatter-add. Adjacent winning features for the same
// destination row form a contiguous atomic DMA transfer.
#include "feature_tile.h"

namespace {
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_TOTAL_SIZE = 192 * 1024;
constexpr uint32_t UB_RESERVED = 2048;
constexpr uint32_t UB_AVAILABLE = UB_TOTAL_SIZE - UB_RESERVED;
constexpr uint32_t BYTE_ALIGN = 32;
constexpr uint32_t BLOCK_COUNT_MAX = 4095;
constexpr uint32_t SCRATCH_BYTES = 32;
}  // namespace

// =========================================================================
// UpdateGradMinMax_hetero : conditional atomic scatter-add
//   out[idx[r,c], c] += feat[r,c]   when idx_etype[r,c] == type
// =========================================================================
class KernelUpdateGradMinMaxHetero {
 public:
  __aicore__ inline void Init(GM_ADDR feat, GM_ADDR idx, GM_ADDR idx_etype,
                              GM_ADDR out, GM_ADDR tiling_ptr) {

    AscendC::GlobalTensor<uint32_t> tilingGm;
    tilingGm.SetGlobalBuffer((__gm__ uint32_t*)tiling_ptr, 4);
    this->N = tilingGm.GetValue(0);
    this->M = tilingGm.GetValue(1);
    this->featDim = tilingGm.GetValue(2);
    this->type = tilingGm.GetValue(3);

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
    this->myRows = (this->endRow > this->startRow)
                       ? (this->endRow - this->startRow)
                       : 0;

    idxGm.SetGlobalBuffer((__gm__ uint32_t*)idx, this->N * this->featDim);
    idxEtypeGm.SetGlobalBuffer(
        (__gm__ uint32_t*)idx_etype, this->N * this->featDim);
    featGm.SetGlobalBuffer((__gm__ float*)feat, this->N * this->featDim);
    outputGm.SetGlobalBuffer((__gm__ float*)out, this->M * this->featDim);

    // UB budget: subtract scratchBuf (32B), then split over featQueue*2 +
    // idxBuf + idxEtypeBuf (coefficient 4).
    uint32_t ubForFeat =
        (UB_AVAILABLE > SCRATCH_BYTES) ? (UB_AVAILABLE - SCRATCH_BYTES) : 0;
    uint32_t denom = (BUFFER_NUM + 1 + 1) * rowAlignedBytes;
    this->batchItems = (denom > 0) ? (ubForFeat / denom) : 0;
    if (this->batchItems == 0) this->batchItems = 1;
    if (this->batchItems > BLOCK_COUNT_MAX) this->batchItems = BLOCK_COUNT_MAX;

    pipe.InitBuffer(
        featQueue, BUFFER_NUM, this->batchItems * rowAlignedBytes);
    pipe.InitBuffer(idxBuf, this->batchItems * rowAlignedBytes);
    pipe.InitBuffer(idxEtypeBuf, this->batchItems * rowAlignedBytes);
    pipe.InitBuffer(scratchBuf, SCRATCH_BYTES);


  }

  __aicore__ inline void Process() {
    if (this->myRows == 0) return;

    // Atomic += mode for the element-level DataCopyPad writes (per-core,
    // per-MTE3-pipe, paired with SetAtomicNone after the MTE3 is drained).
    AscendC::SetAtomicAdd<float>();

    for (uint32_t row = this->startRow; row < this->endRow;
         row += this->batchItems) {
      uint32_t remaining = this->endRow - row;
      uint32_t itemCount =
          remaining > this->batchItems ? this->batchItems : remaining;
      ProcessBatch(row, itemCount);
    }

    // Drain MTE3 before resetting the atomic mode.
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();


  }

 private:
  __aicore__ inline void ProcessBatch(uint32_t row, uint32_t itemCount) {
    AscendC::LocalTensor<float> featBatch = featQueue.AllocTensor<float>();

    AscendC::DataCopyExtParams copyParams = {
        (uint16_t)itemCount, this->rowBytes, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padParams = {
        true, 0, (uint8_t)this->rightPadding, 0.0f};
    AscendC::DataCopyPad<float>(
        featBatch, featGm[row * this->featDim], copyParams, padParams);

    // Preload idx + idx_etype for this batch into UB (MTE2).  idx_etype is
    // loaded with the same 2D block layout as feat ([itemCount, dim]).
    AscendC::LocalTensor<uint32_t> idxLocal = idxBuf.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> idxEtypeLocal = idxEtypeBuf.Get<uint32_t>();
    AscendC::DataCopyPadExtParams<uint32_t> idxPad = {
        true, 0, (uint8_t)this->rightPadding, 0u};
    AscendC::DataCopyPad<uint32_t>(
        idxLocal, idxGm[row * this->featDim], copyParams, idxPad);
    AscendC::DataCopyPad<uint32_t>(
        idxEtypeLocal, idxEtypeGm[row * this->featDim], copyParams, idxPad);

    featQueue.EnQue(featBatch);
    AscendC::LocalTensor<float> featBuf = featQueue.DeQue<float>();

    namespace ft = dgl::ascend::feature;
    using AscendC::HardEvent;
    ft::Fence<HardEvent::MTE2_S>();
    ft::Fence<HardEvent::MTE2_MTE3>();
    auto scratch = scratchBuf.Get<float>();
    constexpr uint32_t block = BYTE_ALIGN / sizeof(float);
    for (uint32_t i = 0; i < itemCount; ++i) {
      const uint32_t rowBase = i * rowAlignedElems;
      for (uint32_t col = 0; col < featDim;) {
        uint32_t first = col++;
        if (idxEtypeLocal.GetValue(rowBase + first) != type) continue;
        const uint32_t dest = idxLocal.GetValue(rowBase + first);
        if (dest >= M) continue;
        while (col < featDim && idxEtypeLocal.GetValue(rowBase + col) == type &&
               idxLocal.GetValue(rowBase + col) == dest) ++col;
        // MTE3 requires a block-aligned UB source. Stage just the unaligned
        // prefix, then transfer the rest directly from the preloaded row.
        if (first % block) {
          const uint32_t align = block - first % block;
          const uint32_t n = col - first < align ? col - first : align;
          const AscendC::DataCopyExtParams cp{1, n * 4, 0, 0, 0};
          AscendC::DataCopyPad(scratch, featGm[(row + i) * featDim + first], cp,
                               AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
          ft::Fence<HardEvent::MTE2_MTE3>();
          AscendC::DataCopyPad(outputGm[dest * featDim + first], scratch, cp);
          ft::Fence<HardEvent::MTE3_MTE2>();
          first += n;
        }
        if (first != col)
          AscendC::DataCopyPad(outputGm[dest * featDim + first], featBuf[rowBase + first],
                               AscendC::DataCopyExtParams{1, (col - first) * 4, 0, 0, 0});
      }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    featQueue.FreeTensor(featBuf);
  }

 private:
  AscendC::TPipe pipe;
  AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> featQueue;
  AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> idxEtypeBuf;
  AscendC::TBuf<AscendC::TPosition::VECCALC> scratchBuf;
  AscendC::GlobalTensor<uint32_t> idxGm;
  AscendC::GlobalTensor<uint32_t> idxEtypeGm;
  AscendC::GlobalTensor<float> featGm;
  AscendC::GlobalTensor<float> outputGm;
  uint32_t N;
  uint32_t M;
  uint32_t featDim;
  uint32_t type;
  uint32_t rowBytes;
  uint32_t rowAlignedElems;
  uint32_t rightPadding;
  uint32_t batchItems;
  uint32_t rowsPerCore;
  uint32_t startRow;
  uint32_t endRow;
  uint32_t myRows;
};

// ---- kernel entry point ----

extern "C" __global__ __aicore__ void kernel_update_grad_minmax_hetero(
    GM_ADDR feat, GM_ADDR idx, GM_ADDR idx_etype, GM_ADDR out,
    GM_ADDR tiling_ptr) {
  KernelUpdateGradMinMaxHetero op;
  op.Init(feat, idx, idx_etype, out, tiling_ptr);
  op.Process();
}
