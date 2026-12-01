#ifdef DGL_USE_ASCEND
#include <algorithm>
#include <limits>

#include "../kernel_decl.h"
#include "edge_softmax_tiling.h"
#include "index_select.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_edge_softmax_kernel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_edge_softmax_general(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*);

namespace dgl {
namespace aten {
namespace {

static void ComputeEdgeSoftmaxTiling(
    EdgeSoftmaxTilingData& tiling, uint32_t numNodes, uint32_t numEdges,
    uint32_t numHeads, uint32_t mode, uint32_t dtype, int64_t coreNum,
    uint32_t ubSize) {
  tiling.numNodes = numNodes;
  tiling.numEdges = numEdges;
  tiling.numHeads = numHeads;
  tiling.mode = mode;
  tiling.dtype = dtype;
  tiling.ubSize = ubSize;

  uint32_t coreNumU32 = static_cast<uint32_t>(coreNum);
  tiling.blockDim = (numNodes < coreNumU32) ? numNodes : coreNumU32;
  if (tiling.blockDim == 0) {
    tiling.rowsPerCore = 0;
  } else {
    tiling.rowsPerCore = (numNodes + tiling.blockDim - 1) / tiling.blockDim;
  }

  tiling.numHeadsAlignedF = (numHeads * sizeof(float) + ALIGN_BYTES - 1) /
                            ALIGN_BYTES * ALIGN_BYTES / sizeof(float);
  if (tiling.numHeadsAlignedF == 0)
    tiling.numHeadsAlignedF = ALIGN_BYTES / sizeof(float);

  tiling.numHeadsAlignedH = (numHeads * HALF_SIZE + ALIGN_BYTES - 1) /
                            ALIGN_BYTES * ALIGN_BYTES / HALF_SIZE;
  if (tiling.numHeadsAlignedH == 0)
    tiling.numHeadsAlignedH = ALIGN_BYTES / HALF_SIZE;

  uint32_t ubAvailable = ubSize > UB_RESERVED ? ubSize - UB_RESERVED : 0;
  uint32_t alignedColsF = tiling.numHeadsAlignedF;
  uint32_t alignedColsH = tiling.numHeadsAlignedH;
  uint32_t alignedCols = (dtype == DTYPE_FP16) ? alignedColsH : alignedColsF;
  bool isAR = (numHeads == 1);
  uint32_t scalarBufs = 4;

  uint32_t indptrCost = (tiling.rowsPerCore + 1) * sizeof(int32_t);
  uint32_t scalarBufSize = isAR ? ALIGN_BYTES : alignedCols * sizeof(float);
  uint32_t fixedCost = indptrCost + scalarBufs * scalarBufSize + TMP_BUF_SIZE;

  uint32_t batchCoeff = (mode == MODE_BACKWARD) ? 7 : 4;
  uint32_t elemBytes =
      (dtype == DTYPE_FP16) ? (sizeof(float) + HALF_SIZE) : sizeof(float);
  uint32_t elemSize = isAR ? elemBytes : alignedCols * elemBytes;
  uint32_t batchCostPerRow = batchCoeff * elemSize;

  uint32_t maxBatchLimit = isAR ? MAX_BATCH_AR : MAX_BATCH;
  uint32_t maxBatch = 1;
  if (fixedCost < ubAvailable && batchCostPerRow > 0) {
    uint32_t remaining = ubAvailable - fixedCost;
    maxBatch = remaining / batchCostPerRow;
    if (maxBatch < 1) maxBatch = 1;
    if (maxBatch > maxBatchLimit) maxBatch = maxBatchLimit;
  }
  tiling.maxBatch = maxBatch;
}

void EdgeSoftmaxAscend(
    const CSRMatrix& csr, NDArray input, NDArray grad, NDArray output,
    bool backward) {
  const auto ctx = input->ctx;
  CHECK_SAME_CONTEXT(input, output);
  CHECK_SAME_DTYPE(input, output);
  CHECK_EQ(input->shape[0], csr.indices.NumElements());
  CHECK_EQ(input.NumElements(), output.NumElements());
  if (backward) {
    CHECK_SAME_CONTEXT(input, grad);
    CHECK_SAME_DTYPE(input, grad);
    CHECK_EQ(input.NumElements(), grad.NumElements());
  }
  if (!input.NumElements()) return;
  CHECK(input.IsContiguous() && output.IsContiguous());
  if (backward) CHECK(grad.IsContiguous());
  const int64_t edges = input->shape[0];
  const int64_t width = input.NumElements() / edges;
  const uint32_t dtype = input->dtype.code == kDGLBfloat ? DTYPE_BF16
                         : input->dtype.bits == 64       ? DTYPE_FP64
                         : input->dtype.bits == 16       ? DTYPE_FP16
                                                         : DTYPE_FP32;
  ascend::CheckSparseLaunch(
      aclrtSetDevice(ctx.device_id), "set edge softmax device");
  const auto stream = runtime::getCurrentAscendStream();
  auto ptr = csr.indptr->ctx == ctx ? csr.indptr : csr.indptr.CopyTo(ctx);
  IdArray ids;
  if (CSRHasData(csr))
    ids = csr.data->ctx == ctx ? csr.data : csr.data.CopyTo(ctx);
  const auto cores = ascend::SparseBlockCount(ctx, csr.num_rows);
  // Use feature tiles when a row, its index range or the per-core row table
  // cannot fit in the vector kernel's 32-bit addressing and UB queues.
  const bool tiled =
      dtype == DTYPE_BF16 || dtype == DTYPE_FP64 || width > 64 ||
      input.NumElements() > std::numeric_limits<int32_t>::max() ||
      (csr.num_rows - 1) / cores >= 4096;
  auto device = runtime::DeviceAPI::Get(ctx);
  if (tiled) {
    const EdgeSoftmaxGeneralTiling t{
        csr.num_rows, width, ptr->dtype.bits, dtype, backward};
    const int64_t tiles = (width - 1) / kEdgeSoftmaxTile + 1;
    CHECK_LE(csr.num_rows, std::numeric_limits<int64_t>::max() / tiles);
    const auto blocks = ascend::SparseBlockCount(ctx, csr.num_rows * tiles);
    runtime::Workspace<void> desc(device, ctx, sizeof(t));
    ascend::CheckSparseLaunch(
        aclrtMemcpy(
            desc.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
        "copy edge softmax tiling");
    ascend::CheckSparseLaunch(
        aclrtlaunch_edge_softmax_general(
            blocks, stream, ascend::SparsePointer(ptr),
            ascend::SparsePointer(ids), ascend::SparsePointer(input),
            ascend::SparsePointer(grad), ascend::SparsePointer(output),
            desc.get()),
        "tiled edge softmax");
    ascend::CheckSparseLaunch(
        aclrtSynchronizeStream(stream), "synchronize edge softmax");
    return;
  }

  if (ptr->dtype.bits == 64) ptr = AsNumBits(ptr, 32);
  auto work_input = input, work_grad = grad, work_output = output;
  if (ids.defined()) {
    work_input = ascend::GatherIndexedRows(input, ids);
    if (backward) work_grad = ascend::GatherIndexedRows(grad, ids);
    std::vector<int64_t> shape(output->shape, output->shape + output->ndim);
    work_output = NDArray::Empty(shape, output->dtype, ctx);
  }
  EdgeSoftmaxTilingData t{};
  ComputeEdgeSoftmaxTiling(
      t, csr.num_rows, edges, width, backward ? MODE_BACKWARD : MODE_FORWARD,
      dtype, cores, 192 * 1024);
  runtime::Workspace<void> desc(device, ctx, sizeof(t));
  ascend::CheckSparseLaunch(
      aclrtMemcpy(
          desc.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
      "copy edge softmax tiling");
  void* src = ascend::SparsePointer(work_input);
  void* dst = ascend::SparsePointer(work_output);
  ascend::CheckSparseLaunch(
      aclrtlaunch_edge_softmax_kernel(
          t.blockDim, stream, backward ? nullptr : src,
          ascend::SparsePointer(ptr), backward ? src : dst,
          ascend::SparsePointer(work_grad), backward ? dst : nullptr,
          desc.get()),
      "edge softmax");
  ascend::CheckSparseLaunch(
      aclrtSynchronizeStream(stream), "synchronize edge softmax");
  if (ids.defined()) ascend::CopyIndexedRows(work_output, ids, output, true);
}
}  // namespace

template <int XPU, typename Id, typename Float>
void Edge_softmax_csr_forward(
    const std::string&, const BcastOff&, const CSRMatrix& csr, NDArray,
    NDArray feat, NDArray out) {
  EdgeSoftmaxAscend(csr, feat, {}, out, false);
}
template <int XPU, typename Id, typename Float>
void Edge_softmax_csr_backward(
    const std::string&, const BcastOff&, const CSRMatrix& csr, NDArray out,
    NDArray grad, NDArray result) {
  EdgeSoftmaxAscend(csr, out, grad, result, true);
}

#define EDGE_SOFTMAX(Id, Float)                                                \
  template void Edge_softmax_csr_forward<kDGLAscend, Id, Float>(               \
      const std::string&, const BcastOff&, const CSRMatrix&, NDArray, NDArray, \
      NDArray);                                                                \
  template void Edge_softmax_csr_backward<kDGLAscend, Id, Float>(              \
      const std::string&, const BcastOff&, const CSRMatrix&, NDArray, NDArray, \
      NDArray)
EDGE_SOFTMAX(int32_t, float);
EDGE_SOFTMAX(int64_t, float);
EDGE_SOFTMAX(int32_t, uint16_t);
EDGE_SOFTMAX(int64_t, uint16_t);
EDGE_SOFTMAX(int32_t, double);
EDGE_SOFTMAX(int64_t, double);
#undef EDGE_SOFTMAX

}  // namespace aten
}  // namespace dgl
#endif
