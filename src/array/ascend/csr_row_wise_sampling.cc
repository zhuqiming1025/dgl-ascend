/**
 * Copyright (c) 2026 by Contributors
 * @brief Native weighted CSR sampling for ordinary, fused and tagged draws.
 */
#ifdef DGL_USE_ASCEND
#include <dgl/array.h>
#include <dgl/aten/array_ops.h>
#include <dgl/random.h>

#include <limits>

#include "../array_op.h"
#include "csr_row_wise_sampling_tiling.h"
#include "sparse_launch.h"
#include "special_sampling.h"

extern "C" uint32_t aclrtlaunch_csr_sample_weighted(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*, uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace ascend {
namespace {
SamplingDtype WeightType(DGLDataType dtype) {
  if (dtype.code == kDGLFloat && dtype.bits == 32)
    return SamplingDtype::Float32;
  if (dtype.code == kDGLFloat && dtype.bits == 64)
    return SamplingDtype::Float64;
  if (dtype.code == kDGLInt && dtype.bits == 8) return SamplingDtype::Int8;
  if (dtype.code == kDGLUInt && (dtype.bits == 8 || dtype.bits == 1))
    return SamplingDtype::Uint8;
  LOG(FATAL) << "Expected float32/64 probability or a byte mask, got " << dtype;
  return SamplingDtype::Float32;
}
}  // namespace

COOMatrix SampleWeighted(
    CSRMatrix mat, IdArray rows, int64_t fanout, NDArray weights, bool replace,
    IdArray tags, IdArray* row_offsets) {
  const auto ctx = rows->ctx;
  const auto bits = rows->dtype.bits;
  CHECK_EQ(mat.indptr->ctx, ctx);
  CHECK_EQ(mat.indptr->dtype, rows->dtype);
  CHECK_EQ(weights->ctx, ctx);
  CHECK_EQ(rows->ndim, 1);
  CHECK_EQ(weights->ndim, 1);
  CHECK_GE(fanout, -1);
  WeightedSamplingTiling t{};
  t.rows = rows->shape[0];
  t.graphRows = mat.num_rows;
  t.fanout = fanout;
  t.weights = weights->shape[0];
  t.dtype = WeightType(weights->dtype);
  t.replace = replace && fanout >= 0;
  CheckSparseLaunch(
      aclrtSetDevice(ctx.device_id), "set weighted sampling device");
  if (!t.rows || !mat.indices.NumElements() || !fanout || !t.weights) {
    if (row_offsets) *row_offsets = Full(0, t.rows + 1, bits, ctx);
    auto empty = NewIdArray(0, ctx, bits);
    return COOMatrix(mat.num_rows, mat.num_cols, empty, empty, empty);
  }
  t.seed = RandomEngine::ThreadLocal()->RandInt<uint64_t>(
      std::numeric_limits<uint64_t>::max());
  const auto stream = runtime::getCurrentAscendStream();
  const auto blocks = SparseBlockCount(ctx, t.rows);
  runtime::Workspace<WeightedSamplingTiling> tiling(
      runtime::DeviceAPI::Get(ctx), ctx, 1);
  CheckSparseLaunch(
      aclrtMemcpy(
          tiling.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
      "upload weighted sampling tiling");
  auto launch = [&](IdArray counts, IdArray sizes, IdArray scratch,
                    IdArray out_r, IdArray out_c, IdArray out_e, bool prepare) {
    CheckSparseLaunch(
        aclrtlaunch_csr_sample_weighted(
            blocks, stream, SparsePointer(mat.indptr),
            SparsePointer(mat.indices),
            CSRHasData(mat) ? SparsePointer(mat.data) : nullptr,
            SparsePointer(rows), SparsePointer(weights), SparsePointer(tags),
            SparsePointer(counts), SparsePointer(sizes), SparsePointer(scratch),
            SparsePointer(out_r), SparsePointer(out_c), SparsePointer(out_e),
            tiling.get(), bits, prepare),
        "weighted CSR sampling");
    CheckSparseLaunch(
        aclrtSynchronizeStream(stream), "synchronize weighted CSR sampling");
  };
  auto counts = NewIdArray(t.rows, ctx, 64);
  auto sizes = NewIdArray(blocks, ctx, 64);
  launch(counts, sizes, {}, {}, {}, {}, true);
  auto offsets = CumSum(counts, true);
  int64_t total = IndexSelect<int64_t>(offsets, t.rows);
  CHECK_GE(total, 0);
  if (bits == 32) CHECK_LE(total, std::numeric_limits<int32_t>::max());
  if (row_offsets) *row_offsets = AsNumBits(offsets, bits);
  auto out_r = NewIdArray(total, ctx, bits);
  auto out_c = NewIdArray(total, ctx, bits);
  auto out_e = NewIdArray(total, ctx, bits);
  if (total) {
    auto storage = CumSum(sizes, true);
    auto words = IndexSelect<int64_t>(storage, blocks);
    CHECK_GE(words, 0);
    auto scratch = NewIdArray(words, ctx, 64);
    launch(offsets, storage, scratch, out_r, out_c, out_e, false);
  }
  return COOMatrix(mat.num_rows, mat.num_cols, out_r, out_c, out_e);
}
}  // namespace ascend

namespace impl {
template <DGLDeviceType XPU, typename IdType, typename FloatType>
COOMatrix CSRRowWiseSampling(
    CSRMatrix mat, IdArray rows, int64_t num_samples, NDArray prob,
    bool replace) {
  return ascend::SampleWeighted(
      mat, rows, num_samples, prob, replace, {}, nullptr);
}

template <typename I, bool map_seeds>
std::pair<CSRMatrix, IdArray> WeightedSamplingFusedAscend(
    CSRMatrix mat, IdArray rows, IdArray seed_mapping,
    std::vector<I>* new_seeds, int64_t fanout, NDArray prob, bool replace) {
  const auto n = rows->shape[0];
  const auto ctx = rows->ctx;
  CHECK_EQ(ctx, mat.indptr->ctx);
  IdArray ptr;
  auto picked =
      ascend::SampleWeighted(mat, rows, fanout, prob, replace, {}, &ptr);
  CSRMatrix block(n, picked.col->shape[0], ptr, picked.col, picked.data);
  if (map_seeds) {
    CHECK_EQ(seed_mapping->ctx, ctx);
    CHECK_EQ(seed_mapping->dtype, rows->dtype);
    aten::Scatter_(
        rows, aten::Range(0, n, rows->dtype.bits, ctx), seed_mapping);
    if (new_seeds) *new_seeds = rows.ToVector<I>();
  }
  return {block, aten::CSRToCOO(block, false).row};
}

#define FUSED(I, MAP)                                                         \
  template std::pair<CSRMatrix, IdArray> WeightedSamplingFusedAscend<I, MAP>( \
      CSRMatrix, IdArray, IdArray, std::vector<I>*, int64_t, NDArray, bool)
FUSED(int32_t, true);
FUSED(int32_t, false);
FUSED(int64_t, true);
FUSED(int64_t, false);
#undef FUSED

template COOMatrix CSRRowWiseSampling<kDGLAscend, int32_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLAscend, int64_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
