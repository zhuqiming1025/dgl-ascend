/**
 * Copyright (c) 2024 by Contributors
 * @brief Ascend host launcher for tag-bucketed biased CSR row-wise sampling.
 */
#ifdef DGL_USE_ASCEND
#include <dgl/array.h>
#include <dgl/aten/array_ops.h>
#include <dgl/random.h>

#include <limits>

#include "../array_op.h"
#include "csr_row_wise_sampling_biased_tiling.h"
#include "sparse_launch.h"
#include "special_sampling.h"

extern "C" uint32_t aclrtlaunch_csr_sample_biased(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace impl {
template <DGLDeviceType XPU, typename IdType, typename FloatType>
COOMatrix CSRRowWiseSamplingBiased(
    CSRMatrix mat, IdArray rows, int64_t fanout, NDArray tags, FloatArray bias,
    bool replace) {
  using ascend::CheckSparseLaunch;
  using ascend::SparsePointer;
  const auto ctx = mat.indptr->ctx;
  const auto bits = mat.indptr->dtype.bits;
  CHECK_EQ(rows->ctx, ctx);
  CHECK_EQ(tags->ctx, ctx);
  CHECK_EQ(rows->dtype, mat.indptr->dtype);
  CHECK_EQ(tags->dtype, rows->dtype);
  CHECK_EQ(bias->ndim, 1);
  CHECK_EQ(tags->ndim, 2);
  CHECK_EQ(rows->ndim, 1);
  CHECK_EQ(tags->shape[0], mat.num_rows);
  CHECK_EQ(tags->shape[1], bias->shape[0] + 1);
  CHECK(
      bias->dtype.code == kDGLFloat &&
      (bias->dtype.bits == 32 || bias->dtype.bits == 64));
  CHECK_GE(fanout, -1);
  if (bias->ctx != ctx) bias = bias.CopyTo(ctx);
  const auto nrows = rows->shape[0];
  const auto ntags = bias->shape[0];
  // Small FP32 tables fit in UB. With replacement the per-tag CDF is
  // constant for the entire row, independent of its degree or fanout.
  // The general tree handles all other cases directly in their input dtype.
  const int64_t limit = std::numeric_limits<int32_t>::max();
  if (!replace || fanout < 0 || ntags > kMaxTagCount ||
      bias->dtype.bits == 64 || mat.indices->shape[0] > limit ||
      (nrows && fanout > limit / nrows))
    return ascend::SampleWeighted(
        mat, rows, fanout, bias, replace, tags, nullptr);

  CheckSparseLaunch(
      aclrtSetDevice(ctx.device_id), "set biased sampling device");
  if (!nrows || !ntags || !fanout || !mat.indices.NumElements()) {
    auto empty = NewIdArray(0, ctx, bits);
    return COOMatrix(mat.num_rows, mat.num_cols, empty, empty, empty);
  }
  const auto blocks = ascend::SparseBlockCount(ctx, nrows);
  const auto stream = runtime::getCurrentAscendStream();
  CsrRowWiseSamplingBiasedTiling t{
      nrows, mat.num_rows, static_cast<uint32_t>(ntags),
      static_cast<uint32_t>(fanout),
      RandomEngine::ThreadLocal()->RandInt<uint32_t>(
          std::numeric_limits<uint32_t>::max())};
  runtime::Workspace<CsrRowWiseSamplingBiasedTiling> tiling(
      runtime::DeviceAPI::Get(ctx), ctx, 1);
  CheckSparseLaunch(
      aclrtMemcpy(
          tiling.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
      "upload biased sampling tiling");
  auto launch = [&](IdArray offsets, IdArray out_r, IdArray out_c,
                    IdArray out_e, bool prepare) {
    CheckSparseLaunch(
        aclrtlaunch_csr_sample_biased(
            blocks, stream, SparsePointer(mat.indptr),
            SparsePointer(mat.indices),
            CSRHasData(mat) ? SparsePointer(mat.data) : nullptr,
            SparsePointer(rows), SparsePointer(tags), SparsePointer(bias),
            SparsePointer(offsets), SparsePointer(out_r), SparsePointer(out_c),
            SparsePointer(out_e), tiling.get(), bits, prepare),
        "biased CSR sampling");
    CheckSparseLaunch(
        aclrtSynchronizeStream(stream), "synchronize biased CSR sampling");
  };
  auto counts = NewIdArray(nrows, ctx, 32);
  launch(counts, {}, {}, {}, true);
  auto offsets = aten::CumSum(counts, true);
  int64_t total = aten::IndexSelect<int32_t>(offsets, nrows);
  auto out_r = NewIdArray(total, ctx, bits);
  auto out_c = NewIdArray(total, ctx, bits);
  auto out_e = NewIdArray(total, ctx, bits);
  if (total) launch(offsets, out_r, out_c, out_e, false);
  return COOMatrix(mat.num_rows, mat.num_cols, out_r, out_c, out_e);
}

template COOMatrix CSRRowWiseSamplingBiased<kDGLAscend, int32_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, FloatArray, bool);
template COOMatrix CSRRowWiseSamplingBiased<kDGLAscend, int64_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, FloatArray, bool);
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
