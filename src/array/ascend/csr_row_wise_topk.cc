/**
 * Copyright (c) 2024 by Contributors
 * @file csr_row_wise_topk.cc
 * @brief Native CSR row-wise top-k with signed integer and floating weights.
 */
#ifdef DGL_USE_ASCEND

#include "../array_op.h"
#include "csr_row_wise_topk_tiling.h"
#include "sparse_launch.h"

#include <limits>

extern "C" uint32_t aclrtlaunch_csr_row_wise_topk_int32(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, uint64_t, int64_t, int64_t, uint32_t, uint32_t);
extern "C" uint32_t aclrtlaunch_csr_row_wise_topk_int64(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, uint64_t, int64_t, int64_t, uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace impl {

template <DGLDeviceType XPU, typename IdType, typename DType>
COOMatrix CSRRowWiseTopk(
    CSRMatrix mat, IdArray rows, int64_t k, NDArray weight, bool ascending) {
  using namespace ascend;
  const auto ctx = mat.indptr->ctx;
  CHECK_SAME_CONTEXT(mat.indptr, rows);
  CHECK_SAME_CONTEXT(rows, weight);
  CHECK_GE(k, -1);
  CHECK_GE(weight->shape[0], mat.indices->shape[0]);
  CHECK(weight->dtype.lanes == 1 && (weight->dtype.bits == 32 || weight->dtype.bits == 64));
  CHECK(weight->dtype.code == kDGLInt || weight->dtype.code == kDGLFloat);
  const bool wide = weight->dtype.bits == 64;
  const auto kind = weight->dtype.code == kDGLFloat
                        ? (wide ? TopkWeight::Float64 : TopkWeight::Float32)
                        : (wide ? TopkWeight::Int64 : TopkWeight::Int32);
  auto empty = [&]() {
    auto ids = NewIdArray(0, ctx, sizeof(IdType) * 8);
    return COOMatrix(mat.num_rows, mat.num_cols, ids, ids, ids);
  };
  const int64_t n = rows->shape[0];
  if (!n || !k || !mat.indices->shape[0]) return empty();

  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "aclrtSetDevice");
  const auto stream = runtime::getCurrentAscendStream();
  const auto blocks = SparseBlockCount(ctx, n);
  auto info = NewIdArray(blocks * kTopkBlockWords, ctx, 64);
  const auto kernel = sizeof(IdType) == 4 ? aclrtlaunch_csr_row_wise_topk_int32
                                         : aclrtlaunch_csr_row_wise_topk_int64;
  auto launch = [&](IdArray rr, IdArray cc, IdArray ee, IdArray scratch) {
    CheckSparseLaunch(kernel(
        blocks, stream, SparsePointer(mat.indptr), SparsePointer(mat.indices),
        CSRHasData(mat) ? SparsePointer(mat.data) : nullptr, SparsePointer(rows),
        SparsePointer(weight), SparsePointer(rr), SparsePointer(cc), SparsePointer(ee),
        SparsePointer(scratch), SparsePointer(info), n, mat.num_rows, k,
        static_cast<uint32_t>(kind), ascending), "CSR row-wise topk");
    CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize CSR row-wise topk");
  };

  // Only per-core counts and maximum heap sizes cross the host boundary.
  launch({}, {}, {}, {});
  auto offsets = info.ToVector<int64_t>();
  int64_t total = 0, scratch_words = 0;
  const int64_t limit = std::numeric_limits<int64_t>::max();
  for (uint32_t b = 0; b < blocks; ++b) {
    const size_t i = b * kTopkBlockWords;
    const int64_t count = offsets[i], capacity = offsets[i + 1];
    CHECK_GE(count, 0);
    CHECK_LE(count, limit - total);
    offsets[i] = total;
    offsets[i + 1] = scratch_words;
    total += count;
    if (capacity > kTopkLocalEntries) {
      // Two words per entry, 512-byte aligned so cores never share a cache line.
      CHECK_LE(capacity, (limit - scratch_words - 63) / 2);
      scratch_words += ((2 * capacity + 63) / 64) * 64;
    }
  }
  if (!total) return empty();
  info = NDArray::FromVector(offsets, ctx);
  IdArray heap;
  if (scratch_words) heap = NewIdArray(scratch_words, ctx, 64);
  auto r = NewIdArray(total, ctx, sizeof(IdType) * 8);
  auto c = NewIdArray(total, ctx, sizeof(IdType) * 8);
  auto e = NewIdArray(total, ctx, sizeof(IdType) * 8);
  launch(r, c, e, heap);
  return COOMatrix(mat.num_rows, mat.num_cols, r, c, e);
}

template COOMatrix CSRRowWiseTopk<kDGLAscend, int32_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int64_t, float>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int32_t, double>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int64_t, double>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int32_t, int32_t>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int64_t, int32_t>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int32_t, int64_t>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);
template COOMatrix CSRRowWiseTopk<kDGLAscend, int64_t, int64_t>(
    CSRMatrix, IdArray, int64_t, NDArray, bool);

}  // namespace impl
}  // namespace aten
}  // namespace dgl

#endif  // DGL_USE_ASCEND
