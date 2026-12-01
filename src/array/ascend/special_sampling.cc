#ifdef DGL_USE_ASCEND
#include "special_sampling.h"

#include <acl/acl.h>
#include <dgl/random.h>

#include <algorithm>
#include <limits>

#include "sparse_launch.h"
#include "sparse_structure.h"

extern "C" uint32_t aclrtlaunch_global_negative(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    uint32_t);
extern "C" uint32_t aclrtlaunch_filter_etype(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, int64_t,
    int64_t, int64_t, uint32_t);

namespace dgl {
namespace aten {
namespace ascend {
std::pair<IdArray, IdArray> NegativeSampling(
    const CSRMatrix& mat, int64_t requested, int trials, bool exclude_self,
    bool replace, double redundancy) {
  const auto ctx = mat.indptr->ctx;
  const auto bits = mat.indptr->dtype.bits;
  if (!mat.num_rows || !mat.num_cols) {
    auto empty = NewIdArray(0, ctx, bits);
    return {empty, empty};
  }
  const double attempts = requested * (1. + redundancy);
  CHECK_GE(attempts, 0.);
  CHECK_LT(attempts, static_cast<double>(std::numeric_limits<int64_t>::max()));
  int64_t capacity = 0;
  if (!replace) {
    CHECK_LE(requested, int64_t{1} << 60);
    capacity = 1;
    while (capacity < 2 * requested) capacity *= 2;
  }
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  auto stream = runtime::getCurrentAscendStream();
  auto row = NewIdArray(requested, ctx, bits);
  auto col = NewIdArray(requested, ctx, bits);
  auto slots = NewIdArray(capacity, ctx);
  if (capacity) CheckSparseLaunch(aclrtMemsetAsync(
      slots->data, slots.GetSize(), 0xff, slots.GetSize(), stream), "negative sampling hash table");
  auto count = NewIdArray(1, ctx);
  auto config = VecToIdArray(
      std::vector<int64_t>{
          mat.num_rows, mat.num_cols, requested, static_cast<int64_t>(attempts),
          trials, capacity, exclude_self,
          RandomEngine::ThreadLocal()->RandInt(1000000000)},
      64, ctx);
  CHECK_EQ(
      aclrtlaunch_global_negative(
          1, stream, SparsePointer(mat.indptr), SparsePointer(mat.indices),
          row->data, col->data, slots->data, count->data, config->data, bits),
      ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  const auto n = IndexSelect<int64_t>(count, 0);
  return {row.CreateView({n}, row->dtype), col.CreateView({n}, col->dtype)};
}

COOMatrix SamplePerEtype(
    CSRMatrix mat, IdArray rows, const std::vector<int64_t>& offsets,
    const std::vector<int64_t>& fanouts, const std::vector<NDArray>& probs,
    bool replace) {
  const auto ctx = mat.indptr->ctx;
  CHECK_EQ(rows->ctx, ctx);
  CHECK_EQ(rows->dtype, mat.indptr->dtype);
  CHECK(!fanouts.empty());
  CHECK(
      offsets.size() == fanouts.size() || offsets.size() == fanouts.size() + 1);
  CHECK_EQ(offsets.front(), 0);
  const bool uniform = std::all_of(probs.begin(), probs.end(), IsNullArray);
  CHECK(uniform || fanouts.size() == probs.size());
  const auto bits = mat.indptr->dtype.bits;
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  auto stream = runtime::getCurrentAscendStream();
  const int64_t nnz = mat.indices->shape[0];
  auto ptr = NewIdArray(mat.num_rows + 1, ctx, bits);
  auto cols = NewIdArray(nnz, ctx, bits);
  auto ids = NewIdArray(nnz, ctx, bits);
  std::vector<IdArray> out_r, out_c, out_e;
  for (size_t t = 0; t < fanouts.size(); ++t) {
    const int64_t lo = offsets[t];
    const int64_t hi = t + 1 < offsets.size() ? offsets[t + 1] : nnz;
    CHECK_GE(hi, lo);
    CHECK_GE(fanouts[t], -1);
    if (!uniform && !IsNullArray(probs[t])) {
      CHECK_EQ(probs[t]->ctx, ctx);
      CHECK_GE(probs[t].NumElements(), hi - lo);
    }
    if (!fanouts[t] || lo == hi || !nnz) continue;
    CHECK_EQ(
        aclrtlaunch_filter_etype(
            1, stream, SparsePointer(mat.indptr), SparsePointer(mat.indices),
            CSRHasData(mat) ? SparsePointer(mat.data) : nullptr, ptr->data,
            cols->data, ids->data, mat.num_rows, lo, hi, bits),
        ACL_SUCCESS);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    const int64_t n = IndexSelect<int64_t>(ptr, mat.num_rows);
    if (!n) continue;
    CSRMatrix typed(
        mat.num_rows, mat.num_cols, ptr, cols.CreateView({n}, cols->dtype),
        ids.CreateView({n}, ids->dtype), mat.sorted);
    auto picked = CSRRowWiseSampling(
        typed, rows, fanouts[t], uniform ? NullArray() : probs[t], replace);
    if (!picked.row->shape[0]) continue;
    out_r.push_back(picked.row);
    out_c.push_back(picked.col);
    out_e.push_back(OffsetIds(picked.data, lo));
  }
  if (out_r.empty()) {
    auto empty = NewIdArray(0, ctx, bits);
    return COOMatrix(mat.num_rows, mat.num_cols, empty, empty, empty);
  }
  auto join = [](const std::vector<IdArray>& parts) {
    return parts.size() == 1 ? parts[0] : Concat(parts);
  };
  return COOMatrix(
      mat.num_rows, mat.num_cols, join(out_r), join(out_c), join(out_e));
}
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
