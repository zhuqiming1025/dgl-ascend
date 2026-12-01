#ifdef DGL_USE_ASCEND
#include "labor_sampling.h"

#include <dgl/random.h>
#include <cmath>
#include <limits>

#include "labor_sampling_tiling.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_labor_sampling(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*, void*);

namespace dgl {
namespace aten {
namespace ascend {

std::pair<COOMatrix, FloatArray> LaborSampling(
    CSRMatrix mat, IdArray rows, int64_t fanout, FloatArray prob, int iterations,
    IdArray seed, float seed2_contribution, IdArray nids) {
  const auto ctx = mat.indptr->ctx;
  CHECK_SAME_CONTEXT(mat.indptr, rows);
  CHECK_SAME_DTYPE(mat.indptr, rows);
  CHECK_NDIM(rows, 1, "rows");
  CHECK(rows->dtype.code == kDGLInt && (rows->dtype.bits == 32 || rows->dtype.bits == 64));
  const bool weighted = prob.defined() && !IsNullArray(prob);
  const bool with_importance = weighted || iterations != 0;
  auto dtype = weighted ? prob->dtype : DGLDataTypeTraits<float>::dtype;
  if (weighted) {
    CHECK_SAME_CONTEXT(rows, prob);
    CHECK_NDIM(prob, 1, "prob");
    CHECK(dtype.code == kDGLFloat && (dtype.bits == 32 || dtype.bits == 64));
  }
  if (nids.defined() && !IsNullArray(nids)) {
    CHECK_SAME_CONTEXT(rows, nids);
    CHECK_SAME_DTYPE(rows, nids);
    CHECK_EQ(nids->shape[0], mat.num_cols);
  } else {
    nids = {};
  }

  LaborTiling t{};
  t.rows = rows->shape[0];
  t.numRows = mat.num_rows;
  t.nnz = mat.indices->shape[0];
  t.columns = mat.num_cols;
  t.fanout = fanout < 0 ? t.nnz : fanout;
  t.iterations = iterations < 0 ? -1 : static_cast<int64_t>(iterations) + weighted;
  t.idBytes = rows->dtype.bits / 8;
  t.probBytes = dtype.bits / 8;
  t.probLength = weighted ? prob->shape[0] : 0;

  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  auto stream = runtime::getCurrentAscendStream();
  if (seed.defined() && !IsNullArray(seed)) {
    CHECK_NDIM(seed, 1, "random_seed");
    CHECK(seed->dtype == DGLDataTypeTraits<int64_t>::dtype);
    CHECK_LE(seed->shape[0], 2);
    t.seeds[0] = IndexSelect<int64_t>(seed, 0);
    t.seeds[1] = IndexSelect<int64_t>(seed, seed->shape[0] - 1);
  } else {
    t.seeds[0] = t.seeds[1] = RandomEngine::ThreadLocal()->RandInt(1000000000);
  }
  const double theta = std::acos(-1.0) * seed2_contribution / 2;
  t.seedWeights[0] = std::cos(theta);
  t.seedWeights[1] = std::sin(theta);
  auto count = NewIdArray(1, ctx, 64);
  runtime::Workspace<void> tiling(runtime::DeviceAPI::Get(ctx), ctx, sizeof(t));
  CheckSparseLaunch(aclrtMemcpy(tiling.get(), sizeof(t), &t, sizeof(t),
                                ACL_MEMCPY_HOST_TO_DEVICE), "LABOR tiling");
  auto launch = [&](NDArray row_state, NDArray col_state, IdArray out_r, IdArray out_c,
                    IdArray out_e, FloatArray out_w) {
    CheckSparseLaunch(aclrtlaunch_labor_sampling(
        1, stream, SparsePointer(mat.indptr), SparsePointer(mat.indices),
        CSRHasData(mat) ? SparsePointer(mat.data) : nullptr, SparsePointer(rows),
        weighted ? SparsePointer(prob) : nullptr, SparsePointer(nids), SparsePointer(row_state),
        SparsePointer(col_state), SparsePointer(out_r), SparsePointer(out_c),
        SparsePointer(out_e), SparsePointer(out_w), SparsePointer(count), tiling.get()),
        "LABOR launch");
    CheckSparseLaunch(aclrtSynchronizeStream(stream), "LABOR synchronize");
    int64_t n;
    CheckSparseLaunch(aclrtMemcpy(&n, sizeof(n), SparsePointer(count), sizeof(n),
                                  ACL_MEMCPY_DEVICE_TO_HOST), "LABOR output size");
    CHECK_GE(n, 0) << "Invalid LABOR row, column, edge ID or probability";
    return n;
  };
  const int64_t capacity = t.rows && t.nnz && t.fanout ? launch({}, {}, {}, {}, {}, {}) : 0;
  auto out_r = NewIdArray(capacity, ctx, rows->dtype.bits);
  auto out_c = NewIdArray(capacity, ctx, rows->dtype.bits);
  auto out_e = NewIdArray(capacity, ctx, rows->dtype.bits);
  auto out_w = with_importance ? NDArray::Empty({capacity}, dtype, ctx) : NullArray();
  int64_t size = 0;
  if (capacity) {
    auto row_state = NDArray::Empty({4, t.rows}, dtype, ctx);
    NDArray col_state;
    if (iterations != 0) col_state = NDArray::Empty({2, t.columns}, dtype, ctx);
    size = launch(row_state, col_state, out_r, out_c, out_e, with_importance ? out_w : NDArray());
  }
  return {
      COOMatrix(mat.num_rows, mat.num_cols, out_r.CreateView({size}, rows->dtype),
                out_c.CreateView({size}, rows->dtype), out_e.CreateView({size}, rows->dtype)),
      with_importance ? out_w.CreateView({size}, dtype) : out_w};
}

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
