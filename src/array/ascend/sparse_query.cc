#ifdef DGL_USE_ASCEND
#include "sparse_structure.h"

#include <limits>

#include "sparse_launch.h"
#include "sparse_structure_tiling.h"

#define DECLARE_SPARSE_QUERY(name)                                               \
  extern "C" uint32_t name(uint32_t, aclrtStream, void*, void*, void*, void*,    \
                           void*, void*, void*, void*, void*, void*, void*)
DECLARE_SPARSE_QUERY(aclrtlaunch_sparse_query_i32);
DECLARE_SPARSE_QUERY(aclrtlaunch_sparse_query_i64);
#undef DECLARE_SPARSE_QUERY

namespace dgl {
namespace aten {
namespace ascend {
namespace {

std::vector<IdArray> Query(
    CSRMatrix csr, IdArray rows, IdArray cols, SparseQuery operation,
    bool backtracking = false) {
  CHECK_SAME_CONTEXT(csr.indices, rows);
  CHECK_SAME_CONTEXT(rows, cols);
  CHECK_SAME_DTYPE(csr.indices, rows);
  CHECK_SAME_DTYPE(rows, cols);
  const int64_t nr = rows.NumElements(), nc = cols.NumElements();
  CHECK(nr == nc || nr == 1 || nc == 1) << "Incompatible row and column lengths";
  const int64_t n = (nr && nc) ? std::max(nr, nc) : 0;
  const bool list = operation == SparseQuery::Matches || operation == SparseQuery::Successors;
  const auto ctx = rows->ctx;
  const auto bits = rows->dtype.bits;
  const size_t columns = operation == SparseQuery::Successors ? 2 : 3;
  std::vector<IdArray> result(list ? columns : 1);
  if (!n) {
    for (auto& out : result) out = NewIdArray(0, ctx, bits);
    return result;
  }

  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  const auto blocks = SparseBlockCount(ctx, n);
  auto stream = runtime::getCurrentAscendStream();
  auto* api = runtime::DeviceAPI::Get(ctx);
  SparseQueryTiling tiling{n, csr.num_rows, csr.num_cols, nr == 1 ? 0u : 1u,
                           nc == 1 ? 0u : 1u, operation, backtracking ? 1u : 0u};
  runtime::Workspace<void> control(api, ctx, sizeof(tiling));
  CheckSparseLaunch(aclrtMemcpy(control.get(), sizeof(tiling), &tiling,
      sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE), "copy query tiling");
  const auto kernel = bits == 32 ? aclrtlaunch_sparse_query_i32 : aclrtlaunch_sparse_query_i64;
  auto launch = [&](void* offsets, void* counts, NDArray r, NDArray c, NDArray d) {
    CheckSparseLaunch(kernel(blocks, stream, SparsePointer(csr.indptr),
        SparsePointer(csr.indices), CSRHasData(csr) ? SparsePointer(csr.data) : nullptr,
        SparsePointer(rows), SparsePointer(cols), offsets, counts, SparsePointer(r),
        SparsePointer(c), SparsePointer(d), control.get()), "sparse query");
    CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize sparse query");
  };

  // Each core writes its count or validation status into an aligned GM slot.
  IdArray counts;
  if (list || operation == SparseQuery::Exists || operation == SparseQuery::FirstCSR)
    counts = NewIdArray(blocks * 4, ctx, 64);
  if (!list) result[0] = NewIdArray(n, ctx, bits);
  launch(nullptr, SparsePointer(counts), {}, {}, list ? NDArray() : result[0]);
  if (!counts.defined()) return result;
  const auto host_counts = counts.ToVector<int64_t>();
  std::vector<int64_t> offsets(blocks + 1);
  for (uint32_t block = 0; block < blocks; ++block) {
    const auto count = host_counts[4 * block];
    CHECK_GE(count, 0) << "Invalid sparse matrix coordinate";
    CHECK_LE(count, std::numeric_limits<int64_t>::max() - offsets[block]);
    offsets[block + 1] = offsets[block] + count;
  }
  if (!list) return result;
  for (auto& out : result) out = NewIdArray(offsets.back(), ctx, bits);
  if (offsets.back()) {
    auto device_offsets = NDArray::FromVector(offsets, ctx);
    launch(SparsePointer(device_offsets), nullptr, result[0], result[1],
           operation == SparseQuery::Matches ? result[2] : NDArray());
  }
  return result;
}

}  // namespace

IdArray IsNonZero(CSRMatrix csr, IdArray rows, IdArray cols) {
  return Query(csr, rows, cols, SparseQuery::Exists).front();
}

bool IsNonZero(CSRMatrix csr, int64_t row, int64_t col) {
  CHECK(row >= 0 && row < csr.num_rows && col >= 0 && col < csr.num_cols);
  const auto ctx = csr.indices->ctx;
  const auto bits = csr.indices->dtype.bits;
  auto result = IsNonZero(csr, Full(row, 1, bits, ctx), Full(col, 1, bits, ctx));
  return IndexSelect<int64_t>(result, 0) != 0;
}

IdArray GetData(CSRMatrix csr, IdArray rows, IdArray cols) {
  return Query(csr.CopyTo(rows->ctx), rows, cols, SparseQuery::FirstCSR).front();
}

IdArray GetData(COOMatrix coo, IdArray rows, IdArray cols) {
  const auto ctx = coo.row->ctx;
  const auto out_ctx = rows->ctx;
  if (rows->ctx != ctx) rows = rows.CopyTo(ctx);
  if (cols->ctx != ctx) cols = cols.CopyTo(ctx);
  auto result = Query(COOToCSR(coo), rows, cols, SparseQuery::First).front();
  return out_ctx == ctx ? result : result.CopyTo(out_ctx);
}

std::vector<IdArray> GetDataAndIndices(CSRMatrix csr, IdArray rows, IdArray cols) {
  return Query(csr, rows, cols, SparseQuery::Matches);
}

COOMatrix LineGraph(COOMatrix coo, bool backtracking) {
  const int64_t n = coo.row.NumElements();
  auto data = coo.data;
  coo.data = NullArray();
  // The CSR permutation gives original edge positions. These identify the
  // edge itself even when the original COO has nonconsecutive data values.
  auto pairs = Query(COOToCSR(coo), coo.col, coo.row, SparseQuery::Successors, backtracking);
  if (!IsNullArray(data) && pairs[0].NumElements()) {
    pairs[0] = IndexSelect(data, pairs[0]);
    pairs[1] = IndexSelect(data, pairs[1]);
  }
  return COOMatrix(n, n, pairs[0], pairs[1]);
}

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
