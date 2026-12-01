#ifdef DGL_USE_ASCEND
#include "sparse_structure.h"

#include <limits>

#include "sparse_launch.h"
#include "sparse_structure_tiling.h"

extern "C" uint32_t aclrtlaunch_sparse_transform_i32(
    uint32_t, aclrtStream, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_sparse_transform_i64(
    uint32_t, aclrtStream, void*, void*, void*, void*);

namespace dgl {
namespace aten {
namespace ascend {
namespace {

IdArray Transform(
    SparseTransform operation, IdArray first, IdArray second = {},
    int64_t argument = 0, int64_t length = -1) {
  if (length == -1) length = first.NumElements();
  const auto ctx = first->ctx;
  const auto bits = first->dtype.bits;
  auto out = NewIdArray(length, ctx, bits);
  if (!length) return out;
  if (second.defined()) {
    CHECK_SAME_DTYPE(first, second);
    CHECK_SAME_CONTEXT(first, second);
  }
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  const SparseTransformTiling tiling{length, argument, operation};
  runtime::Workspace<void> control(runtime::DeviceAPI::Get(ctx), ctx, sizeof(tiling));
  CheckSparseLaunch(aclrtMemcpy(control.get(), sizeof(tiling), &tiling,
      sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE), "copy sparse transform tiling");
  auto stream = runtime::getCurrentAscendStream();
  auto launch = bits == 32 ? aclrtlaunch_sparse_transform_i32 : aclrtlaunch_sparse_transform_i64;
  CheckSparseLaunch(launch(SparseBlockCount(ctx, length), stream, SparsePointer(first),
      SparsePointer(second), SparsePointer(out), control.get()), "sparse transform");
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize sparse transform");
  return out;
}

IdArray EdgeIds(const COOMatrix& coo) {
  return COOHasData(coo) ? coo.data :
      Range(0, coo.row.NumElements(), coo.row->dtype.bits, coo.row->ctx);
}

// A stable sort of the secondary key followed by a stable sort of the
// primary key avoids encoding a (row, column) pair in a fixed-width integer.
IdArray RowPermutation(IdArray rows, IdArray secondary) {
  if (!secondary.defined()) return Sort(rows).second;
  auto by_key = Sort(secondary).second;
  auto by_row = Sort(IndexSelect(rows, by_key)).second;
  return IndexSelect(by_key, by_row);
}

IdArray GroupStarts(const COOMatrix& sorted) {
  return AsNumBits(
      NonZero(Transform(SparseTransform::GroupStart, sorted.row, sorted.col)),
      sorted.row->dtype.bits);
}

}  // namespace

IdArray SetMembershipMask(IdArray sorted_set, IdArray queries, bool include) {
  return Transform(include ? SparseTransform::Member : SparseTransform::KeepEntry,
                   queries, sorted_set, sorted_set.NumElements());
}

IdArray OffsetIds(IdArray array, int64_t offset) {
  return offset ? Transform(SparseTransform::Offset, array, {}, offset) : array;
}

IdArray MapSortedIds(const std::pair<IdArray, IdArray>& sorted, IdArray queries) {
  auto positions = Transform(SparseTransform::Lookup, queries, sorted.first,
                             sorted.first.NumElements());
  // IndexSelect checks for missing endpoints and returns their original local IDs.
  return AsNumBits(IndexSelect(sorted.second, positions), queries->dtype.bits);
}

std::pair<bool, bool> IsSorted(COOMatrix coo) {
  if (coo.row.NumElements() < 2) return {true, true};
  if (NonZero(Transform(SparseTransform::RowDescent, coo.row)).NumElements())
    return {false, false};
  return {true, !NonZero(Transform(
      SparseTransform::ColumnDescent, coo.row, coo.col)).NumElements()};
}

void SortCOO(COOMatrix* coo, bool sort_column) {
  if (!coo->row.NumElements()) {
    coo->row_sorted = true;
    coo->col_sorted = true;
    return;
  }
  auto order = RowPermutation(coo->row, sort_column ? coo->col : IdArray());
  *coo = COOMatrix(coo->num_rows, coo->num_cols, IndexSelect(coo->row, order),
                   IndexSelect(coo->col, order), IndexSelect(EdgeIds(*coo), order),
                   true, sort_column);
}

void SortCSR(CSRMatrix* csr) {
  auto coo = CSRToCOO(*csr, false);
  if (IsSorted(coo).second) {
    csr->sorted = true;
    return;
  }
  SortCOO(&coo, true);
  csr->indices = coo.col;
  csr->data = coo.data;
  csr->sorted = true;
}

bool HasDuplicate(COOMatrix coo) {
  if (coo.row.NumElements() < 2) return false;
  const auto starts = GroupStarts(COOSort(coo, true));
  return starts.NumElements() != coo.row.NumElements();
}

std::pair<CSRMatrix, IdArray> SortByTag(CSRMatrix csr, IdArray tag, int64_t num_tags) {
  CHECK_GE(num_tags, 0);
  CHECK_LT(num_tags, std::numeric_limits<int64_t>::max());
  CHECK_LE(csr.num_rows, std::numeric_limits<int64_t>::max() / (num_tags + 1));
  const int64_t length = csr.num_rows * (num_tags + 1);
  const std::vector<int64_t> shape{csr.num_rows, num_tags + 1};
  if (!csr.indices.NumElements()) {
    auto zeros = Full(0, length, csr.indices->dtype.bits, csr.indices->ctx);
    return {csr, zeros.CreateView(shape, zeros->dtype)};
  }
  auto coo = CSRToCOO(csr, false);
  auto ids = EdgeIds(coo);
  auto tags = IndexSelect(tag, ids);
  // Check before casting tag values to the (possibly narrower) graph ID type.
  auto sorted = Sort(tags);
  CHECK_GE(IndexSelect<int64_t>(sorted.first, 0), 0);
  CHECK_LT(IndexSelect<int64_t>(sorted.first, tags.NumElements() - 1), num_tags);
  auto rows_by_tag = IndexSelect(coo.row, sorted.second);
  auto row_order = Sort(rows_by_tag).second;
  auto perm = IndexSelect(sorted.second, row_order);
  auto sorted_tags = AsNumBits(IndexSelect(sorted.first, row_order), csr.indices->dtype.bits);
  auto flat = Transform(SparseTransform::TagOffset, csr.indptr, sorted_tags,
                        num_tags, length);
  auto matrix = CSRMatrix(csr.num_rows, csr.num_cols, csr.indptr.Clone(),
      IndexSelect(csr.indices, perm), IndexSelect(ids, perm), false);
  return {matrix, flat.CreateView(shape, flat->dtype)};
}

COOMatrix Reorder(COOMatrix coo, IdArray rows, IdArray cols) {
  CHECK_EQ(rows.NumElements(), coo.num_rows);
  CHECK_EQ(cols.NumElements(), coo.num_cols);
  CHECK_SAME_CONTEXT(coo.row, rows);
  CHECK_SAME_CONTEXT(coo.col, cols);
  CHECK_SAME_DTYPE(coo.row, rows);
  CHECK_SAME_DTYPE(coo.col, cols);
  if (!coo.row.NumElements()) return coo;
  return COOMatrix(coo.num_rows, coo.num_cols, IndexSelect(rows, coo.row),
                   IndexSelect(cols, coo.col), coo.data);
}

COOMatrix Remove(COOMatrix coo, IdArray entries) {
  CHECK_SAME_CONTEXT(coo.row, entries);
  CHECK_SAME_DTYPE(coo.row, entries);
  if (!entries.NumElements() || !coo.row.NumElements()) return coo;
  auto ids = EdgeIds(coo);
  auto sorted = Sort(entries).first;
  auto keep = NonZero(SetMembershipMask(sorted, ids, false));
  return COOMatrix(coo.num_rows, coo.num_cols, IndexSelect(coo.row, keep),
                   IndexSelect(coo.col, keep), IndexSelect(ids, keep),
                   coo.row_sorted, coo.col_sorted);
}

std::pair<COOMatrix, IdArray> Coalesce(COOMatrix coo) {
  auto sorted = COOSort(coo, true);
  auto starts = GroupStarts(sorted);
  auto count = Transform(SparseTransform::RunLength, starts, {}, sorted.row.NumElements());
  auto unique = COOMatrix(coo.num_rows, coo.num_cols, IndexSelect(sorted.row, starts),
                          IndexSelect(sorted.col, starts), NullArray(), true, true);
  return {unique, count};
}

std::tuple<CSRMatrix, IdArray, IdArray> ToSimple(CSRMatrix csr) {
  auto coo = COOToSimple(CSRToCOO(csr, false));
  auto simple = COOToCSR(std::get<0>(coo));
  simple.data = NullArray();
  simple.sorted = true;
  return {simple, std::get<1>(coo), std::get<2>(coo)};
}

COOMatrix ToOrderedCOO(CSRMatrix csr) {
  auto coo = CSRToCOO(csr, false);
  if (!CSRHasData(csr)) return coo;
  return COOMatrix(csr.num_rows, csr.num_cols, Scatter(coo.row, csr.data),
                   Scatter(coo.col, csr.data));
}

CSRMatrix UnionCSR(const std::vector<CSRMatrix>& csrs) {
  std::vector<IdArray> rows, cols, ids;
  bool sorted = true;
  int64_t offset = 0;
  for (const auto& csr : csrs) {
    auto coo = CSRToCOO(csr, false);
    rows.push_back(coo.row);
    cols.push_back(coo.col);
    ids.push_back(OffsetIds(EdgeIds(coo), offset));
    offset += coo.row.NumElements();
    sorted &= csr.sorted;
  }
  auto combined = COOMatrix(csrs[0].num_rows, csrs[0].num_cols, Concat(rows),
                            Concat(cols), Concat(ids));
  if (sorted) SortCOO(&combined, true);
  return COOToCSR(combined);
}

COOMatrix DisjointUnion(const std::vector<COOMatrix>& coos) {
  const bool has_data = std::any_of(coos.begin(), coos.end(), COOHasData);
  std::vector<IdArray> rows, cols, ids;
  int64_t nr = 0, nc = 0, nnz = 0;
  bool row_sorted = true, col_sorted = true;
  for (const auto& coo : coos) {
    CHECK_SAME_CONTEXT(coos[0].row, coo.row);
    CHECK_SAME_DTYPE(coos[0].row, coo.row);
    rows.push_back(OffsetIds(coo.row, nr));
    cols.push_back(OffsetIds(coo.col, nc));
    if (has_data) ids.push_back(OffsetIds(EdgeIds(coo), nnz));
    nr += coo.num_rows;
    nc += coo.num_cols;
    nnz += coo.row.NumElements();
    row_sorted &= coo.row_sorted;
    col_sorted &= coo.col_sorted;
  }
  return COOMatrix(nr, nc, Concat(rows), Concat(cols), has_data ? Concat(ids) : NullArray(),
                   row_sorted, col_sorted);
}

// PinSAGE ranks visits separately for each seed (a fixed-length block of
// samples). A stable sort on each key preserves the CPU tie-break on node ID.
std::tuple<IdArray, IdArray, IdArray> SelectPinSageNeighbors(
    IdArray src, IdArray dst, int64_t samples, int64_t k) {
  CHECK_SAME_CONTEXT(src, dst);
  CHECK_SAME_DTYPE(src, dst);
  const auto bits = src->dtype.bits;
  const auto ctx = src->ctx;
  if (!src.NumElements() || !k) {
    return {NewIdArray(0, ctx, bits), NewIdArray(0, ctx, bits), NewIdArray(0, ctx, bits)};
  }
  auto valid = NonZero(NE(src, -1));
  auto candidates = IndexSelect(src, valid);
  auto groups = Div(valid, samples);
  auto by_node = Sort(Neg(candidates)).second;
  const auto grouped = Sort(IndexSelect(groups, by_node));
  candidates = IndexSelect(IndexSelect(candidates, by_node), grouped.second);
  groups = grouped.first;
  auto starts = NonZero(Transform(SparseTransform::GroupStart, groups, AsNumBits(candidates, 64)));
  auto counts = Transform(SparseTransform::RunLength, starts, {}, valid.NumElements());
  groups = IndexSelect(groups, starts);
  candidates = IndexSelect(candidates, starts);

  auto by_count = Sort(Neg(counts)).second;
  const auto ranked_groups = Sort(IndexSelect(groups, by_count));
  auto ranked = IndexSelect(by_count, ranked_groups.second);
  const auto& seed = ranked_groups.first;
  auto first = NonZero(Transform(SparseTransform::GroupStart, seed, seed));
  auto lengths = Transform(SparseTransform::RunLength, first, {}, seed.NumElements());
  auto rank = Sub(Range(0, seed.NumElements(), 64, ctx), Repeat(first, lengths));
  auto selected = IndexSelect(ranked, NonZero(LT(rank, k)));
  return {IndexSelect(candidates, selected),
          IndexSelect(dst, Mul(IndexSelect(groups, selected), samples)),
          AsNumBits(IndexSelect(counts, selected), bits)};
}

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
