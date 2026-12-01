#ifndef DGL_ARRAY_ASCEND_SPARSE_STRUCTURE_H_
#define DGL_ARRAY_ASCEND_SPARSE_STRUCTURE_H_

#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace ascend {

IdArray OffsetIds(IdArray array, int64_t offset);
IdArray SetMembershipMask(IdArray sorted_set, IdArray queries, bool include);
IdArray MapSortedIds(const std::pair<IdArray, IdArray>& sorted, IdArray queries);

bool IsNonZero(CSRMatrix csr, int64_t row, int64_t col);
IdArray IsNonZero(CSRMatrix csr, IdArray rows, IdArray cols);
IdArray GetData(CSRMatrix csr, IdArray rows, IdArray cols);
IdArray GetData(COOMatrix coo, IdArray rows, IdArray cols);
std::vector<IdArray> GetDataAndIndices(CSRMatrix csr, IdArray rows, IdArray cols);
COOMatrix LineGraph(COOMatrix coo, bool backtracking);

bool HasDuplicate(COOMatrix coo);
std::pair<bool, bool> IsSorted(COOMatrix coo);
void SortCOO(COOMatrix* coo, bool sort_column);
void SortCSR(CSRMatrix* csr);
std::pair<CSRMatrix, IdArray> SortByTag(CSRMatrix csr, IdArray tag, int64_t num_tags);
COOMatrix Reorder(COOMatrix coo, IdArray rows, IdArray cols);
COOMatrix Remove(COOMatrix coo, IdArray entries);
std::pair<COOMatrix, IdArray> Coalesce(COOMatrix coo);
std::tuple<CSRMatrix, IdArray, IdArray> ToSimple(CSRMatrix csr);
COOMatrix ToOrderedCOO(CSRMatrix csr);
CSRMatrix UnionCSR(const std::vector<CSRMatrix>& csrs);
COOMatrix DisjointUnion(const std::vector<COOMatrix>& coos);

std::tuple<IdArray, IdArray, IdArray> SelectPinSageNeighbors(
    IdArray src, IdArray dst, int64_t samples, int64_t k);

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
