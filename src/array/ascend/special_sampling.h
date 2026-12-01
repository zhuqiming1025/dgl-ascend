#pragma once
#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace ascend {
COOMatrix SampleWeighted(
    CSRMatrix mat, IdArray rows, int64_t fanout, NDArray weights,
    bool replace, IdArray tag_offsets, IdArray* row_offsets);

COOMatrix SamplePerEtype(
    CSRMatrix mat, IdArray rows, const std::vector<int64_t>& offsets,
    const std::vector<int64_t>& fanouts, const std::vector<NDArray>& probs,
    bool replace);

std::pair<IdArray, IdArray> NegativeSampling(
    const CSRMatrix& csr, int64_t requested, int trials, bool exclude_self,
    bool replace, double redundancy);
}  // namespace ascend

namespace impl {
template <typename I, bool map_seeds>
std::pair<CSRMatrix, IdArray> WeightedSamplingFusedAscend(
    CSRMatrix mat, IdArray rows, IdArray seed_mapping,
    std::vector<I>* new_seeds, int64_t fanout, NDArray prob, bool replace);
}  // namespace impl
}  // namespace aten
}  // namespace dgl
