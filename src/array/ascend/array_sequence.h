#pragma once

#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace impl {

NDArray ScatterAscend(NDArray array, IdArray indices);
void ScatterAscend(IdArray index, NDArray value, NDArray out);
NDArray RepeatAscend(NDArray array, IdArray repeats);
IdArray RelabelAscend(const std::vector<IdArray>& arrays);

template <typename DType>
std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray array, DType pad_value);

std::pair<NDArray, IdArray> ConcatSlicesAscend(NDArray array, IdArray lengths);
IdArray CumSumAscend(IdArray array, bool prepend_zero);
IdArray NonZeroAscend(NDArray array);
std::pair<IdArray, IdArray> SortAscend(IdArray array, int num_bits);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
