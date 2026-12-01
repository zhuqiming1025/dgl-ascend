#pragma once
#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace ascend {

std::pair<COOMatrix, FloatArray> LaborSampling(
    CSRMatrix mat, IdArray rows, int64_t fanout, FloatArray prob, int iterations,
    IdArray seed, float seed2_contribution, IdArray nids);

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
