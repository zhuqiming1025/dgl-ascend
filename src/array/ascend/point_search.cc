#ifdef DGL_USE_ASCEND

#include <dgl/random.h>

#include <limits>

#include "../../geometry/geometry_op.h"
#include "../../graph/transform/knn.h"
#include "point_search_tiling.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_point_search(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*,
    uint32_t, uint32_t, uint32_t);

namespace dgl {
namespace {
using namespace aten::ascend;

size_t CheckedWords(int64_t n, int64_t width) {
  CHECK_GE(n, 0);
  CHECK_GT(width, 0);
  CHECK_LE(static_cast<size_t>(n), std::numeric_limits<size_t>::max() / 8 / width);
  return static_cast<size_t>(n) * width;
}

void RunPointSearch(NDArray x, IdArray xo, NDArray y, IdArray yo, IdArray out,
                    PointSearchTiling t) {
  CHECK_EQ(x->ndim, 2);
  CHECK_EQ(xo->ndim, 1);
  CHECK_EQ(out->dtype, xo->dtype);
  CHECK_GE(t.batches, 0);
  CHECK_GT(t.k, 0);
  const auto ctx = x->ctx;
  CHECK_EQ(xo->ctx, ctx);
  CHECK_EQ(y->ctx, ctx);
  CHECK_EQ(out->ctx, ctx);
  CHECK_EQ(y->dtype, x->dtype);
  if (t.task == PointTask::FPS) {
    CHECK_GT(t.batches, 0);
    CHECK_EQ(t.dataRows % t.batches, 0);
    CHECK_LE(t.k, t.dataRows / t.batches);
    CHECK_EQ(y.NumElements(), t.dataRows);
  } else {
    CHECK_EQ(y->ndim, 2);
    CHECK_EQ(y->shape[1], t.width);
    CHECK_EQ(yo->dtype, xo->dtype);
    CHECK_EQ(yo->shape[0], xo->shape[0]);
    CHECK_EQ(out->ndim, 2);
    CHECK_EQ(out->shape[0], 2);
    CHECK_EQ(static_cast<size_t>(out->shape[1]), CheckedWords(t.queryRows, t.k));
  }
  if (!out.NumElements()) return;
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  const bool exact = t.task == PointTask::KNN || t.task == PointTask::SharedKNN;
  const auto blocks = SparseBlockCount(ctx, exact ? t.queryRows : t.batches);
  auto* api = runtime::DeviceAPI::Get(ctx);
  auto stream = runtime::getCurrentAscendStream();
  runtime::Workspace<PointSearchTiling> tiling(api, ctx, 1);
  CheckSparseLaunch(aclrtMemcpy(tiling.get(), sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE),
                    "copy point search tiling");
  runtime::Workspace<int64_t> status(api, ctx, 1);
  size_t words = 0;
  if (t.task == PointTask::FPS) {
    const auto n = t.dataRows / t.batches;
    words = CheckedWords(blocks, ((n - 1) / 16 + 1) * 16);
  } else if (exact) {
    words = CheckedWords(blocks, ((t.k - 1) / 16 + 1) * 32);
  } else {
    const int64_t cap = std::min<int64_t>(t.k, t.candidates);
    words = CheckedWords(t.dataRows, 2 * t.k + cap + 1);
    CHECK_LE(static_cast<size_t>(t.batches + 1), (std::numeric_limits<size_t>::max() / 8 - words) / 8);
    words += (t.batches + 1) * 8;
  }
  runtime::Workspace<uint64_t> scratch(api, ctx, words);
  auto launch = [&](bool validate) {
    CheckSparseLaunch(aclrtlaunch_point_search(validate ? 1 : blocks, stream, SparsePointer(x),
        SparsePointer(xo), SparsePointer(y), SparsePointer(yo), SparsePointer(out),
        scratch.get(), status.get(), tiling.get(), validate, xo->dtype.bits, x->dtype.bits),
        "point search");
  };
  launch(true);
  launch(false);
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize point search");
  int64_t error = 0;
  CheckSparseLaunch(aclrtMemcpy(&error, sizeof(error), status.get(), sizeof(error),
                                ACL_MEMCPY_DEVICE_TO_HOST), "check point search offsets");
  CHECK_EQ(error, 0) << "Invalid point batch offsets, start index or k";
}
}  // namespace

namespace transform {
template <DGLDeviceType XPU, typename FloatType, typename IdType>
void KNN(const NDArray& data, const IdArray& offsets, const NDArray& query,
         const IdArray& queryOffsets, const int k, IdArray result,
         const std::string& algorithm) {
  CHECK(algorithm == "bruteforce" || algorithm == "bruteforce-sharemem")
      << "Unsupported Ascend KNN algorithm " << algorithm;
  RunPointSearch(data, offsets, query, queryOffsets, result,
      {offsets->shape[0] - 1, data->shape[0], query->shape[0], data->shape[1], k,
       0, 0, 0, 0, algorithm == "bruteforce" ? PointTask::KNN : PointTask::SharedKNN});
}
template <DGLDeviceType XPU, typename FloatType, typename IdType>
void NNDescent(const NDArray& data, const IdArray& offsets, IdArray result, const int k,
               const int iterations, const int candidates, const double delta) {
  CHECK_GE(iterations, 0);
  CHECK_GE(candidates, 0);
  CHECK(delta >= 0 && delta <= 1);
  const auto seed = RandomEngine::ThreadLocal()->RandInt<uint64_t>(UINT64_MAX);
  RunPointSearch(data, offsets, data, offsets, result,
      {offsets->shape[0] - 1, data->shape[0], data->shape[0], data->shape[1], k,
       seed, iterations, candidates, static_cast<float>(delta), PointTask::NNDescent});
}
#define INSTANTIATE(T, I)                                                         \
  template void KNN<kDGLAscend, T, I>(const NDArray&, const IdArray&, const NDArray&, \
      const IdArray&, const int, IdArray, const std::string&);                       \
  template void NNDescent<kDGLAscend, T, I>(const NDArray&, const IdArray&, IdArray, \
      const int, const int, const int, const double)
INSTANTIATE(float, int32_t);
INSTANTIATE(float, int64_t);
INSTANTIATE(double, int32_t);
INSTANTIATE(double, int64_t);
#undef INSTANTIATE
}  // namespace transform

namespace geometry {
namespace impl {
template <DGLDeviceType XPU, typename FloatType, typename IdType>
void FarthestPointSampler(NDArray data, int64_t batches, int64_t k,
                          NDArray dist, IdArray start, IdArray result) {
  if (!k || !batches) return;
  RunPointSearch(data, start, dist, {}, result,
      {batches, data->shape[0], 0, data->shape[1], k, 0, 0, 0, 0, PointTask::FPS});
}
#define INSTANTIATE(T, I)                                                              \
  template void FarthestPointSampler<kDGLAscend, T, I>(NDArray, int64_t, int64_t,     \
      NDArray, IdArray, IdArray)
INSTANTIATE(float, int32_t);
INSTANTIATE(float, int64_t);
INSTANTIATE(double, int32_t);
INSTANTIATE(double, int64_t);
#undef INSTANTIATE
}  // namespace impl
}  // namespace geometry
}  // namespace dgl
#endif
