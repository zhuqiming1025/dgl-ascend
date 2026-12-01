#ifdef DGL_USE_ASCEND

#include <limits>

#include "../kernel_decl.h"
#include "scatter_add.h"
#include "scatter_add_tiling.h"
#include "sparse_launch.h"
#include "segment_reduce_dtype.h"

extern "C" uint32_t aclrtlaunch_kernel_scatter_add(
    uint32_t, aclrtStream, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_kernel_update_grad_minmax_hetero(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_scatter_accumulate(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, int64_t, int64_t,
    int64_t, int64_t, uint32_t, uint32_t);

namespace dgl {
namespace aten {
namespace ascend {

void ScatterAccumulate(
    const std::vector<ScatterInput>& inputs, NDArray out, int64_t type) {
  CHECK_GE(out->ndim, 1);
  if (inputs.empty() || !out.NumElements()) return;
  const auto ctx = out->ctx;
  const int64_t rows = out->shape[0], width = out.NumElements() / rows;
  const uint32_t bits = out->dtype.bits, idBits = inputs.front().indices->dtype.bits;
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "set device");
  auto* api = runtime::DeviceAPI::Get(ctx);
  auto stream = runtime::getCurrentAscendStream();
  std::vector<ScatterSource> records;
  bool fast = bits == 32 && idBits == 32 &&
              out.NumElements() <= std::numeric_limits<uint32_t>::max();
  for (const auto& input : inputs) {
    const auto& feat = input.features;
    CHECK_EQ(feat->ctx, ctx);
    CHECK_EQ(input.indices->ctx, ctx);
    CHECK_EQ(feat->dtype, out->dtype);
    CHECK_EQ(input.indices->dtype, inputs.front().indices->dtype);
    CHECK_EQ(feat->ndim, out->ndim);
    for (int i = 1; i < feat->ndim; ++i) CHECK_EQ(feat->shape[i], out->shape[i]);
    if (input.types.defined()) {
      CHECK_EQ(input.types->dtype, input.indices->dtype);
      CHECK_EQ(input.types->ctx, ctx);
      CHECK_EQ(input.types.NumElements(), feat.NumElements());
      CHECK_EQ(input.indices.NumElements(), feat.NumElements());
    } else {
      CHECK_EQ(input.indices.NumElements(), feat->shape[0]);
    }
    if (!feat.NumElements()) continue;
    const int64_t n = feat->shape[0];
    records.push_back({reinterpret_cast<uint64_t>(SparsePointer(feat)),
                       reinterpret_cast<uint64_t>(SparsePointer(input.indices)),
                       reinterpret_cast<uint64_t>(SparsePointer(input.types)), n});

    // The vectorized atomic kernels stage at least one aligned row in UB,
    // and the homogeneous kernel also stages all indices owned by one core.
    const int64_t cores = SparseBlockCount(ctx, n);
    const int64_t rowBytes = ((width - 1) / 8 + 1) * 32;
    const int64_t idxBytes = (((n - 1) / cores) / 8 + 1) * 32;
    const int64_t ub = input.types.defined() ? 4 * rowBytes + 32
                                              : 2 * rowBytes + idxBytes;
    fast = fast && feat.NumElements() <= std::numeric_limits<uint32_t>::max() &&
           ub <= 190 * 1024;
  }
  if (records.empty()) return;

  if (fast) {
    runtime::Workspace<uint32_t> control(api, ctx, 4);
    for (const auto& rec : records) {
      uint32_t t[] = {static_cast<uint32_t>(rec.rows), static_cast<uint32_t>(rows),
                      static_cast<uint32_t>(width), static_cast<uint32_t>(type)};
      CheckSparseLaunch(aclrtMemcpy(control.get(), sizeof(t), t, sizeof(t),
                                    ACL_MEMCPY_HOST_TO_DEVICE), "copy atomic scatter tiling");
      auto* feat = reinterpret_cast<void*>(rec.features);
      auto* idx = reinterpret_cast<void*>(rec.indices);
      auto* types = reinterpret_cast<void*>(rec.types);
      const auto blocks = SparseBlockCount(ctx, rec.rows);
      const auto err = types
          ? aclrtlaunch_kernel_update_grad_minmax_hetero(blocks, stream, feat, idx,
                types, SparsePointer(out), control.get())
          : aclrtlaunch_kernel_scatter_add(blocks, stream, feat, idx, SparsePointer(out),
                control.get());
      CheckSparseLaunch(err, "atomic scatter add");
      CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize atomic scatter add");
    }
    return;
  }

  const auto blocks = SparseBlockCount(ctx, width);
  const int64_t columns = (width - 1) / blocks + 1;
  const int64_t stride = ((rows * columns - 1) / 16 + 1) * 16;
  const size_t accBytes = bits == 64 ? 8 : 4;
  CHECK_LE(static_cast<size_t>(stride),
           std::numeric_limits<size_t>::max() / blocks / accBytes);
  runtime::Workspace<void> scratch(api, ctx, static_cast<size_t>(stride) * blocks * accBytes);
  runtime::Workspace<ScatterSource> table(api, ctx, records.size());
  const size_t tableBytes = records.size() * sizeof(ScatterSource);
  CheckSparseLaunch(aclrtMemcpy(table.get(), tableBytes, records.data(), tableBytes,
                                ACL_MEMCPY_HOST_TO_DEVICE), "copy scatter sources");
  CheckSparseLaunch(aclrtlaunch_scatter_accumulate(blocks, stream, table.get(),
      SparsePointer(out), scratch.get(), records.size(), rows, width, type, stride,
      idBits, static_cast<uint32_t>(ReduceFeatureType(bits, out->dtype.code == kDGLBfloat))),
      "scatter add");
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize scatter add");
}

}  // namespace ascend

#define DEFINE_SCATTER(Id, T)                                      \
  template <>                                                       \
  void ScatterAdd<kDGLAscend, Id, T>(                               \
      NDArray feat, NDArray idx, NDArray out) {                      \
    ascend::ScatterAccumulate({{feat, idx, NDArray()}}, out, 0);     \
  }
DEFINE_SCATTER(int32_t, uint16_t)
DEFINE_SCATTER(int32_t, float)
DEFINE_SCATTER(int32_t, double)
DEFINE_SCATTER(int64_t, uint16_t)
DEFINE_SCATTER(int64_t, float)
DEFINE_SCATTER(int64_t, double)
#undef DEFINE_SCATTER

}  // namespace aten
}  // namespace dgl
#endif
