#ifdef DGL_USE_ASCEND

#ifdef DGL_USE_PYTORCH_NPU_STREAM
// Include before DGL headers so dmlc retains ownership of LOG/CHECK macros.
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "../../runtime/workspace.h"
#include "sddmm_csr.h"
#include "spmm_csr_general.h"

// All operations share one launcher family and select the computation from tiling.
#define SDDMMCSR_DECLARE_ENTRY(Name) \
  extern "C" uint32_t aclrtlaunch_##Name( \
      uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, \
      void*, void*, void*);
#define SDDMMCSR_DECLARE(Key, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f32_i32_##Key) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f32_i64_##Key) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f64_i32_##Key) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f64_i64_##Key)
SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_DECLARE)
#undef SDDMMCSR_DECLARE
#undef SDDMMCSR_DECLARE_ENTRY

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace {

using Launch = uint32_t (*)(uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*);

using LaunchTable = Launch[2][2][36];

#define SDDMMCSR_F32_I32(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f32_i32_##Key,
#define SDDMMCSR_F32_I64(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f32_i64_##Key,
#define SDDMMCSR_F64_I32(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f64_i32_##Key,
#define SDDMMCSR_F64_I64(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f64_i64_##Key,
const LaunchTable Launchers = {
    {{SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_I32)},
     {SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_I64)}},
    {{SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F64_I32)},
     {SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F64_I64)}}};
#undef SDDMMCSR_F32_I32
#undef SDDMMCSR_F32_I64
#undef SDDMMCSR_F64_I32
#undef SDDMMCSR_F64_I64

void CheckAcl(aclError status) {
  CHECK_EQ(status, ACL_SUCCESS) << "SDDMMCsr failed, aclError=" << status;
}

uint64_t Align32(uint64_t bytes) { return (bytes + 31) / 32 * 32; }

uint64_t CalcRequiredBytes(const SDDMMCsrTilingData& tiling, uint64_t features, uint64_t edges, uint64_t element_bytes, uint64_t index_bytes) {
  const uint32_t source_count = (tiling.lhsTarget == 0) + (tiling.rhsTarget == 0);
  const bool has_source = source_count != 0;
  const uint32_t source_rows = CacheSourceRows;
  const uint64_t max_input = std::max(tiling.lhsFeatureSize, tiling.rhsFeatureSize);
  const uint64_t elements_per_block = BlockBytes / element_bytes;
  const uint32_t reduce_size = tiling.reduceSize;
  const uint64_t buffer_num = BufferNum;
  const uint64_t buffered_rows = has_source ? buffer_num * (source_count * source_rows + edges) : 2 * buffer_num * edges;
  uint64_t bytes = 8U * 1024U + index_bytes + buffered_rows * Align32(features * element_bytes);
  if (tiling.useBcast) {
    // 用于暂存广播所需的输入特征行
    const uint64_t temp_rows = std::max<uint64_t>(has_source ? source_rows : 0, edges);
    // 暂存广播所需的输入特征 + 两侧广播的 offsets
    bytes += temp_rows * Align32(std::min(max_input, features) * element_bytes) + 2 * Align32(features * sizeof(int64_t));
  }
  if (static_cast<SDDMMCsrOp>(tiling.operation) == SDDMMCsrOp::Dot) {
    // 计算每条边规约后的元素个数
    const uint64_t groups = (features + reduce_size - 1) / reduce_size + 1;
    // 每个输入数据块预留一个中间值，再按数据块大小对齐。
    const uint64_t partial_count = (features + elements_per_block - 1) / elements_per_block;
    const uint64_t partial_bytes = partial_count * element_bytes;
    const uint64_t temp_row_bytes = (partial_bytes + BlockBytes - 1) / BlockBytes * BlockBytes;
    bytes += buffer_num * edges * Align32(groups * element_bytes) + edges * temp_row_bytes;
  }
  return bytes;
}

SDDMMCsrTilingData MakeTiling(SDDMMCsrOp operation, const BcastOff& bcast, const CSRMatrix& csr, NDArray out, int lhs_target, int rhs_target) {
  SDDMMCsrTilingData tiling{};
  tiling.numRows = csr.num_rows;
  tiling.numEdges = csr.indices->shape[0];
  tiling.lhsFeatureSize = bcast.lhs_len;
  tiling.rhsFeatureSize = bcast.rhs_len;
  tiling.outFeatureSize = bcast.out_len;
  const uint32_t reduce_size = bcast.reduce_size;
  tiling.lhsTarget = lhs_target;
  tiling.rhsTarget = rhs_target;
  tiling.hasEdgeMap = !IsNullArray(csr.data);
  tiling.hasLhsOffset = !bcast.lhs_offset.empty();
  tiling.hasRhsOffset = !bcast.rhs_offset.empty();
  tiling.useBcast = bcast.use_bcast;
  tiling.operation = static_cast<uint32_t>(operation);
  tiling.reduceSize = reduce_size;

  // 
  if (operation == SDDMMCsrOp::CopyLhs || operation == SDDMMCsrOp::CopyRhs) {
    tiling.lhsFeatureSize = tiling.rhsFeatureSize = tiling.outFeatureSize;
  } else if (operation == SDDMMCsrOp::Dot) {
    tiling.outFeatureSize = bcast.out_len * bcast.reduce_size;
  }
  int64_t core_count = 0;
  CheckAcl(aclrtGetDeviceInfo(out->ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &core_count));
  tiling.blockNum = std::min<uint64_t>(core_count, tiling.numEdges);

  int64_t device_ub_bytes = 0;
  const auto ub_status = aclrtGetDeviceInfo(out->ctx.device_id, static_cast<aclrtDevAttr>(204), &device_ub_bytes);
  const uint64_t ub_bytes = ub_status == ACL_SUCCESS && device_ub_bytes > 0 ? device_ub_bytes : 192U * 1024U;
  const uint64_t element_bytes = out->dtype.bits / 8;
  const uint64_t id_bytes = csr.indptr->dtype.bits / 8;
  const uint32_t source_count = (lhs_target == 0) + (rhs_target == 0);
  const bool has_source = source_count != 0;
  const bool has_destination = lhs_target == 2 || rhs_target == 2;
  const uint32_t index_count = has_destination + tiling.hasEdgeMap;
  const uint64_t edges_per_core = (tiling.numEdges + tiling.blockNum - 1) / tiling.blockNum;
  // indices / edge_map 缓存一次最多覆盖的边数。
  tiling.indexCacheEdges = index_count == 0 ? 0 : std::max<uint64_t>(1, std::min<uint64_t>(edges_per_core, IndexCacheBytes / (index_count * id_bytes)));
  const uint64_t index_bytes = index_count * Align32(tiling.indexCacheEdges * id_bytes) + (has_source ? CacheIndptr * id_bytes : 0);
  const uint64_t max_input = std::max(tiling.lhsFeatureSize, tiling.rhsFeatureSize);
  const uint64_t elements_per_block = BlockBytes / element_bytes;
  // 按列进行切分
  uint64_t low = 1;
  uint64_t high = (tiling.outFeatureSize + elements_per_block - 1) / elements_per_block;
  while (low < high) {
    const uint64_t mid = (low + high + 1) / 2;
    if (CalcRequiredBytes(tiling, mid * elements_per_block, 1, element_bytes, index_bytes) <= ub_bytes) low = mid;
    else high = mid - 1;
  }
  tiling.featureTileSize = low * elements_per_block;
  const uint64_t tail_features = tiling.outFeatureSize % tiling.featureTileSize;
  tiling.tailFeatureStride = tail_features == 0 ? tiling.featureTileSize : Align32(tail_features * element_bytes) / element_bytes;
  // 统计一个块最多处理多少条边
  low = 1;
  high = index_count == 0 ? SDDMMCsrMaxTileEdges : std::min<uint32_t>(SDDMMCsrMaxTileEdges, tiling.indexCacheEdges);
  while (low < high) {
    const uint64_t mid = (low + high + 1) / 2;
    if (CalcRequiredBytes(tiling, tiling.featureTileSize, mid, element_bytes, index_bytes) <= ub_bytes) low = mid;
    else high = mid - 1;
  }
  tiling.tileEdges = low;
  tiling.tempFeatureSize = std::min<uint64_t>(max_input, tiling.featureTileSize);

  return tiling;
}
}  // namespace

void SDDMMCsrAscend(const std::string& op, const BcastOff& bcast, const CSRMatrix& csr, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  SDDMMCsrOp operation;
  if (op == "add") {
    operation = SDDMMCsrOp::Add;
  } else if (op == "sub") {
    operation = SDDMMCsrOp::Sub;
  } else if (op == "mul") {
    operation = SDDMMCsrOp::Mul;
  } else if (op == "div") {
    operation = SDDMMCsrOp::Div;
  } else if (op == "copy_lhs") {
    operation = SDDMMCsrOp::CopyLhs;
  } else if (op == "copy_rhs") {
    operation = SDDMMCsrOp::CopyRhs;
  } else {
    operation = SDDMMCsrOp::Dot;
  }
  const auto ctx = out->ctx;
  const int64_t num_edges = csr.indices->shape[0];
  const bool has_map = !IsNullArray(csr.data);
  if (num_edges == 0 || bcast.out_len == 0) return;

  CheckAcl(aclrtSetDevice(ctx.device_id));
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(ctx.device_id)).synchronize();
#endif
  if (out->dtype.bits == 16) {
    SDDMMCsrGeneral(op, bcast, csr, lhs, rhs, out, lhs_target, rhs_target);
    return;
  }

  if (operation == SDDMMCsrOp::CopyLhs) {
    rhs = lhs;
    rhs_target = lhs_target;
  } else if (operation == SDDMMCsrOp::CopyRhs) {
    lhs = rhs;
    lhs_target = rhs_target;
  }

  const auto stream = runtime::getCurrentAscendStream();
  const auto tiling = MakeTiling(operation, bcast, csr, out, lhs_target, rhs_target);
  const size_t lhs_bytes = bcast.lhs_offset.size() * sizeof(int64_t);
  const size_t rhs_bytes = bcast.rhs_offset.size() * sizeof(int64_t);
  runtime::Workspace<void> workspace(runtime::DeviceAPI::Get(ctx), ctx, Align32(sizeof(tiling)) + Align32(lhs_bytes) + rhs_bytes);
  auto* tiling_dev = static_cast<uint8_t*>(workspace.get());
  void* lhs_offset = lhs_bytes ? tiling_dev + Align32(sizeof(tiling)) : nullptr;
  void* rhs_offset = rhs_bytes ? tiling_dev + Align32(sizeof(tiling)) + Align32(lhs_bytes) : nullptr;
  CheckAcl(aclrtMemcpy(tiling_dev, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE));
  if (lhs_bytes) CheckAcl(aclrtMemcpy(lhs_offset, lhs_bytes, bcast.lhs_offset.data(), lhs_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  if (rhs_bytes) CheckAcl(aclrtMemcpy(rhs_offset, rhs_bytes, bcast.rhs_offset.data(), rhs_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  const uint32_t key = ((lhs_target * 3U + rhs_target) * 2U + static_cast<uint32_t>(bcast.use_bcast)) * 2U + static_cast<uint32_t>(has_map);
  const auto launch = Launchers[out->dtype.bits == 64][csr.indptr->dtype.bits == 64][key];
  CheckAcl(launch(tiling.blockNum, stream, csr.indptr->data, csr.indices->data, lhs->data, rhs->data, has_map ? csr.data->data : nullptr, lhs_offset, rhs_offset, out->data, tiling_dev));
  CheckAcl(aclrtSynchronizeStream(stream));
}

#define SDDMMCSR_DEFINE_HOST(Name, Op) \
  void SDDMMCsr##Name##Ascend( \
      const BcastOff& bcast, const CSRMatrix& csr, NDArray lhs, NDArray rhs, \
      NDArray out, int lhs_target, int rhs_target) { \
    SDDMMCsrAscend(Op, bcast, csr, lhs, rhs, out, lhs_target, rhs_target); \
  }
SDDMMCSR_DEFINE_HOST(Add, "add")
SDDMMCSR_DEFINE_HOST(Sub, "sub")
SDDMMCSR_DEFINE_HOST(Mul, "mul")
SDDMMCSR_DEFINE_HOST(Div, "div")
SDDMMCSR_DEFINE_HOST(CopyLhs, "copy_lhs")
SDDMMCSR_DEFINE_HOST(CopyRhs, "copy_rhs")
SDDMMCSR_DEFINE_HOST(Dot, "dot")
#undef SDDMMCSR_DEFINE_HOST

}  // namespace aten
}  // namespace dgl
#endif  // DGL_USE_ASCEND
