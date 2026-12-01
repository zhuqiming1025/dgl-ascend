#include "spmm_csr_general.h"

#include <acl/acl.h>
#include <algorithm>

#include "sparse_launch.h"
#include "sparse_message_tiling.h"

#define DECLARE_KERNEL(Name)                                                 \
  extern "C" uint32_t aclrtlaunch_##Name(                                    \
      uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, \
      void*, void*, void*, void*, void*, void*);
DECLARE_KERNEL(sparse_message_f16_i32)
DECLARE_KERNEL(sparse_message_f16_i64)
DECLARE_KERNEL(sparse_message_f32_i32)
DECLARE_KERNEL(sparse_message_f32_i64)
DECLARE_KERNEL(sparse_message_f64_i32)
DECLARE_KERNEL(sparse_message_f64_i64)
DECLARE_KERNEL(sparse_message_bf16_i32)
DECLARE_KERNEL(sparse_message_bf16_i64)
#undef DECLARE_KERNEL

namespace dgl {
namespace aten {
namespace {

MessageOp ParseMessage(const std::string& op) {
  if (op == "copy_lhs") return MessageOp::CopyLhs;
  if (op == "copy_rhs") return MessageOp::CopyRhs;
  if (op == "add") return MessageOp::Add;
  if (op == "sub") return MessageOp::Sub;
  if (op == "mul") return MessageOp::Mul;
  if (op == "div") return MessageOp::Div;
  CHECK_EQ(op, "dot") << "Unsupported message operation";
  return MessageOp::Dot;
}

void* Data(NDArray array) {
  return array.defined() && !IsNullArray(array) ? ascend::SparsePointer(array) : nullptr;
}

void Launch(
    SparseMessageTiling tiling, const BcastOff& bcast, IdArray rows,
    IdArray cols, IdArray map, NDArray lhs, NDArray rhs, NDArray out,
    const std::vector<NDArray>& args) {
  if (out.NumElements() == 0) return;
  const DGLContext ctx = out->ctx;
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  CHECK_EQ(out->shape[0], tiling.rows);
  CHECK_EQ(bcast.out_len, out.NumElements() / tiling.rows);
  CHECK(out->dtype.code == kDGLFloat ||
        (out->dtype.code == kDGLBfloat && out->dtype.bits == 16));
  CHECK(out->dtype.bits == 16 || out->dtype.bits == 32 || out->dtype.bits == 64);
  for (const NDArray& feature : {lhs, rhs}) {
    if (IsNullArray(feature)) continue;
    CHECK(feature->ctx == ctx && feature->dtype == out->dtype)
        << "Sparse message inputs and output must share a device and dtype";
  }
  tiling.lhsWidth = bcast.lhs_len;
  tiling.rhsWidth = bcast.rhs_len;
  tiling.outWidth = bcast.out_len;
  tiling.dotWidth = bcast.reduce_size;

  const size_t lhs_bytes = bcast.lhs_offset.size() * sizeof(int64_t);
  const size_t rhs_bytes = bcast.rhs_offset.size() * sizeof(int64_t);
  const size_t lhs_begin = (sizeof(tiling) + 31) / 32 * 32;
  const size_t rhs_begin = lhs_begin + (lhs_bytes + 31) / 32 * 32;
  runtime::Workspace<uint8_t> ws(runtime::DeviceAPI::Get(ctx), ctx, rhs_begin + rhs_bytes);
  void* lo = lhs_bytes ? ws.get() + lhs_begin : nullptr;
  void* ro = rhs_bytes ? ws.get() + rhs_begin : nullptr;
  CHECK_EQ(aclrtMemcpy(ws.get(), sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
  if (lhs_bytes) CHECK_EQ(aclrtMemcpy(lo, lhs_bytes, bcast.lhs_offset.data(), lhs_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
  if (rhs_bytes) CHECK_EQ(aclrtMemcpy(ro, rhs_bytes, bcast.rhs_offset.data(), rhs_bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
  void* arg_ptrs[4] = {};
  CHECK_LE(args.size(), 4);
  if (tiling.reduce == MessageReduce::Max || tiling.reduce == MessageReduce::Min) {
    for (size_t i = 0; i < args.size(); ++i) arg_ptrs[i] = Data(args[i]);
  }

  const int64_t tiles = (tiling.outWidth - 1) / MessageTileWidth + 1;
  const uint32_t blocks = ascend::SparseBlockCount(ctx, tiling.rows * tiles);
  using Launcher = decltype(&aclrtlaunch_sparse_message_f16_i32);
  static const Launcher launchers[][2] = {
      {aclrtlaunch_sparse_message_f16_i32, aclrtlaunch_sparse_message_f16_i64},
      {aclrtlaunch_sparse_message_f32_i32, aclrtlaunch_sparse_message_f32_i64},
      {aclrtlaunch_sparse_message_f64_i32, aclrtlaunch_sparse_message_f64_i64},
      {aclrtlaunch_sparse_message_bf16_i32, aclrtlaunch_sparse_message_bf16_i64}};
  const int precision = out->dtype.code == kDGLBfloat ? 3 :
      (out->dtype.bits == 16 ? 0 : (out->dtype.bits == 32 ? 1 : 2));
  auto launch = launchers[precision][rows->dtype.bits == 64];
  auto stream = runtime::getCurrentAscendStream();
  CHECK_EQ(launch(blocks, stream, Data(rows), Data(cols), Data(map), Data(lhs),
                  Data(rhs), lo, ro, Data(out), arg_ptrs[0], arg_ptrs[1],
                  arg_ptrs[2], arg_ptrs[3], ws.get()), ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
}

void SampleEdges(
    const std::string& op, const BcastOff& bcast, IdArray rows, IdArray cols,
    IdArray map, int64_t csr_source_rows, MessageReduce format, NDArray lhs,
    NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  CHECK(lhs_target >= 0 && lhs_target <= 2 && rhs_target >= 0 && rhs_target <= 2);
  SparseMessageTiling tiling{};
  tiling.rows = cols->shape[0];
  tiling.csrSourceRows = csr_source_rows;
  tiling.lhsTarget = lhs_target;
  tiling.rhsTarget = rhs_target;
  tiling.op = ParseMessage(op);
  tiling.reduce = format;
  tiling.initialize = true;
  Launch(tiling, bcast, rows, cols, map, lhs, rhs, out, {});
}
}  // namespace

void SpMMCsrGeneral(
    const std::string& op, const std::string& reduce, const BcastOff& bcast,
    const CSRMatrix& csr, NDArray lhs, NDArray rhs, NDArray out,
    const std::vector<NDArray>& args, bool initialize,
    dgl_type_t src_type, dgl_type_t edge_type) {
  SparseMessageTiling tiling{};
  tiling.rows = csr.num_rows;
  tiling.lhsTarget = 0;
  tiling.rhsTarget = 1;
  tiling.srcType = src_type;
  tiling.edgeType = edge_type;
  tiling.op = ParseMessage(op);
  CHECK(reduce == "sum" || reduce == "max" || reduce == "min");
  tiling.reduce = reduce == "sum" ? MessageReduce::Sum :
      (reduce == "min" ? MessageReduce::Min : MessageReduce::Max);
  tiling.initialize = initialize;
  Launch(tiling, bcast, csr.indptr, csr.indices, csr.data, lhs, rhs, out, args);
}

void SDDMMCooGeneral(
    const std::string& op, const BcastOff& bcast, const COOMatrix& coo,
    NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  SampleEdges(op, bcast, coo.row, coo.col, coo.data, 0, MessageReduce::SampleCoo,
              lhs, rhs, out, lhs_target, rhs_target);
}

void SDDMMCsrGeneral(
    const std::string& op, const BcastOff& bcast, const CSRMatrix& csr,
    NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  SampleEdges(op, bcast, csr.indptr, csr.indices, csr.data, csr.num_rows,
              MessageReduce::SampleCsr, lhs, rhs, out, lhs_target, rhs_target);
}

template <int XPU, typename IdType, typename DType>
void SpMMCsrHetero(
    const std::string& op, const std::string& reduce, const BcastOff&,
    const std::vector<CSRMatrix>& graphs, const std::vector<NDArray>& ufeat,
    const std::vector<NDArray>& efeat, std::vector<NDArray>* out,
    std::vector<std::vector<NDArray>>* out_aux,
    const std::vector<dgl_type_t>& src_types,
    const std::vector<dgl_type_t>& dst_types) {
  std::vector<bool> initialized(out->size());
  for (size_t etype = 0; etype < graphs.size(); ++etype) {
    const auto src = src_types[etype], dst = dst_types[etype];
    NDArray lhs = op == "copy_rhs" ? NullArray() : ufeat[src];
    NDArray rhs = op == "copy_lhs" ? NullArray() : efeat[etype];
    std::vector<NDArray> args;
    if (reduce != "sum") {
      for (const auto& by_type : *out_aux) args.push_back(by_type[dst]);
    }
    SpMMCsrGeneral(op, reduce, CalcBcastOff(op, lhs, rhs), graphs[etype],
                   lhs, rhs, (*out)[dst], args, !initialized[dst], src, etype);
    initialized[dst] = true;
  }
}

#define INSTANTIATE_HETERO(Id, DType)                                        \
  template void SpMMCsrHetero<kDGLAscend, Id, DType>(                         \
      const std::string&, const std::string&, const BcastOff&,                \
      const std::vector<CSRMatrix>&, const std::vector<NDArray>&,             \
      const std::vector<NDArray>&, std::vector<NDArray>*,                     \
      std::vector<std::vector<NDArray>>*, const std::vector<dgl_type_t>&,     \
      const std::vector<dgl_type_t>&);
INSTANTIATE_HETERO(int32_t, uint16_t)
INSTANTIATE_HETERO(int32_t, float)
INSTANTIATE_HETERO(int32_t, double)
INSTANTIATE_HETERO(int64_t, uint16_t)
INSTANTIATE_HETERO(int64_t, float)
INSTANTIATE_HETERO(int64_t, double)
#undef INSTANTIATE_HETERO

}  // namespace aten
}  // namespace dgl
