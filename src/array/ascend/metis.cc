#include <dgl/runtime/registry.h>

#ifdef DGL_ASCEND_METIS_IMAGE
#include <dgl/base_heterograph.h>
#include <dgl/packed_func_ext.h>

#include <cstdint>
#include <limits>
#include <mutex>

#include "graph_format.h"
#include "metis/device.h"
#include "sparse_launch.h"

asm(".pushsection .rodata\n.balign 64\n"
    ".global dgl_metis_image_start\n.hidden "
    "dgl_metis_image_start\ndgl_metis_image_start:\n"
    ".incbin \"" DGL_ASCEND_METIS_IMAGE
    "\"\n"
    ".global dgl_metis_image_size\n.hidden "
    "dgl_metis_image_size\ndgl_metis_image_size:\n"
    ".quad . - dgl_metis_image_start\n.popsection");
extern "C" {
__attribute__((
    visibility("hidden"))) extern const unsigned char dgl_metis_image_start[];
__attribute__((
    visibility("hidden"))) extern const uint64_t dgl_metis_image_size;
}

#endif  // DGL_ASCEND_METIS_IMAGE

namespace dgl {
namespace aten {
namespace ascend {
#ifdef DGL_ASCEND_METIS_IMAGE
namespace {
struct MetisImage {
  aclrtBinHandle handle = nullptr;
  ~MetisImage() {
    if (handle) aclrtBinaryUnLoad(handle);
  }
};

IdArray Partition(
    const HeteroGraphPtr& graph, int64_t k, IdArray types, int64_t type_count,
    bool balance_edges, bool recursive, bool volume) {
  const auto ctx = graph->Context();
  CHECK_EQ(ctx.device_type, kDGLAscend);
  CHECK(graph->NumVertexTypes() == 1 && graph->NumEdgeTypes() == 1)
      << "METIS partitioning requires a homogeneous graph";
  CHECK_GT(k, 0);
  CHECK_LE(k, std::numeric_limits<int>::max())
      << "Partition count exceeds the DGL API range";
  CHECK(!recursive || !volume)
      << "METIS recursive bisection supports the cut objective";
  const int64_t nodes = graph->NumVertices(0);
  if (nodes == 0) return NewIdArray(0, ctx);
  if (k == 1) return Full(0, nodes, 64, ctx);
  auto csr = IncomingCSR(graph, 0, ctx);
  auto ptr = AsNumBits(csr.indptr, 64), col = AsNumBits(csr.indices, 64);
  if (type_count) {
    CHECK(
        types->ctx == ctx && types->dtype.code == kDGLInt &&
        types->dtype.bits == 64);
    CHECK_EQ(types.NumElements(), nodes);
  }
  CHECK(type_count >= 0 && type_count <= nodes);
  constexpr int64_t max_words =
      std::numeric_limits<int64_t>::max() / sizeof(int64_t);
  CHECK_LT(nodes, max_words);
  CHECK_LE(col.NumElements(), max_words / 2);
  CHECK_LE(type_count, max_words / nodes / (1 + balance_edges));
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "METIS");
  auto part = NewIdArray(nodes, ctx), status = NewIdArray(2, ctx);
  DglMetisArgs param{
      static_cast<int64_t*>(SparsePointer(ptr)),
      static_cast<int64_t*>(SparsePointer(col)),
      type_count ? static_cast<int64_t*>(SparsePointer(types)) : nullptr,
      static_cast<int64_t*>(part->data),
      static_cast<int64_t*>(status->data),
      nodes,
      col.NumElements(),
      k,
      type_count,
      static_cast<uint32_t>(recursive),
      static_cast<uint32_t>(volume),
      static_cast<uint32_t>(balance_edges)};

  // GKlib uses process-wide signal handlers. Partition calls may originate
  // from concurrent DGL workers sharing a device context.
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  MetisImage image;
  aclrtBinaryLoadOption option{};
  option.type = ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
  option.value.cpuKernelMode = 2;  // Load AI CPU ELF from memory.
  aclrtBinaryLoadOptions options{&option, 1};
  const auto load_error = aclrtBinaryLoadFromData(
      dgl_metis_image_start, dgl_metis_image_size, &options, &image.handle);
  CHECK_EQ(load_error, ACL_SUCCESS)
      << "METIS requires a CANN runtime and device with custom in-memory "
         "AI CPU ELF support. aclrtBinaryLoadFromData failed on NPU "
      << ctx.device_id;
  aclrtFuncHandle kernel;
  CheckSparseLaunch(
      aclrtRegisterCpuFunc(
          image.handle, "DglMetisPartition", "DglMetisPartition", &kernel),
      "register METIS");
  aclrtArgsHandle args;
  aclrtParamHandle value;
  CheckSparseLaunch(aclrtKernelArgsInit(kernel, &args), "init METIS arguments");
  CheckSparseLaunch(
      aclrtKernelArgsAppend(args, &param, sizeof(param), &value),
      "append METIS arguments");
  CheckSparseLaunch(aclrtKernelArgsFinalize(args), "finalize METIS arguments");
  const auto stream = runtime::getCurrentAscendStream();
  CheckSparseLaunch(
      aclrtLaunchKernelWithConfig(kernel, 1, stream, nullptr, args, nullptr),
      "launch METIS on AI CPU");
  CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize METIS");
  auto result = status.ToVector<int64_t>();
  CHECK_EQ(result[0], 1)
      << "METIS partitioning failed (input -2, memory -3, other -4)";
  return part;
}
}  // namespace
#endif  // DGL_ASCEND_METIS_IMAGE

DGL_REGISTER_GLOBAL("partition._CAPI_DGLMetisPartitionAscend")
    .set_body([](runtime::DGLArgs args, runtime::DGLRetValue* rv) {
#ifdef DGL_ASCEND_METIS_IMAGE
      HeteroGraphRef graph = args[0];
      *rv = Partition(
          graph.sptr(), args[1], args[2], args[3], args[4], args[5], args[6]);
#else
      LOG(FATAL) << "NPU METIS unavailable in this DGL build. "
                 << DGL_ASCEND_METIS_UNAVAILABLE;
#endif
    });
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
