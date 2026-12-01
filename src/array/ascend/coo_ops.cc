/**
 * @file src/array/ascend/coo_ops.cc
 * @brief Ascend NPU implementations of COO operators.
 */
#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <dgl/array.h>
#include <limits>
#include <type_traits>
#include <vector>

#include "../array_op.h"
#include "sparse_structure.h"
#include "sparse_launch.h"
#include "coo_get_row_data_and_indices_tiling.h"
#include "../../runtime/workspace.h"

#ifdef DGL_USE_ASCEND
extern "C" uint32_t aclrtlaunch_coo_get_row_count_i32(
    uint32_t blockDim, aclrtStream stream, void* rows, void* count_slabs,
    void* tiling);

extern "C" uint32_t aclrtlaunch_coo_get_row_count_i64(
    uint32_t blockDim, aclrtStream stream, void* rows, void* count_slabs,
    void* tiling);

extern "C" uint32_t aclrtlaunch_coo_get_row_scatter_i32(
    uint32_t blockDim, aclrtStream stream, void* rows, void* cols, void* data,
    void* offsets, void* out_data, void* out_cols, void* tiling);

extern "C" uint32_t aclrtlaunch_coo_get_row_scatter_i64(
    uint32_t blockDim, aclrtStream stream, void* rows, void* cols, void* data,
    void* offsets, void* out_data, void* out_cols, void* tiling);

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
}  // namespace dgl
#endif

namespace dgl {
namespace aten {
namespace impl {
#ifdef DGL_USE_ASCEND

// COOGetRowNNZ Ascend implementation
// Defined in coo_get_row_nnz.cc

int64_t COOGetRowNNZAscend(COOMatrix coo, int64_t row);
NDArray COOGetRowNNZAscend(COOMatrix coo, NDArray rows);

namespace {

void CheckAcl(aclError error, const char* operation) {
  CHECK(error == ACL_SUCCESS) << operation << " failed with Ascend error code " << error;
}

}  // anonymous namespace

// =========================================================================
// COOSort_
// =========================================================================

template <>
void COOSort_<kDGLAscend, int32_t>(COOMatrix* coo, bool sort_column) {
  ascend::SortCOO(coo, sort_column);
}

template <>
void COOSort_<kDGLAscend, int64_t>(COOMatrix* coo, bool sort_column) {
  ascend::SortCOO(coo, sort_column);
}

// =========================================================================
// COOGetRowNNZ (scalar)
// =========================================================================

template <>
int64_t COOGetRowNNZ<kDGLAscend, int32_t>(COOMatrix coo, int64_t row) {
  return COOGetRowNNZAscend(coo, row);
}

template <>
int64_t COOGetRowNNZ<kDGLAscend, int64_t>(COOMatrix coo, int64_t row) {
  return COOGetRowNNZAscend(coo, row);
}

// =========================================================================
// COOGetRowNNZ (array)
// =========================================================================

template <>
NDArray COOGetRowNNZ<kDGLAscend, int32_t>(COOMatrix coo, NDArray rows) {
  return COOGetRowNNZAscend(coo, rows);
}

template <>
NDArray COOGetRowNNZ<kDGLAscend, int64_t>(COOMatrix coo, NDArray rows) {
  return COOGetRowNNZAscend(coo, rows);
}

// =========================================================================
// COOGetRowDataAndIndices
// =========================================================================

template <typename IdType>
std::pair<NDArray, NDArray> COOGetRowDataAndIndicesAscend(COOMatrix coo, int64_t row) {
  const bool hasData = COOHasData(coo);
  const int64_t nnz = coo.row->shape[0];
  const DGLContext ctx = coo.row->ctx;
  const uint8_t id_bits = coo.row->dtype.bits;
  if (nnz == 0) {
    return std::make_pair(NewIdArray(0, ctx, id_bits), NewIdArray(0, ctx, id_bits));
  }

  uint32_t blockDim = 1;
  int64_t coreCount = 0;
  const aclError core_status = aclrtGetDeviceInfo(
      ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &coreCount);
  if (core_status == ACL_SUCCESS && coreCount > 0 && coreCount <= 4096) {
    blockDim = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(nnz), static_cast<uint64_t>(coreCount)));
  }

  CheckAcl(aclrtSetDevice(ctx.device_id), "COOGetRowDataAndIndices set device");
  aclrtStream stream = dgl::runtime::getCurrentAscendStream();
  const size_t countBytes = static_cast<size_t>(blockDim) * kCooGetRowCountWords * sizeof(uint64_t);
  const size_t offsetBytes = (static_cast<size_t>(blockDim) + 1) * sizeof(uint64_t);
  auto* device = dgl::runtime::DeviceAPI::Get(ctx);
  dgl::runtime::Workspace<void> countsWorkspace(device, ctx, countBytes);
  dgl::runtime::Workspace<void> offsetsWorkspace(device, ctx, offsetBytes);
  dgl::runtime::Workspace<void> tilingWorkspace(device, ctx, sizeof(CooGetRowTiling<IdType>));

  void* countsDev = countsWorkspace.get();
  void* offsetsDev = offsetsWorkspace.get();
  void* tilingDev = tilingWorkspace.get();

  CooGetRowTiling<IdType> tilingHost{};
  tilingHost.nnz = nnz;
  tilingHost.targetRow = static_cast<IdType>(row);
  tilingHost.hasData = hasData ? 1U : 0U;
  CheckAcl(aclrtMemcpy(tilingDev, sizeof(CooGetRowTiling<IdType>), &tilingHost, sizeof(CooGetRowTiling<IdType>), ACL_MEMCPY_HOST_TO_DEVICE), "COOGetRowDataAndIndices tiling copy");
  
  uint32_t countLaunchError = ACL_SUCCESS;
  if (std::is_same<IdType, int32_t>::value) {
    countLaunchError = aclrtlaunch_coo_get_row_count_i32(blockDim, stream, ascend::SparsePointer(coo.row), countsDev, tilingDev);
  } else {
    countLaunchError = aclrtlaunch_coo_get_row_count_i64(blockDim, stream, ascend::SparsePointer(coo.row), countsDev, tilingDev);
  }
  CHECK(countLaunchError == ACL_SUCCESS) << "COOGetRowDataAndIndices count launch failed: " << countLaunchError;
  CheckAcl(aclrtSynchronizeStream(stream), "COOGetRowDataAndIndices count synchronization");

  const size_t countWords = static_cast<size_t>(blockDim) * kCooGetRowCountWords;
  std::vector<uint64_t> countsHost(countWords);
  CheckAcl(aclrtMemcpy(countsHost.data(), countBytes, countsDev, countBytes, ACL_MEMCPY_DEVICE_TO_HOST), "COOGetRowDataAndIndices count copy");

  std::vector<uint64_t> offsetsHost(static_cast<size_t>(blockDim) + 1, 0);
  uint64_t totalMatches = 0;
  for (uint32_t block = 0; block < blockDim; ++block) {
    const uint64_t count = countsHost[static_cast<size_t>(block) * kCooGetRowCountWords];
    totalMatches += count;
    offsetsHost[static_cast<size_t>(block) + 1] = totalMatches;
  }

  if (totalMatches == 0) {
    return std::make_pair(NewIdArray(0, ctx, id_bits), NewIdArray(0, ctx, id_bits));
  }

  NDArray data = NewIdArray(static_cast<int64_t>(totalMatches), ctx, id_bits);
  NDArray colIndices = NewIdArray(static_cast<int64_t>(totalMatches), ctx, id_bits);
  CheckAcl(aclrtMemcpy(offsetsDev, offsetBytes, offsetsHost.data(), offsetBytes, ACL_MEMCPY_HOST_TO_DEVICE), "COOGetRowDataAndIndices offsets copy");

  uint32_t scatterLaunchError = ACL_SUCCESS;
  if (std::is_same<IdType, int32_t>::value) {
    scatterLaunchError = aclrtlaunch_coo_get_row_scatter_i32(blockDim, stream, ascend::SparsePointer(coo.row), ascend::SparsePointer(coo.col), hasData ? ascend::SparsePointer(coo.data) : nullptr, offsetsDev, data->data, colIndices->data, tilingDev);
  } else {
    scatterLaunchError = aclrtlaunch_coo_get_row_scatter_i64(blockDim, stream, ascend::SparsePointer(coo.row), ascend::SparsePointer(coo.col), hasData ? ascend::SparsePointer(coo.data) : nullptr, offsetsDev, data->data, colIndices->data, tilingDev);
  }
  CHECK(scatterLaunchError == ACL_SUCCESS) << "COOGetRowDataAndIndices scatter launch failed: " << scatterLaunchError;
  CheckAcl(aclrtSynchronizeStream(stream), "COOGetRowDataAndIndices scatter synchronization");
  return std::make_pair(data, colIndices);
}

template <>
std::pair<NDArray, NDArray> COOGetRowDataAndIndices<kDGLAscend, int32_t>( COOMatrix coo, int64_t row) {
  return COOGetRowDataAndIndicesAscend<int32_t>(coo, row);
}

template <>
std::pair<NDArray, NDArray> COOGetRowDataAndIndices<kDGLAscend, int64_t>(COOMatrix coo, int64_t row) {
  return COOGetRowDataAndIndicesAscend<int64_t>(coo, row);
}

// =========================================================================
// COOSliceRows (start, end)
// =========================================================================

template <typename IdType>
COOMatrix COOSliceRows_Ascend(COOMatrix coo, int64_t start, int64_t end) {
  CSRMatrix csr = COOToCSR(coo);
  CSRMatrix sliced = CSRSliceRows<kDGLAscend, IdType>(csr, start, end);
  return CSRToCOO(sliced, false);
}

template <>
COOMatrix COOSliceRows<kDGLAscend, int32_t>(COOMatrix coo, int64_t start, int64_t end) {
  return COOSliceRows_Ascend<int32_t>(coo, start, end);
}

template <>
COOMatrix COOSliceRows<kDGLAscend, int64_t>(COOMatrix coo, int64_t start, int64_t end) {
  return COOSliceRows_Ascend<int64_t>(coo, start, end);
}

// =========================================================================
// COOSliceRows (rows)
// =========================================================================

template <typename IdType>
COOMatrix COOSliceRows_Ascend(COOMatrix coo, NDArray rows) {
  CSRMatrix csr = COOToCSR(coo);
  CSRMatrix sliced = CSRSliceRows<kDGLAscend, IdType>(csr, rows);
  return CSRToCOO(sliced, false);
}

template <>
COOMatrix COOSliceRows<kDGLAscend, int32_t>(COOMatrix coo, NDArray rows) {
  return COOSliceRows_Ascend<int32_t>(coo, rows);
}

template <>
COOMatrix COOSliceRows<kDGLAscend, int64_t>(COOMatrix coo, NDArray rows) {
  return COOSliceRows_Ascend<int64_t>(coo, rows);
}

// =========================================================================
// COOSliceMatrix
// =========================================================================

template <typename IdType>
COOMatrix COOSliceMatrix_Ascend(COOMatrix coo, NDArray rows, NDArray cols) {
  CSRMatrix csr = COOToCSR(coo);
  CSRMatrix sliced = CSRSliceMatrix<kDGLAscend, IdType>(csr, rows, cols);
  return CSRToCOO(sliced, false);
}

template <>
COOMatrix COOSliceMatrix<kDGLAscend, int32_t>(COOMatrix coo, NDArray rows, NDArray cols) {
  return COOSliceMatrix_Ascend<int32_t>(coo, rows, cols);
}

template <>
COOMatrix COOSliceMatrix<kDGLAscend, int64_t>(COOMatrix coo, NDArray rows, NDArray cols) {
  return COOSliceMatrix_Ascend<int64_t>(coo, rows, cols);
}

#endif  // DGL_USE_ASCEND

}  // namespace impl
}  // namespace aten
}  // namespace dgl
