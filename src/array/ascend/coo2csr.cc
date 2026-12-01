/**
 * Copyright (c) 2024 by Contributors
 * @file coo2csr.cc
 * @brief Ascend NPU implementation of COO -> CSR conversion.
 *
 * Counting sort on the NPU (ADR-0006): two kernel launches per row band
 * with a device-side exclusive scan in between —
 *
 *   count kernel:   per-block row histograms + min/max reductions
 *   prefix kernel:  exclusive scan of counts -> indptr
 *   scatter kernel: stable scatter of col/data in global edge order
 *
 * Large-row graphs use a stable on-device radix sort and parallel indptr
 * construction to avoid repeated scans over all edges for each row band.
 *
 * A preprocess cache (ADR-0004) keyed on the input tensors' identity
 * returns the previously computed CSR for repeated conversions of the
 * same graph — the common case in training loops. Cache entries hold
 * references to the input arrays, so a freed tensor's address can never
 * be mistaken for a new tensor's (allocator address reuse is safe), and
 * an LRU byte budget bounds memory held by dead graphs.
 */

#include <dgl/array.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "../array_op.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "../../runtime/ascend/host_memory.h"
#include "acl_attr_compat.h"

#include "coo2csr_tiling.h"
#include "sparse_launch.h"

#define ASCEND_CALL(func)                                   \
  {                                                         \
    aclError e = (func);                                    \
    CHECK(e == ACL_SUCCESS) << "Ascend Error, code: " << e; \
  }

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
}  // namespace dgl

extern "C" uint32_t aclrtlaunch_coo_to_csr_count_int32(
    uint32_t blockDim, aclrtStream stream, void* rows, void* counts,
    void* reduces, void* row_split, void* tiling);

extern "C" uint32_t aclrtlaunch_coo_to_csr_count_int64(
    uint32_t blockDim, aclrtStream stream, void* rows, void* counts,
    void* reduces, void* row_split, void* tiling);

extern "C" uint32_t aclrtlaunch_coo_to_csr_scatter_int32(
    uint32_t blockDim, aclrtStream stream, void* rows, void* cols, void* data,
    void* indptr, void* out_indices, void* out_data, void* row_split,
    void* tiling);

extern "C" uint32_t aclrtlaunch_coo_to_csr_scatter_int64(
    uint32_t blockDim, aclrtStream stream, void* rows, void* cols, void* data,
    void* indptr, void* out_indices, void* out_data, void* row_split,
    void* tiling);

extern "C" uint32_t aclrtlaunch_coo_to_csr_radix(
    uint32_t blocks, aclrtStream stream, void* rows, void* order, void* sorted,
    void* hist, int64_t nnz, uint32_t shift, uint32_t bits, uint32_t scatter);
extern "C" uint32_t aclrtlaunch_coo_to_csr_assemble(
    uint32_t blocks, aclrtStream stream, void* row, void* col, void* data,
    void* order, void* ptr, void* indices, void* eids, void* status,
    int64_t rows, int64_t cols, int64_t nnz, uint32_t bits);

namespace dgl {
namespace aten {
namespace impl {
namespace {

// ---------------------------------------------------------------------------
// Preprocess cache (ADR-0004).
// ---------------------------------------------------------------------------

struct CooToCsrCacheKey {
  int device_id;
  const void* row_ptr;
  const void* col_ptr;
  const void* data_ptr;
  int64_t num_rows;
  int64_t num_cols;
  int64_t nnz;
  uint8_t id_bits;
  bool has_data;
  bool row_sorted;
  bool col_sorted;

  bool operator==(const CooToCsrCacheKey& other) const {
    return device_id == other.device_id && row_ptr == other.row_ptr &&
           col_ptr == other.col_ptr && data_ptr == other.data_ptr &&
           num_rows == other.num_rows && num_cols == other.num_cols &&
           nnz == other.nnz && id_bits == other.id_bits &&
           has_data == other.has_data && row_sorted == other.row_sorted &&
           col_sorted == other.col_sorted;
  }
};

struct CooToCsrCacheKeyHash {
  size_t operator()(const CooToCsrCacheKey& k) const {
    size_t h = std::hash<int>{}(k.device_id);
    auto combine = [&h](size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    combine(std::hash<const void*>{}(k.row_ptr));
    combine(std::hash<const void*>{}(k.col_ptr));
    combine(std::hash<const void*>{}(k.data_ptr));
    combine(std::hash<int64_t>{}(k.num_rows));
    combine(std::hash<int64_t>{}(k.num_cols));
    combine(std::hash<int64_t>{}(k.nnz));
    combine(std::hash<uint8_t>{}(k.id_bits));
    combine(k.has_data ? 1 : 0);
    combine(k.row_sorted ? 2 : 0);
    combine(k.col_sorted ? 4 : 0);
    return h;
  }
};

struct CooToCsrCacheValue {
  CSRMatrix csr;           // holds indptr/indices/data output arrays
  NDArray row, col, data;  // input retention: pins the key's identity
  uint64_t last_used = 0;
  uint64_t bytes = 0;
};

// LRU byte budget for entries whose inputs are otherwise dead. The
// budget is deliberately modest relative to HBM (2GB on 64GB parts).
constexpr uint64_t kCacheBudgetBytes = 2ULL << 30;

// The counting kernel scans every edge per active block. For larger edge
// lists or sparse row spaces, parallel radix sorting scales with edge count.
constexpr int64_t kCountingMaxRows = 4096;
constexpr int64_t kCountingMaxEdges = 16384;

uint64_t NextCacheClock() {
  static std::atomic<uint64_t> clock{1};
  return clock.fetch_add(1, std::memory_order_relaxed);
}

// The cache is process-lifetime state. Its entries own NDArrays whose
// destructors call into the ACL runtime; at process exit, static
// destruction order is not guaranteed relative to the runtime's own
// singletons, which produced "pure virtual method called" aborts in
// spawned workers. Deliberately leak the containers (never destroyed);
// the OS reclaims everything at exit.
auto& CacheMap() {
  static auto* map = new std::unordered_map<
      CooToCsrCacheKey, std::shared_ptr<CooToCsrCacheValue>,
      CooToCsrCacheKeyHash>();
  return *map;
}
auto& CacheMutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

// Called with the mutex held. Device pointers and allocator state are
// process-specific: a fork()ed child (distributed-training workers fork
// after the parent has already converted graphs) inherits cache entries
// whose addresses are invalid in its address space. Detect the PID
// change on entry and drop the whole table.
void ResetCacheIfForked() {
  static std::atomic<pid_t> owner{0};
  const pid_t current = getpid();
  if (owner.load(std::memory_order_relaxed) != current) {
    CacheMap().clear();
    owner.store(current, std::memory_order_relaxed);
  }
}

uint64_t EstimateEntryBytes(const COOMatrix& coo, const CSRMatrix& csr) {
  const auto arr_bytes = [](const NDArray& a) {
    return a.defined() ? static_cast<uint64_t>(a.GetSize()) : 0;
  };
  // Inputs shared with a live graph are ~free; charging the full size
  // keeps the budget conservative for orphaned entries.
  return arr_bytes(coo.row) + arr_bytes(coo.col) + arr_bytes(coo.data) +
         arr_bytes(csr.indptr) + arr_bytes(csr.indices) + arr_bytes(csr.data);
}

// Evicts LRU entries until the budget is met. Called with the mutex held.
void EvictCacheLocked(uint64_t budget) {
  uint64_t total = std::accumulate(
      CacheMap().begin(), CacheMap().end(), uint64_t{0},
      [](uint64_t sum, const auto& kv) { return sum + kv.second->bytes; });
  while (total > budget && !CacheMap().empty()) {
    const auto victim = std::min_element(
        CacheMap().begin(), CacheMap().end(), [](const auto& a, const auto& b) {
          return a.second->last_used < b.second->last_used;
        });
    total -= victim->second->bytes;
    LOG(INFO) << "[Ascend][COOToCSR][Cache] evicting entry ("
              << victim->second->bytes << " bytes, LRU)";
    CacheMap().erase(victim);
  }
}

bool CacheDisabled() {
  static const bool disabled = []() {
    const char* env = std::getenv("DGL_COO2CSR_CACHE_DISABLE");
    return env != nullptr && env[0] == '1';
  }();
  return disabled;
}

// ---------------------------------------------------------------------------
// Counting-sort conversion (no cache).
// ---------------------------------------------------------------------------

uint32_t QueryVectorCoreCount(int device_id) {
  int64_t core_num = 0;
  aclError err =
      aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &core_num);
  if (err != ACL_SUCCESS || core_num <= 0 || core_num > 4096) {
    return kDefaultVectorCoreCount;
  }
  return static_cast<uint32_t>(core_num);
}

uint32_t QueryUbAvailableBytes(int device_id) {
  int64_t ub_bytes = 0;
  aclError err = aclrtGetDeviceInfo(
      device_id, ACL_DEV_ATTR_LOCAL_MEM_PER_VECTOR_CORE, &ub_bytes);
  if (err != ACL_SUCCESS ||
      ub_bytes <= static_cast<int64_t>(kUbReservedBytes) ||
      ub_bytes > (1 << 30)) {
    return kDefaultUbBytes - kUbReservedBytes;
  }
  return static_cast<uint32_t>(ub_bytes - kUbReservedBytes);
}

// Device workspaces shared across bands of one conversion.
struct BandWorkspaces {
  IdArray counts;
  uint32_t* reduces_dev = nullptr;
  uint32_t* row_split_dev = nullptr;
  CooToCsrTiling* tiling_dev = nullptr;

  void Allocate(int64_t num_rows, uint32_t block_dim, DGLContext ctx) {
    counts = NewIdArray(num_rows, ctx, 32);
    ASCEND_CALL(aclrtMalloc(
        reinterpret_cast<void**>(&reduces_dev),
        block_dim * kReduceWordsPerBlock * sizeof(uint32_t),
        ACL_MEM_MALLOC_HUGE_FIRST));
    ASCEND_CALL(aclrtMalloc(
        reinterpret_cast<void**>(&row_split_dev),
        (block_dim + 1) * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    ASCEND_CALL(aclrtMalloc(
        reinterpret_cast<void**>(&tiling_dev), sizeof(CooToCsrTiling),
        ACL_MEM_MALLOC_HUGE_FIRST));
  }
  void Free() {
    if (reduces_dev) ASCEND_CALL(aclrtFree(reduces_dev));
    if (row_split_dev) ASCEND_CALL(aclrtFree(row_split_dev));
    if (tiling_dev) ASCEND_CALL(aclrtFree(tiling_dev));
    reduces_dev = row_split_dev = nullptr;
    tiling_dev = nullptr;
  }
  // RAII backstop: ~10 throwing sites (ASCEND_CALL / CHECK) sit between
  // Allocate and the explicit Free on the success path; dmlc CHECK throws
  // in default DGL builds, so any of them would otherwise leak all four
  // device buffers. A partial-Allocate failure is covered too: already
  // allocated members are non-null here.
  ~BandWorkspaces() { Free(); }
  BandWorkspaces() = default;
  BandWorkspaces(const BandWorkspaces&) = delete;
  BandWorkspaces& operator=(const BandWorkspaces&) = delete;
};

// Even row-range split of one band across active blocks. row_split has
// active_blocks+1 entries; histogram weights are unknown before counting,
// so the split is by row count.
std::vector<uint32_t> BuildBandRowSplit(
    int64_t band_begin, int64_t band_end, uint32_t active_blocks) {
  const int64_t band_rows = band_end - band_begin;
  std::vector<uint32_t> split(active_blocks + 1, 0);
  for (uint32_t b = 0; b <= active_blocks; ++b) {
    const int64_t pos =
        band_begin + (band_rows * b + active_blocks - 1) / active_blocks;
    split[b] = static_cast<uint32_t>(std::min<int64_t>(pos, band_end));
  }
  return split;
}

template <typename IdType>
void LaunchCountKernel(
    uint32_t block_dim, aclrtStream stream, const void* rows,
    uint32_t* counts_dev, uint32_t* reduces_dev, uint32_t* row_split_dev,
    CooToCsrTiling* tiling_dev) {
  uint32_t rc = 0;
  if (std::is_same<IdType, int32_t>::value) {
    rc = aclrtlaunch_coo_to_csr_count_int32(
        block_dim, stream, const_cast<void*>(rows), counts_dev, reduces_dev,
        row_split_dev, tiling_dev);
  } else {
    rc = aclrtlaunch_coo_to_csr_count_int64(
        block_dim, stream, const_cast<void*>(rows), counts_dev, reduces_dev,
        row_split_dev, tiling_dev);
  }
  CHECK(rc == ACL_SUCCESS) << "coo_to_csr_count launch failed: " << rc;
}

template <typename IdType>
void LaunchScatterKernel(
    uint32_t block_dim, aclrtStream stream, const void* rows, const void* cols,
    const void* data, void* indptr, void* out_indices, void* out_data,
    uint32_t* row_split_dev, CooToCsrTiling* tiling_dev) {
  uint32_t rc = 0;
  if (std::is_same<IdType, int32_t>::value) {
    rc = aclrtlaunch_coo_to_csr_scatter_int32(
        block_dim, stream, const_cast<void*>(rows), const_cast<void*>(cols),
        const_cast<void*>(data), indptr, out_indices, out_data, row_split_dev,
        tiling_dev);
  } else {
    rc = aclrtlaunch_coo_to_csr_scatter_int64(
        block_dim, stream, const_cast<void*>(rows), const_cast<void*>(cols),
        const_cast<void*>(data), indptr, out_indices, out_data, row_split_dev,
        tiling_dev);
  }
  CHECK(rc == ACL_SUCCESS) << "coo_to_csr_scatter launch failed: " << rc;
}

// Each band writes a disjoint slice of the device histogram.
template <typename IdType>
void CountAllBands(
    const COOMatrix& coo, BandWorkspaces& ws, uint32_t block_dim,
    aclrtStream stream, uint32_t rows_per_band, uint64_t num_bands,
    int64_t num_rows) {
  for (uint64_t band = 0; band < num_bands; ++band) {
    const int64_t band_begin = band * rows_per_band;
    const int64_t band_end =
        std::min<int64_t>(band_begin + rows_per_band, num_rows);
    const uint32_t band_rows = static_cast<uint32_t>(band_end - band_begin);
    const uint32_t active_blocks = std::min<uint32_t>(block_dim, band_rows);
    // Upload the FULL table (block_dim+1 entries): idle blocks beyond
    // active_blocks read their own pair to see an empty range and exit.
    std::vector<uint32_t> row_split_host =
        BuildBandRowSplit(band_begin, band_end, active_blocks);
    row_split_host.resize(block_dim + 1, row_split_host.back());
    ASCEND_CALL(aclrtMemcpy(
        ws.row_split_dev, (block_dim + 1) * sizeof(uint32_t),
        row_split_host.data(), (block_dim + 1) * sizeof(uint32_t),
        ACL_MEMCPY_HOST_TO_DEVICE));

    LaunchCountKernel<IdType>(
        block_dim, stream, ascend::SparsePointer(coo.row),
        static_cast<uint32_t*>(ws.counts->data), ws.reduces_dev,
        ws.row_split_dev, ws.tiling_dev);
    ASCEND_CALL(aclrtSynchronizeStream(stream));

    std::vector<uint32_t> reduces_host(
        static_cast<size_t>(block_dim) * kReduceWordsPerBlock);
    ASCEND_CALL(aclrtMemcpy(
        reduces_host.data(),
        static_cast<size_t>(block_dim) * kReduceWordsPerBlock *
            sizeof(uint32_t),
        ws.reduces_dev,
        static_cast<size_t>(block_dim) * kReduceWordsPerBlock *
            sizeof(uint32_t),
        ACL_MEMCPY_DEVICE_TO_HOST));

    // A block whose observed [min, max] escapes its assigned range means
    // the kernel's filter logic broke.
    for (uint32_t b = 0; b < active_blocks; ++b) {
      const uint32_t lo = reduces_host[b * kReduceWordsPerBlock + 0];
      const uint32_t hi = reduces_host[b * kReduceWordsPerBlock + 1];
      if (lo == kReduceEmpty) continue;
      CHECK(lo >= row_split_host[b] && hi < row_split_host[b + 1])
          << "COOToCSR: count kernel range invariant violated";
    }

  }
}

CSRMatrix COOToCSRLarge(const COOMatrix& coo, NDArray indptr, NDArray indices,
                        NDArray data, aclrtStream stream) {
  const auto ctx = coo.row->ctx;
  const auto bits = coo.row->dtype.bits;
  const int64_t nnz = coo.row.NumElements();
  const uint32_t blocks = QueryVectorCoreCount(ctx.device_id);
  auto* row = ascend::SparsePointer(coo.row);
  void* order = nullptr;
  NDArray first, second, hist;
  if (!coo.row_sorted && nnz > 1) {
    // Sort positions, preserving original EIDs even for duplicate coordinates.
    // Only the bits that address valid row IDs are needed for the radix passes.
    const uint32_t sort_blocks = std::min<int64_t>(blocks, nnz);
    hist = NewIdArray(sort_blocks * kCooRadixBins, ctx, 64);
    first = NewIdArray(nnz, ctx, bits);
    second = NewIdArray(nnz, ctx, bits);
    void* next = first->data;
    const uint64_t last_row = coo.num_rows > 0 ? coo.num_rows - 1 : 0;
    for (uint32_t shift = 0; (last_row >> shift) != 0;) {
      for (uint32_t scatter = 0; scatter < 2; ++scatter) {
        ASCEND_CALL(aclrtlaunch_coo_to_csr_radix(
            sort_blocks, stream, row, order, next, hist->data, nnz, shift,
            bits, scatter));
      }
      order = next;
      next = next == first->data ? second->data : first->data;
      if (shift >= 64 - kCooRadixBits) break;
      shift += kCooRadixBits;
    }
  }
  auto status = NewIdArray(blocks, ctx, 32);
  ASCEND_CALL(aclrtlaunch_coo_to_csr_assemble(
      blocks, stream, row, ascend::SparsePointer(coo.col),
      COOHasData(coo) ? ascend::SparsePointer(coo.data) : nullptr,
      order, indptr->data, indices->data, data->data, status->data,
      coo.num_rows, coo.num_cols, nnz, bits));
  ASCEND_CALL(aclrtSynchronizeStream(stream));
  auto errors = status.ToVector<int32_t>();
  CHECK(std::all_of(errors.begin(), errors.end(), [](int32_t x) { return x == 0; }))
      << "COOToCSR: invalid row/column IDs or inconsistent row_sorted flag";
  return CSRMatrix(coo.num_rows, coo.num_cols, indptr, indices, data, coo.col_sorted);
}

template <typename IdType>
CSRMatrix COOToCSRCountingSort(const COOMatrix& coo) {
  const DGLContext ctx = coo.row->ctx;
  const int64_t nnz = coo.row->shape[0];
  const int64_t num_rows = coo.num_rows;
  CHECK_NO_OVERFLOW(coo.row->dtype, nnz);

  CHECK_EQ(coo.col.NumElements(), nnz);
  if (COOHasData(coo)) CHECK_EQ(coo.data.NumElements(), nnz);
  aclrtStream stream = dgl::runtime::getCurrentAscendStream();
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));

  NDArray indptr;
  NDArray indices = NDArray::Empty({nnz}, coo.col->dtype, ctx);
  // The CSR data array is always freshly allocated: the scatter kernel
  // streams the input col/data arrays chunk-by-chunk while writing the
  // reordered output, so aliasing the input data buffer (as the input
  // row-major order differs from the output CSR order for unsorted COO)
  // would let already-written regions overwrite input chunks not yet
  // read. The dtype matches the CPU path's ret_data (id dtype; the CPU
  // reference reads/writes data through IdType pointers as well).
  const bool has_data = aten::COOHasData(coo);
  NDArray data = NDArray::Empty({nnz}, coo.row->dtype, ctx);

  if (nnz == 0) {
    indptr = NewIdArray(num_rows + 1, ctx, coo.row->dtype.bits);
    ASCEND_CALL(aclrtMemset(
        indptr->data, (num_rows + 1) * sizeof(IdType), 0,
        (num_rows + 1) * sizeof(IdType)));
    return CSRMatrix(
        num_rows, coo.num_cols, indptr, indices, data, coo.col_sorted);
  }

  CHECK_GT(num_rows, 0);
  CHECK_GT(coo.num_cols, 0);
  if (coo.row_sorted || num_rows > kCountingMaxRows || nnz > kCountingMaxEdges) {
    indptr = NewIdArray(num_rows + 1, ctx, coo.row->dtype.bits);
    return COOToCSRLarge(coo, indptr, indices, data, stream);
  }
  const uint32_t block_dim = QueryVectorCoreCount(ctx.device_id);
  const uint32_t ub_available = QueryUbAvailableBytes(ctx.device_id);

  // Row-band sizing: one band must fit (band_rows histogram words + the
  // stream chunk minimum) in a block's UB, and the cursor array of the
  // scatter pass (band_rows * sizeof(IdType)) likewise.
  CHECK(num_rows <= 0xFFFFFFFFLL)
      << "COOToCSR: num_rows " << num_rows
      << " exceeds uint32 addressing used by the counting-sort kernels";
  const uint32_t min_chunk_elems = 16;  // keep DMA efficiency sane
  const uint32_t hist_guard =
      ub_available - 2 * min_chunk_elems * sizeof(IdType);
  const uint32_t max_rows_per_band =
      std::max<uint32_t>(hist_guard / sizeof(uint32_t), 1);
  const uint32_t rows_per_band =
      std::min<uint32_t>(static_cast<uint32_t>(num_rows), max_rows_per_band);
  const uint64_t num_bands =
      (static_cast<uint64_t>(num_rows) + rows_per_band - 1) / rows_per_band;

  BandWorkspaces ws;
  ws.Allocate(num_rows, block_dim, ctx);

  CooToCsrTiling tiling_host;
  tiling_host.nnz = nnz;
  tiling_host.num_rows = static_cast<uint32_t>(num_rows);
  tiling_host.ub_available = ub_available;
  tiling_host.has_data = has_data ? 1 : 0;
  ASCEND_CALL(aclrtMemcpy(
      ws.tiling_dev, sizeof(CooToCsrTiling), &tiling_host,
      sizeof(CooToCsrTiling), ACL_MEMCPY_HOST_TO_DEVICE));

  CountAllBands<IdType>(coo, ws, block_dim, stream, rows_per_band, num_bands,
                         num_rows);
  indptr = aten::CumSum(aten::AsNumBits(ws.counts, coo.row->dtype.bits), true);
  CHECK_EQ(aten::IndexSelect<int64_t>(indptr, num_rows), nnz)
      << "COOToCSR: row ids outside [0, num_rows) detected";

  for (uint64_t band = 0; band < num_bands; ++band) {
    const int64_t band_begin = band * rows_per_band;
    const int64_t band_end =
        std::min<int64_t>(band_begin + rows_per_band, num_rows);
    const uint32_t band_rows = static_cast<uint32_t>(band_end - band_begin);
    const uint32_t active_blocks = std::min<uint32_t>(block_dim, band_rows);
    // Full-table upload for idle-block early exit (see count pass).
    std::vector<uint32_t> row_split_host =
        BuildBandRowSplit(band_begin, band_end, active_blocks);
    row_split_host.resize(block_dim + 1, row_split_host.back());
    ASCEND_CALL(aclrtMemcpy(
        ws.row_split_dev, (block_dim + 1) * sizeof(uint32_t),
        row_split_host.data(), (block_dim + 1) * sizeof(uint32_t),
        ACL_MEMCPY_HOST_TO_DEVICE));

    LaunchScatterKernel<IdType>(
        block_dim, stream, ascend::SparsePointer(coo.row), ascend::SparsePointer(coo.col),
        has_data ? ascend::SparsePointer(coo.data) : nullptr, indptr->data, indices->data,
        data->data, ws.row_split_dev, ws.tiling_dev);
    ASCEND_CALL(aclrtSynchronizeStream(stream));
  }

  ws.Free();

  return CSRMatrix(num_rows, coo.num_cols, indptr, indices, data, coo.col_sorted);
}

}  // anonymous namespace

template <DGLDeviceType XPU, typename IdType>
CSRMatrix COOToCSR(COOMatrix coo) {
  CHECK(coo.row->ctx.device_type == kDGLAscend)
      << "Expected Ascend device context";
  ASCEND_CALL(aclrtSetDevice(coo.row->ctx.device_id));

  // Cached inputs are retained until eviction. A pinned CPU graph must
  // release its device mapping after each launch so another NPU can use it.
  if (!CacheDisabled() && !runtime::IsAscendMappedArray(coo.row) &&
      !runtime::IsAscendMappedArray(coo.col) &&
      !runtime::IsAscendMappedArray(coo.data)) {
    CooToCsrCacheKey key{coo.row->ctx.device_id,
                         ascend::SparsePointer(coo.row),
                         ascend::SparsePointer(coo.col),
                         aten::COOHasData(coo) ? ascend::SparsePointer(coo.data) : nullptr,
                         coo.num_rows,
                         coo.num_cols,
                         coo.row->shape[0],
                         coo.row->dtype.bits,
                         aten::COOHasData(coo),
                         coo.row_sorted,
                         coo.col_sorted};
    {
      std::lock_guard<std::mutex> lock(CacheMutex());
      ResetCacheIfForked();
      auto it = CacheMap().find(key);
      if (it != CacheMap().end()) {
        it->second->last_used = NextCacheClock();
        return it->second->csr;
      }
    }

    CSRMatrix csr = COOToCSRCountingSort<IdType>(coo);

    auto value = std::make_shared<CooToCsrCacheValue>();
    value->csr = csr;
    value->row = coo.row;
    value->col = coo.col;
    if (aten::COOHasData(coo)) value->data = coo.data;
    value->last_used = NextCacheClock();
    value->bytes = EstimateEntryBytes(coo, csr);
    if (value->bytes <= kCacheBudgetBytes) {
      std::lock_guard<std::mutex> lock(CacheMutex());
      ResetCacheIfForked();
      auto [it, inserted] = CacheMap().emplace(key, value);
      if (inserted) {
        EvictCacheLocked(kCacheBudgetBytes);
      } else {
        it->second->last_used = value->last_used;  // concurrent duplicate
      }
    }
    return csr;
  }
  return COOToCSRCountingSort<IdType>(coo);
}

template CSRMatrix COOToCSR<kDGLAscend, int32_t>(COOMatrix coo);
template CSRMatrix COOToCSR<kDGLAscend, int64_t>(COOMatrix coo);

}  // namespace impl
}  // namespace aten
}  // namespace dgl

#else  // !DGL_USE_ASCEND

namespace dgl {
namespace aten {
namespace impl {

template <DGLDeviceType XPU, typename IdType>
CSRMatrix COOToCSR(COOMatrix coo) {
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
}

template CSRMatrix COOToCSR<kDGLAscend, int32_t>(COOMatrix coo);
template CSRMatrix COOToCSR<kDGLAscend, int64_t>(COOMatrix coo);

}  // namespace impl
}  // namespace aten
}  // namespace dgl

#endif  // DGL_USE_ASCEND
