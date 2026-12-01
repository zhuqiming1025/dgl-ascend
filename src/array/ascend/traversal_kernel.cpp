#include "adjacency_scan.h"
#include "kernel_operator.h"
#include "sparse_output_buffer.h"

using namespace AscendC;
namespace {
template <typename Id>
__aicore__ inline void RcmkDegrees(
    const __gm__ Id* ptr, const __gm__ Id* col, GM_ADDR degree, int64_t nodes) {
  const int64_t block = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t length = nodes / blocks, rest = nodes % blocks;
  const int64_t begin = block * length + (block < rest ? block : rest);
  const int64_t end = begin + length + (block < rest);
  TPipe pipe;
  dgl_ascend::AdjacencyScan<Id> scan;
  scan.Init(&pipe);
  SparseOutputBuffer<int64_t> output;
  output.Init(&pipe, degree, begin);
  for (int64_t u = begin; u < end; ++u) {
    const int64_t lo = ptr[u], hi = ptr[u + 1];
    // SciPy's structural degree counts a self-loop twice.
    output.Append(hi - lo + scan.Contains(col + lo, hi - lo, static_cast<Id>(u)));
  }
  output.Flush();
}

template <typename Id>
__aicore__ inline bool Higher(Id u, Id v, const __gm__ int64_t* degree) {
  return degree[u] > degree[v] || (degree[u] == degree[v] && u > v);
}

template <typename Id>
__aicore__ inline void SiftDown(
    __gm__ Id* heap, int64_t root, int64_t size, const __gm__ int64_t* degree) {
  const Id value = heap[root];
  while (root < size / 2) {
    int64_t child = 2 * root + 1;
    if (child + 1 < size && Higher(heap[child + 1], heap[child], degree))
      ++child;
    if (!Higher(heap[child], value, degree)) break;
    heap[root] = heap[child];
    root = child;
  }
  heap[root] = value;
}

template <typename Id>
__aicore__ inline void RcmkOrder(
    const __gm__ Id* ptr, const __gm__ Id* col, const __gm__ int64_t* degree,
    const __gm__ int64_t* seeds, __gm__ int32_t* seen, __gm__ Id* queue,
    int64_t nodes) {
  int64_t head = 0, tail = 0;
  for (int64_t s = 0; s < nodes; ++s) {
    const Id start = seeds[s];
    if (seen[start]) continue;
    seen[start] = 1;
    queue[tail++] = start;
    while (head < tail) {
      const int64_t u = queue[head++], begin = tail;
      for (int64_t e = ptr[u]; e < ptr[u + 1]; ++e) {
        const Id v = col[e];
        if (seen[v]) continue;
        seen[v] = 1;
        queue[tail++] = v;
      }
      // Sort only the newly discovered siblings, never the entire frontier.
      auto* neighbors = queue + begin;
      const int64_t count = tail - begin;
      for (int64_t i = count / 2; i > 0; --i)
        SiftDown(neighbors, i - 1, count, degree);
      for (int64_t i = count - 1; i > 0; --i) {
        const Id largest = neighbors[0];
        neighbors[0] = neighbors[i];
        neighbors[i] = largest;
        SiftDown(neighbors, 0, i, degree);
      }
    }
  }
  for (int64_t i = 0; i < nodes / 2; ++i) {
    const Id v = queue[i];
    queue[i] = queue[nodes - 1 - i];
    queue[nodes - 1 - i] = v;
  }
}

// Validate all row boundaries in parallel, including disconnected rows.
template <typename I>
__aicore__ inline void ValidateIndptr(
    const __gm__ I* ptr, GM_ADDR status, int64_t n, int64_t nnz) {
  const int64_t b = GetBlockIdx(), blocks = GetBlockNum();
  const int64_t len = n / blocks, rest = n % blocks;
  const int64_t begin = b * len + (b < rest ? b : rest);
  const int64_t end = begin + len + (b < rest);
  int32_t code = (begin == 0 && ptr[0] != 0) ? 1 : 0;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, dgl_ascend::kOrderBytes<I>);
  GlobalTensor<I> source;
  source.SetGlobalBuffer(const_cast<__gm__ I*>(ptr));
  if (!code && !dgl_ascend::Nondecreasing(source, begin, end, buffer.Get<uint8_t>())) code = 1;
  if (!code && end == n && ptr[end] != nnz) code = 2;
  SparseOutputBuffer<int32_t> out;
  out.Init(&pipe, status, b);
  out.Append(code);
  out.Flush();
}

template <typename I>
__aicore__ inline bool InsertVisited(__gm__ I* table, uint64_t mask, I v) {
  uint64_t mixed = static_cast<uint64_t>(v);
  mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
  uint64_t slot = (mixed ^ (mixed >> 31)) & mask;
  while (table[slot] != -1) {
    if (table[slot] == v) return false;
    slot = (slot + 1) & mask;
  }
  table[slot] = v;
  return true;
}

template <typename I>
__aicore__ inline void Bfs(
    const __gm__ I* ptr, const __gm__ I* col, const __gm__ I* eid,
    const __gm__ I* source, __gm__ I* visited, __gm__ I* queue,
    __gm__ I* ids, __gm__ int64_t* sections, __gm__ int64_t* state,
    int64_t n, int64_t seeds, int64_t capacity, int64_t slots, bool edges) {
  const uint64_t mask = slots - 1;
  int64_t head = 0, tail = seeds, depth = 0;
  int32_t code = 0;
  for (int64_t i = 0; i < seeds; ++i) {
    const I v = source[i];
    if (v < 0 || v >= n) { code = 3; break; }
    InsertVisited(visited, mask, v);
    // DGL emits repeated seeds in source order in the first node frontier.
    queue[i] = v;
  }
  while (!code && head < tail) {
    const int64_t end = tail;
    if (!edges || head > 0) sections[depth++] = end - head;
    while (!code && head < end) {
      const I u = queue[head++];
      const int64_t last = ptr[static_cast<int64_t>(u) + 1];
      for (int64_t i = ptr[u]; i < last; ++i) {
        const I v = col[i];
        if (v < 0 || v >= n) { code = 4; break; }
        if (!InsertVisited(visited, mask, v)) continue;
        if (tail == capacity) { code = -1; break; }
        if (edges) ids[tail - seeds] = eid ? eid[i] : static_cast<I>(i);
        queue[tail++] = v;
      }
    }
  }
  state[0] = code;
  state[1] = edges ? tail - seeds : tail;
  state[2] = depth;
  GlobalTensor<int64_t> result;
  result.SetGlobalBuffer(state);
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE,
                           DcciDst::CACHELINE_ALL>(result);
}

template <typename I>
__aicore__ inline void Topological(
    __gm__ I* ptr, __gm__ I* indices, __gm__ I* ids, __gm__ int64_t* sections,
    __gm__ int64_t* degrees, __gm__ int64_t* count, int64_t nodes) {
  for (I e = 0; e < ptr[nodes]; ++e) ++degrees[indices[e]];
  int64_t head = 0, tail = 0, depth = 0;
  for (int64_t i = 0; i < nodes; ++i)
    if (!degrees[i]) ids[tail++] = i;
  while (head < tail) {
    const int64_t end = tail;
    sections[depth++] = end - head;
    while (head < end) {
      const I u = ids[head++];
      for (I e = ptr[u]; e < ptr[u + 1]; ++e) {
        const I v = indices[e];
        if (--degrees[v] == 0) ids[tail++] = v;
      }
    }
  }
  *count = tail == nodes ? depth : -1;
}

template <typename I>
__aicore__ inline void Dfs(
    __gm__ I* ptr, __gm__ I* col, __gm__ I* eid, __gm__ I* source,
    __gm__ I* ids, __gm__ int64_t* tags, __gm__ int64_t* cursor,
    __gm__ int64_t* workspace, __gm__ int64_t* lengths, int64_t n,
    int64_t seeds, int flags) {
  // Each source has its own traversal. In the second pass cursor[step]
  // points to the next source's output slot in that frontier.
  auto visited = workspace;
  auto vertex = visited + n;
  auto next = vertex + n;
  for (int64_t s = 0; s < seeds; ++s) {
    const I start = source[s];
    if (start < 0 || start >= n) {
      lengths[s] = -1;
      continue;
    }
    int64_t top = 0, step = 0;
    vertex[0] = start;
    next[0] = ptr[start];
    visited[start] = s;
    while (top >= 0) {
      const I u = vertex[top];
      I e = next[top];
      int tag;
      if (e == ptr[u + 1]) {
        if (top == 0) break;
        --top;
        if (!(flags & 1)) continue;
        e = next[top] - 1;
        tag = 1;
      } else {
        ++next[top];
        const I v = col[e];
        if (visited[v] == s) {
          if (!(flags & 2)) continue;
          tag = 2;
        } else {
          visited[v] = s;
          vertex[++top] = v;
          next[top] = ptr[v];
          tag = 0;
        }
      }
      if (ids) {
        int64_t pos = cursor[step]++;
        ids[pos] = eid ? eid[e] : e;
        if (tags) tags[pos] = tag;
      }
      ++step;
    }
    lengths[s] = step;
  }
}
}  // namespace

extern "C" __global__ __aicore__ void topological_frontiers(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR ids, GM_ADDR sections, GM_ADDR degree,
    GM_ADDR count, int64_t nodes, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define TOPO(I)                                           \
  Topological(                                            \
      (__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)ids,     \
      (__gm__ int64_t*)sections, (__gm__ int64_t*)degree, \
      (__gm__ int64_t*)count, nodes)
  if (bits == 32)
    TOPO(int32_t);
  else
    TOPO(int64_t);
#undef TOPO
}

extern "C" __global__ __aicore__ void dfs_frontiers(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR source, GM_ADDR ids,
    GM_ADDR tags, GM_ADDR cursor, GM_ADDR work, GM_ADDR lengths, int64_t nodes,
    int64_t seeds, uint32_t bits, uint32_t flags) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define DFS(I)                                                           \
  Dfs((__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)eid, (__gm__ I*)source, \
      (__gm__ I*)ids, (__gm__ int64_t*)tags, (__gm__ int64_t*)cursor,    \
      (__gm__ int64_t*)work, (__gm__ int64_t*)lengths, nodes, seeds, flags)
  if (bits == 32)
    DFS(int32_t);
  else
    DFS(int64_t);
#undef DFS
}

extern "C" __global__ __aicore__ void bfs_validate_indptr(
    GM_ADDR ptr, GM_ADDR status, int64_t nodes, int64_t nnz, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (bits == 32) ValidateIndptr((__gm__ int32_t*)ptr, status, nodes, nnz);
  else ValidateIndptr((__gm__ int64_t*)ptr, status, nodes, nnz);
}

extern "C" __global__ __aicore__ void bfs_sparse(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR source, GM_ADDR visited,
    GM_ADDR queue, GM_ADDR ids, GM_ADDR sections, GM_ADDR state, int64_t nodes,
    int64_t seeds, int64_t capacity, int64_t slots, uint32_t bits, uint32_t edges) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define BFS(I) Bfs((__gm__ I*)ptr, (__gm__ I*)col, (__gm__ I*)eid,              \
                   (__gm__ I*)source, (__gm__ I*)visited, (__gm__ I*)queue,    \
                   (__gm__ I*)ids, (__gm__ int64_t*)sections,                  \
                   (__gm__ int64_t*)state, nodes, seeds, capacity, slots, edges)
  if (bits == 32) BFS(int32_t);
  else BFS(int64_t);
#undef BFS
}

extern "C" __global__ __aicore__ void rcmk_degrees(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR degree, int64_t n, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (bits == 32)
    RcmkDegrees((__gm__ int32_t*)ptr, (__gm__ int32_t*)col, degree, n);
  else
    RcmkDegrees((__gm__ int64_t*)ptr, (__gm__ int64_t*)col, degree, n);
}

extern "C" __global__ __aicore__ void rcmk_order(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR degree, GM_ADDR seeds, GM_ADDR seen,
    GM_ADDR queue, int64_t n, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define RCMK(I)                                                \
  RcmkOrder(                                                   \
      (__gm__ I*)ptr, (__gm__ I*)col, (__gm__ int64_t*)degree, \
      (__gm__ int64_t*)seeds, (__gm__ int32_t*)seen, (__gm__ I*)queue, n)
  if (bits == 32)
    RCMK(int32_t);
  else
    RCMK(int64_t);
#undef RCMK
}
