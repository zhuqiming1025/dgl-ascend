#include "fp64_arithmetic.h"
#include "point_search_tiling.h"
#include "sparse_output_buffer.h"
#include "kernel_operator_cache_intf.h"

using namespace AscendC;

namespace {
template <typename T>
__aicore__ inline void FlushScalar(__gm__ T* ptr) {
  GlobalTensor<T> gm;
  gm.SetGlobalBuffer(ptr);
  DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(gm);
}

// A single seed copied from DGL's per-thread RNG determines the device
// permutation. Rejection removes the bias of reducing a random word modulo n.
struct PointRandom {
  uint64_t state;
  __aicore__ inline uint64_t Next() {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  __aicore__ inline uint64_t Below(uint64_t n) {
    const uint64_t low = -n % n;
    uint64_t v;
    do { v = Next(); } while (v < low);
    return v % n;
  }
};

template <typename Id, typename T>
struct NeighborList {
  __gm__ Id* ids;
  __gm__ T* distances;
  int64_t k, size;
  // Track the worst retained item at the root. Smaller IDs break ties.
  __aicore__ inline bool Better(T a, Id x, T b, Id y) {
    return a < b || (a == b && x < y);
  }
  __aicore__ inline bool Insert(Id id, T dist, bool unique) {
    if (size == k && !Better(dist, id, distances[0], ids[0])) return false;
    if (unique) {
      for (int64_t i = 0; i < size; ++i)
        if (ids[i] == id) return false;
    }
    int64_t slot;
    if (size < k) {
      slot = size++;
      while (slot > 0) {
        const int64_t parent = (slot - 1) / 2;
        if (!Better(distances[parent], ids[parent], dist, id)) break;
        ids[slot] = ids[parent];
        distances[slot] = distances[parent];
        slot = parent;
      }
    } else {
      slot = 0;
      while (2 * slot + 1 < size) {
        int64_t child = 2 * slot + 1;
        if (child + 1 < size && Better(distances[child], ids[child],
                                       distances[child + 1], ids[child + 1]))
          ++child;
        if (!Better(dist, id, distances[child], ids[child])) break;
        ids[slot] = ids[child];
        distances[slot] = distances[child];
        slot = child;
      }
    }
    ids[slot] = id;
    distances[slot] = dist;
    return true;
  }
};

template <typename T>
struct CachedQuery {
  static constexpr uint32_t capacity = 512;
  TBuf<TPosition::VECCALC> buffer;
  LocalTensor<T> queryTile, candidateTile, scratch, reduced;
  GlobalTensor<T> query;
  int64_t width;
  __aicore__ inline void Init(TPipe* pipe) {
    const uint32_t tiles = sizeof(T) == 4 ? 4 : 3;
    pipe->InitBuffer(buffer, tiles * capacity * sizeof(T));
    queryTile = buffer.Get<T>();
    candidateTile = queryTile[capacity];
    reduced = queryTile[2 * capacity];
    if constexpr (sizeof(T) == 4) scratch = queryTile[3 * capacity];
  }
  __aicore__ inline void Read(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
    DataCopyPad(dst, src,
                DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
  }
  __aicore__ inline void Set(const __gm__ T* point, int64_t size) {
    width = size;
    query.SetGlobalBuffer(const_cast<__gm__ T*>(point));
    if (width && width <= capacity) Read(queryTile, query, static_cast<uint32_t>(width));
  }
  __aicore__ inline T DistanceTo(const __gm__ T* other) {
    T sum = 0;
    GlobalTensor<T> candidate;
    candidate.SetGlobalBuffer(const_cast<__gm__ T*>(other));
    for (int64_t d = 0; d < width; d += capacity) {
      const uint32_t n = width - d < capacity ? static_cast<uint32_t>(width - d) : capacity;
      if (width > capacity) Read(queryTile, query[d], n);
      Read(candidateTile, candidate[d], n);
      if constexpr (sizeof(T) == 4) {
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Sub(candidateTile, candidateTile, queryTile, n);
        PipeBarrier<PIPE_V>();
        Mul(candidateTile, candidateTile, candidateTile, n);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduced, candidateTile, scratch, n);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        sum += reduced.GetValue(0);
      } else {
        // Preserve binary64 even on AIV targets without native FP64 vector arithmetic.
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        for (uint32_t i = 0; i < n; ++i) {
          const auto diff = SubFp64Bits(candidateTile.GetValue(i), queryTile.GetValue(i));
          sum = AddFp64Bits(sum, MulFp64Bits(diff, diff));
        }
      }
    }
    return sum;
  }
  // For low-dimensional clouds, reduce across coordinates in register order
  // while vector lanes process distinct candidates. This amortizes one DMA
  // over up to 64 points and preserves the coordinate summation order.
  __aicore__ inline uint32_t Batch(const __gm__ T* other, int64_t remaining) {
    if constexpr (sizeof(T) == 4) {
      if (width > 0 && width <= 16 && remaining >= 8) {
        uint32_t n = remaining < 64 ? static_cast<uint32_t>(remaining) : 64;
        if (n > capacity / width) n = capacity / width;
        GlobalTensor<T> source;
        source.SetGlobalBuffer(const_cast<__gm__ T*>(other));
        Read(candidateTile, source, n * width);
        auto offsets = scratch.template ReinterpretCast<int32_t>();
        auto coordinate = reduced[64];
        CreateVecIndex(offsets, int32_t{0}, n);
        PipeBarrier<PIPE_V>();
        Muls(offsets, offsets, static_cast<int32_t>(width * sizeof(float)), n);
        Duplicate(reduced, 0.0f, n);
        PipeBarrier<PIPE_ALL>();  // Includes the cached query read on the scalar pipeline.
        for (int64_t d = 0; d < width; ++d) {
          Gather(coordinate, candidateTile, offsets.template ReinterpretCast<uint32_t>(), 0, n);
          PipeBarrier<PIPE_V>();
          Adds(coordinate, coordinate, -queryTile.GetValue(d), n);
          Adds(offsets, offsets, int32_t{4}, n);
          PipeBarrier<PIPE_V>();
          Mul(coordinate, coordinate, coordinate, n);
          PipeBarrier<PIPE_V>();
          Add(reduced, reduced, coordinate, n);
          PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        return n;
      }
    }
    const T d = DistanceTo(other);
    reduced.SetValue(0, d);
    return 1;
  }

};

template <typename Id, typename T>
__aicore__ inline void ExactKnn(
    const __gm__ T* data, const __gm__ Id* dataOffsets, const __gm__ T* query,
    const __gm__ Id* queryOffsets, GM_ADDR output, GM_ADDR workspace,
    const __gm__ PointSearchTiling& t) {
  const int64_t chunk = (t.queryRows - 1) / GetBlockNum() + 1;
  const int64_t begin = chunk * GetBlockIdx();
  if (begin >= t.queryRows) return;
  const int64_t end = begin + chunk < t.queryRows ? begin + chunk : t.queryRows;
  const int64_t stride = ((t.k + 15) / 16) * 16;
  auto* base = reinterpret_cast<__gm__ uint64_t*>(workspace) + GetBlockIdx() * 2 * stride;
  NeighborList<Id, T> list{reinterpret_cast<__gm__ Id*>(base),
                           reinterpret_cast<__gm__ T*>(base + stride), t.k, 0};
  int64_t b = 0;
  TPipe pipe;
  CachedQuery<T> cached;
  cached.Init(&pipe);
  SparseOutputBuffer<Id> centers, neighbors;
  centers.Init(&pipe, output, begin * t.k);
  neighbors.Init(&pipe, output, (t.queryRows + begin) * t.k);
  for (int64_t q = begin; q < end; ++q) {
    while (queryOffsets[b + 1] <= q) ++b;
    list.size = 0;
    cached.Set(query + q * t.width, t.width);
    for (int64_t p = dataOffsets[b]; p < dataOffsets[b + 1];) {
      const uint32_t count = cached.Batch(data + p * t.width, dataOffsets[b + 1] - p);
      for (uint32_t i = 0; i < count; ++i) list.Insert(p + i, cached.reduced.GetValue(i), false);
      p += count;
    }
    centers.AppendRepeated(static_cast<Id>(q), t.k);
    for (int64_t i = 0; i < t.k; ++i) {
      neighbors.Append(list.ids[i]);
    }
  }
  centers.Flush();
  neighbors.Flush();
  FlushScalar(base);
}

template <typename Id, typename T>
__aicore__ inline void Farthest(
    const __gm__ T* points, const __gm__ Id* start, GM_ADDR output, GM_ADDR dist, GM_ADDR workspace,
    const __gm__ PointSearchTiling& t) {
  const int64_t n = t.dataRows / t.batches;
  // This workspace is private to the core and reused for all of its batches.
  const int64_t stride = ((n + 15) / 16) * 16;
  auto* nearest = reinterpret_cast<__gm__ T*>(workspace) + GetBlockIdx() * stride;
  const int64_t chunk = (t.batches - 1) / GetBlockNum() + 1;
  const int64_t begin = chunk * GetBlockIdx();
  if (begin >= t.batches) return;
  const int64_t end = begin + chunk < t.batches ? begin + chunk : t.batches;
  TPipe pipe;
  CachedQuery<T> cached;
  cached.Init(&pipe);
  SparseOutputBuffer<Id> samples;
  SparseOutputBuffer<T> minDist;
  if (t.k > 1) minDist.Init(&pipe, dist, begin * n);
  samples.Init(&pipe, output, begin * t.k);
  for (int64_t b = begin; b < end; ++b) {
    Id selected = start[b];
    samples.Append(selected);
    const auto* batch = points + b * n * t.width;
    for (int64_t step = 1; step < t.k; ++step) {
      cached.Set(batch + static_cast<int64_t>(selected) * t.width, t.width);
      Id best = 0;
      for (int64_t j = 0; j < n;) {
        const uint32_t count = cached.Batch(batch + j * t.width, n - j);
        for (uint32_t i = 0; i < count; ++i) {
          const auto d = cached.reduced.GetValue(i);
          if (step == 1 || d < nearest[j + i]) nearest[j + i] = d;
          if (nearest[best] < nearest[j + i]) best = j + i;
        }
        j += count;
      }
      selected = best;
      samples.Append(selected);
    }
    if (t.k > 1) for (int64_t j = 0; j < n; ++j) minDist.Append(nearest[j]);
  }
  if (t.k > 1) minDist.Flush();
  samples.Flush();
  FlushScalar(nearest);
}

template <typename Id>
__aicore__ inline bool Contains(const __gm__ Id* items, int64_t size, Id id) {
  for (int64_t i = 0; i < size; ++i) if (items[i] == id) return true;
  return false;
}

template <typename Id>
__aicore__ inline void Candidate(
    __gm__ Id* candidates, __gm__ int64_t* counts, int64_t point, int64_t cap,
    Id candidate, PointRandom& rng) {
  const int64_t seen = counts[point];
  auto* list = candidates + point * cap;
  if (Contains(list, seen < cap ? seen : cap, candidate)) return;
  const int64_t slot = seen < cap ? seen : static_cast<int64_t>(rng.Below(seen + 1));
  if (slot < cap) list[slot] = candidate;
  counts[point] = seen + 1;
}

template <typename Id, typename T>
__aicore__ inline void Descent(
    const __gm__ T* points, const __gm__ Id* offsets, GM_ADDR output, GM_ADDR scratch,
    const __gm__ PointSearchTiling& t) {
  const int64_t cap = t.candidates < t.k ? t.candidates : t.k;
  const int64_t chunk = (t.batches - 1) / GetBlockNum() + 1;
  const int64_t begin = chunk * GetBlockIdx();
  if (begin >= t.batches) return;
  const int64_t end = begin + chunk < t.batches ? begin + chunk : t.batches;
  TPipe pipe;
  CachedQuery<T> cached;
  cached.Init(&pipe);
  SparseOutputBuffer<Id> centers, neighbors;
  centers.Init(&pipe, output, static_cast<int64_t>(offsets[begin]) * t.k);
  neighbors.Init(&pipe, output, (t.dataRows + offsets[begin]) * t.k);

  for (int64_t b = begin; b < end; ++b) {
    const int64_t first = offsets[b], n = static_cast<int64_t>(offsets[b + 1]) - first;
    if (!n) continue;
    const int64_t words = 2 * t.k + cap + 1;
    const int64_t base = ((first * words + 8 * b + 7) / 8) * 8;
    auto* data = reinterpret_cast<__gm__ uint64_t*>(scratch) + base;
    auto* ids = reinterpret_cast<__gm__ Id*>(data);
    auto* distances = reinterpret_cast<__gm__ T*>(data + n * t.k);
    auto* candidates = reinterpret_cast<__gm__ Id*>(data + n * 2 * t.k);
    auto* counts = reinterpret_cast<__gm__ int64_t*>(data + n * (2 * t.k + cap));
    auto* batch = points + first * t.width;
    PointRandom rng{t.seed + static_cast<uint64_t>(b)};

    // Floyd sampling initializes each point with k distinct neighbors.
    for (int64_t q = 0; q < n; ++q) {
      NeighborList<Id, T> list{ids + q * t.k, distances + q * t.k, t.k, 0};
      cached.Set(batch + q * t.width, t.width);
      for (int64_t j = n - t.k; j < n; ++j) {
        Id p = static_cast<Id>(rng.Below(j + 1));
        if (Contains(list.ids, list.size, p)) p = static_cast<Id>(j);
        list.Insert(p, cached.DistanceTo(batch + static_cast<int64_t>(p) * t.width), false);
      }
    }
    for (int iter = 0; cap && iter < t.iterations; ++iter) {
      for (int64_t q = 0; q < n; ++q) counts[q] = 0;
      // Sample both forward and reverse neighborhoods for each pivot. Finish
      // this snapshot before updating any list so iteration order is stable.
      for (int64_t q = 0; q < n; ++q) {
        for (int64_t j = 0; j < t.k; ++j) {
          const Id p = ids[q * t.k + j];
          Candidate(candidates, counts, q, cap, p, rng);
          Candidate(candidates, counts, p, cap, static_cast<Id>(q), rng);
        }
      }
      int64_t updates = 0;
      for (int64_t pivot = 0; pivot < n; ++pivot) {
        const int64_t size = counts[pivot] < cap ? counts[pivot] : cap;
        for (int64_t j = 0; j < size; ++j) {
          const Id q = candidates[pivot * cap + j];
          NeighborList<Id, T> qList{ids + static_cast<int64_t>(q) * t.k,
                                    distances + static_cast<int64_t>(q) * t.k, t.k, t.k};
          cached.Set(batch + static_cast<int64_t>(q) * t.width, t.width);
          for (int64_t h = j; h < size; ++h) {
            const Id p = candidates[pivot * cap + h];
            const T d = cached.DistanceTo(batch + static_cast<int64_t>(p) * t.width);
            updates += qList.Insert(p, d, true);
            if (p != q) {
              NeighborList<Id, T> pList{ids + static_cast<int64_t>(p) * t.k,
                                        distances + static_cast<int64_t>(p) * t.k, t.k, t.k};
              updates += pList.Insert(q, d, true);
            }
          }
        }
      }
      if (!updates || static_cast<float>(updates) < t.delta * static_cast<float>(n * t.k)) break;
    }
    for (int64_t q = 0; q < n; ++q) {
      centers.AppendRepeated(static_cast<Id>(first + q), t.k);
      for (int64_t j = 0; j < t.k; ++j) {
        neighbors.Append(static_cast<Id>(first + ids[q * t.k + j]));
      }
    }
    FlushScalar(data);
  }
  centers.Flush();
  neighbors.Flush();
}

template <typename Id>
__aicore__ inline void CheckPointInput(
    const __gm__ Id* x, const __gm__ Id* y, GM_ADDR status, const __gm__ PointSearchTiling& t) {
  bool valid = true;
  if (t.task == PointTask::FPS) {
    const int64_t n = t.dataRows / t.batches;
    for (int64_t b = 0; b < t.batches; ++b) valid = valid && x[b] >= 0 && x[b] < n;
  } else {
    valid = x[0] == 0 && y[0] == 0 && x[t.batches] == t.dataRows && y[t.batches] == t.queryRows;
    for (int64_t b = 0; b < t.batches; ++b)
      valid = valid && x[b] >= 0 && x[b] <= x[b + 1] && y[b] >= 0 && y[b] <= y[b + 1] &&
              (y[b] == y[b + 1] || static_cast<int64_t>(x[b + 1]) - x[b] >= t.k);
  }
  TPipe pipe;
  SparseOutputBuffer<int64_t> result;
  result.Init(&pipe, status, 0);
  result.Append(valid ? 0 : -1);
  result.Flush();
}

template <typename Id, typename T>
__aicore__ inline void Search(
    GM_ADDR x, GM_ADDR xo, GM_ADDR y, GM_ADDR yo, GM_ADDR output, GM_ADDR workspace,
    const __gm__ PointSearchTiling& t) {
  const auto* data = reinterpret_cast<const __gm__ T*>(x);
  const auto* offsets = reinterpret_cast<const __gm__ Id*>(xo);
  if (t.task == PointTask::FPS)
    Farthest<Id, T>(data, offsets, output, y, workspace, t);
  else if (t.task == PointTask::NNDescent)
    Descent<Id, T>(data, offsets, output, workspace, t);
  else
    ExactKnn<Id,T>(data, offsets, reinterpret_cast<const __gm__ T*>(y),
                   reinterpret_cast<const __gm__ Id*>(yo), output, workspace, t);
}

}  // namespace

extern "C" __global__ __aicore__ void point_search(
    GM_ADDR x, GM_ADDR xo, GM_ADDR y, GM_ADDR yo, GM_ADDR output, GM_ADDR workspace,
    GM_ADDR status, GM_ADDR tiling, uint32_t validate, uint32_t idBits, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& t = *reinterpret_cast<const __gm__ PointSearchTiling*>(tiling);
  if (validate) {
    if (idBits == 32) CheckPointInput(reinterpret_cast<const __gm__ int32_t*>(xo),
                                      reinterpret_cast<const __gm__ int32_t*>(yo), status, t);
    else CheckPointInput(reinterpret_cast<const __gm__ int64_t*>(xo),
                         reinterpret_cast<const __gm__ int64_t*>(yo), status, t);
    return;
  }
  if (*reinterpret_cast<const __gm__ int64_t*>(status)) return;
  if (idBits == 32) {
    if (bits == 32) Search<int32_t, float>(x, xo, y, yo, output, workspace, t);
    else Search<int32_t, uint64_t>(x, xo, y, yo, output, workspace, t);
  } else {
    if (bits == 32) Search<int64_t, float>(x, xo, y, yo, output, workspace, t);
    else Search<int64_t, uint64_t>(x, xo, y, yo, output, workspace, t);
  }
}
