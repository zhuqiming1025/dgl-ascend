#include "kernel_operator.h"
#include "sparse_output_buffer.h"
#include "kernel_operator_cache_intf.h"

using namespace AscendC;

namespace {
struct MatchRandom {
  uint64_t state;
  __aicore__ inline uint64_t Next() {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t v = state;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
  }
  __aicore__ inline int64_t Below(uint64_t n) {
    uint64_t v;
    do { v = Next(); } while (v < -n % n);
    return static_cast<int64_t>(v % n);
  }
};

template <typename Id, typename T>
__aicore__ inline void Match(GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR weights,
                             GM_ADDR out, GM_ADDR scratch, int64_t n, uint64_t seed) {
  const auto* indptr = reinterpret_cast<const __gm__ Id*>(ptr);
  const auto* indices = reinterpret_cast<const __gm__ Id*>(col);
  const auto* edgeIds = reinterpret_cast<const __gm__ Id*>(eid);
  const auto* weight = reinterpret_cast<const __gm__ T*>(weights);
  auto* order = reinterpret_cast<__gm__ Id*>(scratch);
  auto* labels = reinterpret_cast<__gm__ Id*>(out);
  MatchRandom random{seed};
  for (int64_t i = n - 1; i > 0; --i) {
    const int64_t j = random.Below(i + 1);
    const Id temp = order[j]; order[j] = order[i]; order[i] = temp;
  }
  for (int64_t i = 0; i < n; ++i) {
    const Id u = order[i];
    if (labels[u] >= 0) continue;
    Id chosen = u;
    T best = 0;
    int64_t eligible = 0;
    for (Id e = indptr[u]; e < indptr[u + 1]; ++e) {
      const Id v = indices[e];
      if (v == u || labels[v] >= 0) continue;
      if (weight) {
        const T w = weight[edgeIds ? edgeIds[e] : e];
        // Input weights are non-negative. Their FP64 encodings preserve order.
        if (w >= best) { chosen = v; best = w; }
      } else if (random.Below(++eligible) == 0) {
        chosen = v;
      }
    }
    labels[u] = labels[chosen] = u < chosen ? u : chosen;
  }
  GlobalTensor<Id> gm;
  gm.SetGlobalBuffer(order);
  DataCacheCleanAndInvalid<Id, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(gm);
}
}  // namespace

extern "C" __global__ __aicore__ void neighbor_matching(
    GM_ADDR ptr, GM_ADDR col, GM_ADDR eid, GM_ADDR weights, GM_ADDR out,
    GM_ADDR scratch, int64_t n, uint64_t seed, uint32_t idBits, uint32_t bits) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (idBits == 32) {
    if (bits == 64) Match<int32_t,uint64_t>(ptr, col, eid, weights, out, scratch, n, seed);
    else Match<int32_t,float>(ptr, col, eid, weights, out, scratch, n, seed);
  } else {
    if (bits == 64) Match<int64_t,uint64_t>(ptr, col, eid, weights, out, scratch, n, seed);
    else Match<int64_t,float>(ptr, col, eid, weights, out, scratch, n, seed);
  }
}
