#include "array_sequence_tiling.h"
#include "kernel_operator.h"
#include "kernel_operator_cache_intf.h"

using namespace AscendC;

namespace {

// Slots contain the new ID plus one, so all signed input values are valid keys.
template <typename Id>
__aicore__ inline void Relabel(
    GM_ADDR values, GM_ADDR mapping, GM_ADDR table, GM_ADDR count,
    const __gm__ ArrayRelabelTiling& t) {
  GlobalTensor<Id> ids;
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(values));
  auto keys = reinterpret_cast<__gm__ Id*>(mapping);
  auto slots = reinterpret_cast<__gm__ int64_t*>(table);
  auto size = reinterpret_cast<__gm__ int64_t*>(count);
  int64_t used = *size;
  constexpr uint32_t tile = 256;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, tile * sizeof(Id));
  auto block = buffer.Get<Id>();
  for (int64_t pos = 0; pos < t.length; pos += tile) {
    const uint32_t n = t.length - pos < tile ? t.length - pos : tile;
    const DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(Id)), 0, 0, 0};
    DataCopyPad(block, ids[pos], copy, DataCopyPadExtParams<Id>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    // First occurrence defines the new ID. Resolve collisions in input order.
    for (uint32_t i = 0; i < n; ++i) {
      const Id key = block.GetValue(i);
      uint64_t hash = static_cast<uint64_t>(key);
      hash ^= hash >> 33;
      hash *= 0xff51afd7ed558ccdULL;
      hash ^= hash >> 33;
      uint64_t h = hash & (t.slots - 1);
      while (slots[h] && keys[slots[h] - 1] != key) h = (h + 1) & (t.slots - 1);
      if (slots[h] == 0) {
        keys[used] = key;
        slots[h] = ++used;
      }
      block.SetValue(i, static_cast<Id>(slots[h] - 1));
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(ids[pos], block, copy);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
  }
  *size = used;
}

}  // namespace

extern "C" __global__ __aicore__ void array_relabel(
    GM_ADDR values, GM_ADDR mapping, GM_ADDR table, GM_ADDR count, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& t = *reinterpret_cast<const __gm__ ArrayRelabelTiling*>(tiling);
  if (t.indexBytes == 4) Relabel<int32_t>(values, mapping, table, count, t);
  else Relabel<int64_t>(values, mapping, table, count, t);
  GlobalTensor<int32_t> address;
  address.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiling));
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                           DcciDst::CACHELINE_ALL>(address);
}
