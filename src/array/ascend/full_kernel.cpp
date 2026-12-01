#include "kernel_operator.h"

#include "full_tiling.h"
#include "vector_id.h"

using namespace AscendC;

// Each core builds one UB stamp and streams it to its GM range.
namespace {

template <typename T>
__aicore__ inline void BuildStamp(LocalTensor<T> stamp, uint64_t bits) {
  if constexpr (sizeof(T) == 4) {
    dgl_ascend::Fill(stamp.template ReinterpretCast<uint32_t>(),
                     static_cast<uint32_t>(bits), kFullTileLength);
  } else {
    dgl_ascend::Fill(stamp.template ReinterpretCast<uint64_t>(), bits, kFullTileLength);
  }
  SetFlag<HardEvent::V_MTE3>(0);
  WaitFlag<HardEvent::V_MTE3>(0);
}

// Stream `elems` elements of the stamp to dstGm[start .. start+elems).
template <typename T>
__aicore__ inline void CopyOut(GlobalTensor<T>& dstGm, LocalTensor<T> stamp,
                               uint64_t start, uint64_t elems) {
  uint64_t offset = 0;
  for (; offset + kFullTileLength <= elems; offset += kFullTileLength) {
    DataCopyExtParams copyParams{1,
                                 static_cast<uint32_t>(kFullTileLength *
                                                       sizeof(T)),
                                 0, 0, 0};
    DataCopyPad(dstGm[start + offset], stamp, copyParams);
  }
  if (offset < elems) {
    DataCopyExtParams padParams{1,
                                static_cast<uint32_t>((elems - offset) *
                                                      sizeof(T)),
                                0, 0, 0};
    DataCopyPad(dstGm[start + offset], stamp, padParams);
  }
}

template <typename T>
__aicore__ inline void FullProcess(GM_ADDR dst, FullTilingData tiling) {

  // Contiguous per-core partition: load diff <= 1 element, good locality.
  const uint32_t blockId = GetBlockIdx();
  const uint32_t blockNum = GetBlockNum();
  const uint64_t perCore = tiling.n / blockNum;
  const uint64_t extra = tiling.n % blockNum;
  const uint64_t start =
      blockId * perCore + (blockId < extra ? blockId : extra);
  const uint64_t elems = perCore + (blockId < extra ? 1u : 0u);
  if (elems == 0) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> stampBuf;
  pipe.InitBuffer(stampBuf, kFullTileLength * sizeof(T));
  LocalTensor<T> stamp = stampBuf.Get<T>();

  BuildStamp<T>(stamp, tiling.val);

  GlobalTensor<T> dstGm;
  dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), tiling.n);
  CopyOut<T>(dstGm, stamp, start, elems);
}

}  // namespace

extern "C" __global__ __aicore__ void full_i32(GM_ADDR dst,
                                               FullTilingData tiling) {
  FullProcess<int32_t>(dst, tiling);
}

extern "C" __global__ __aicore__ void full_i64(GM_ADDR dst,
                                               FullTilingData tiling) {
  FullProcess<int64_t>(dst, tiling);
}

extern "C" __global__ __aicore__ void full_f32(GM_ADDR dst,
                                               FullTilingData tiling) {
  FullProcess<float>(dst, tiling);
}

extern "C" __global__ __aicore__ void full_f64(GM_ADDR dst,
                                               FullTilingData tiling) {
  FullProcess<double>(dst, tiling);
}
