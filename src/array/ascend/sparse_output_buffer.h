#ifndef DGL_ARRAY_ASCEND_SPARSE_OUTPUT_BUFFER_H_
#define DGL_ARRAY_ASCEND_SPARSE_OUTPUT_BUFFER_H_

#include "kernel_operator.h"
#include "vector_id.h"

// Buffer a contiguous range of this core's output. DataCopyPad also handles
// partial tiles at the boundary between two cores.
template <typename T>
class SparseOutputBuffer {
 public:
  __aicore__ inline void Init(AscendC::TPipe* pipe, GM_ADDR dst, int64_t start) {
    pipe->InitBuffer(buf_, kTile * sizeof(T));
    out_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
    tile_ = buf_.Get<T>();
    offset_ = start;
  }

  __aicore__ inline void Append(T value) {
    tile_.SetValue(used_++, value);
    if (used_ == kTile) Flush();
  }

  // Coalesce a constant run (e.g. the row IDs of one adjacency list).
  // At most one unaligned leading block needs individual lanes.
  __aicore__ inline void AppendRepeated(T value, int64_t count) {
    const uint32_t lanes = 32 / sizeof(T);
    while (count && used_ % lanes) {
      Append(value);
      --count;
    }
    while (count >= lanes) {
      const uint32_t n = count < kTile - used_ ? count : kTile - used_;
      AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
      dgl_ascend::Fill(tile_[used_], value, n);
      AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
      AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
      used_ += n;
      count -= n;
      if (used_ == kTile) Flush();
    }
    while (count--) Append(value);
  }

  __aicore__ inline void Flush() {
    if (!used_) return;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(used_ * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(out_[offset_], tile_, copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    offset_ += used_;
    used_ = 0;
  }

 private:
  static constexpr uint32_t kTile = 256;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
  AscendC::LocalTensor<T> tile_;
  AscendC::GlobalTensor<T> out_;
  int64_t offset_;
  uint32_t used_ = 0;
};

#endif
