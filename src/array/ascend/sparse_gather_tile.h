// Gather full-width sparse values from an aligned UB table by local int32 IDs.
#pragma once

#include "kernel_operator.h"

template <typename T, uint32_t Tile>
class SparseGatherTile {
 public:
  __aicore__ inline void Init(AscendC::TPipe* pipe) {
    static_assert(Tile % 64 == 0, "gather tile must contain whole vector repeats");
    pipe->InitBuffer(buf_, (sizeof(T) == 4 ? 1 : 5) * Tile * sizeof(uint32_t));
    if constexpr (sizeof(T) == 8) {
      auto duplicate = buf_.Get<int32_t>()[3 * Tile];
      AscendC::CreateVecIndex(duplicate, int32_t{0}, 2 * Tile);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::ShiftRight(duplicate, duplicate, int32_t{1}, 2 * Tile);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::ShiftLeft(duplicate, duplicate, int32_t{2}, 2 * Tile);
      AscendC::PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void Read(AscendC::LocalTensor<T> out, AscendC::LocalTensor<T> table,
                               AscendC::LocalTensor<int32_t> index, uint32_t n) {
    auto addr = buf_.Get<int32_t>();
    AscendC::ShiftLeft(addr, index, int32_t{sizeof(T) == 4 ? 2 : 3}, n);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == 8) {
      auto pair = addr[Tile];
      auto duplicate = addr[3 * Tile].template ReinterpretCast<uint32_t>();
      AscendC::Gather(pair, addr, duplicate, 0, 2 * n);
      AscendC::PipeBarrier<PIPE_V>();
      uint64_t high_lanes[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
      AscendC::Adds(pair, pair, int32_t{4}, high_lanes,
                    static_cast<uint8_t>((2 * n + 63) / 64), {1, 1, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
      addr = pair;
    }
    AscendC::Gather(out.template ReinterpretCast<uint32_t>(),
                    table.template ReinterpretCast<uint32_t>(),
                    addr.template ReinterpretCast<uint32_t>(), 0, n * sizeof(T) / sizeof(uint32_t));
  }

 private:
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf_;
};
