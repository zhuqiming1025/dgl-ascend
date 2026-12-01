#include "array_sequence_device.h"
#include "kernel_operator.h"
#include "kernel_operator_cache_intf.h"

using namespace AscendC;

namespace {

// Each core writes whole cache lines, including for the last partial tile.
__aicore__ inline int64_t Boundary(int64_t length, int64_t block) {
  constexpr int64_t tile = 128;
  const int64_t tiles = (length + tile - 1) / tile;
  const int64_t offset = (tiles / GetBlockNum() * block +
                          (tiles % GetBlockNum()) * block / GetBlockNum()) *
                         tile;
  return offset < length ? offset : length;
}

template <typename Word, typename Id>
__aicore__ inline void Process(
    GM_ADDR input, GM_ADDR indices, GM_ADDR output, GM_ADDR count,
    const __gm__ ArraySequenceTiling& t) {
  auto ids = reinterpret_cast<const __gm__ Id*>(indices);
  switch (t.op) {
    case SequenceOp::Scatter: {
      sequence_device::Scatter<Word, Id>(input, indices, output, count, t);
      break;
    }
    case SequenceOp::PrefixSum: {
      sequence_device::Prefix<Word>(
          input, output, count, t.rows, t.columns, t.prependZero, false);
      break;
    }
    case SequenceOp::NonZero: {
      sequence_device::NonZero<Word>(input, output, count, t.rows);
      break;
    }
    case SequenceOp::SliceOffsets: {
      sequence_device::Prefix<Id>(
          indices, output, count, t.rows, t.columns, false, true);
      break;
    }
    case SequenceOp::CopySlices: {
      sequence_device::CopySlices<Word>(
          input, output, ids, t, Boundary(t.outputLength, GetBlockIdx()),
          Boundary(t.outputLength, GetBlockIdx() + 1));
      break;
    }
    case SequenceOp::BlockPrefixSum:
    case SequenceOp::BlockSliceOffsets:
    case SequenceOp::BlockNonZero: {
      const int64_t begin = Boundary(t.rows, GetBlockIdx());
      const int64_t length = Boundary(t.rows, GetBlockIdx() + 1) - begin;
      auto total =
          count + GetBlockIdx() * kSequenceCountStride * sizeof(int64_t);
      if (t.op == SequenceOp::BlockNonZero) {
        sequence_device::NonZero<Word, true>(
            input + begin * sizeof(Word), nullptr, total, length);
      } else if (t.op == SequenceOp::BlockSliceOffsets) {
        sequence_device::Prefix<Id>(
            indices + begin * sizeof(Id), output + begin * sizeof(Id), total,
            length, t.columns, false, true);
      } else {
        const int64_t out_begin = begin + (begin && t.prependZero);
        sequence_device::Prefix<Word>(
            input + begin * sizeof(Word), output + out_begin * sizeof(Word),
            total, length, t.columns, !begin && t.prependZero, false);
      }
      break;
    }
    case SequenceOp::AddBlockSums:
      sequence_device::FinishBlocks<Word>(
          input, indices, output, count, t, Boundary(t.rows, GetBlockIdx()),
          Boundary(t.rows, GetBlockIdx() + 1));
      break;
    case SequenceOp::FinishOffsets:
      sequence_device::FinishBlocks<Id>(
          input, indices, output, count, t, Boundary(t.rows, GetBlockIdx()),
          Boundary(t.rows, GetBlockIdx() + 1));
      break;
    case SequenceOp::MergeNonZero:
      sequence_device::FinishBlocks<Word>(
          input, indices, output, count, t, Boundary(t.rows, GetBlockIdx()),
          Boundary(t.rows, GetBlockIdx() + 1));
      break;
    case SequenceOp::PaddingLengths: {
      sequence_device::Padding<Word>(
          input, output, t, Boundary(t.rows, GetBlockIdx()),
          Boundary(t.rows, GetBlockIdx() + 1));
      break;
    }
  }
}

}  // namespace

extern "C" __global__ __aicore__ void array_sequence(
    GM_ADDR input, GM_ADDR indices, GM_ADDR output, GM_ADDR count,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const auto& t = *reinterpret_cast<const __gm__ ArraySequenceTiling*>(tiling);
  if (t.valueBytes == 4) {
    if (t.indexBytes == 4)
      Process<uint32_t, int32_t>(input, indices, output, count, t);
    else
      Process<uint32_t, int64_t>(input, indices, output, count, t);
  } else {
    if (t.indexBytes == 4)
      Process<uint64_t, int32_t>(input, indices, output, count, t);
    else
      Process<uint64_t, int64_t>(input, indices, output, count, t);
  }
  GlobalTensor<int32_t> address;
  address.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiling));
  DataCacheCleanAndInvalid<
      int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ALL>(address);
}
