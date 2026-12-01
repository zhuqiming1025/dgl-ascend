#pragma once

#include <cstdint>

enum class SequenceOp : uint32_t {
  Scatter,
  PrefixSum,
  NonZero,
  SliceOffsets,
  CopySlices,
  PaddingLengths,
  BlockPrefixSum,
  BlockSliceOffsets,
  BlockNonZero,
  AddBlockSums,
  FinishOffsets,
  MergeNonZero
};

struct ArraySequenceTiling {
  SequenceOp op;
  uint32_t valueBytes;
  uint32_t indexBytes;
  uint32_t prependZero;
  int64_t rows;
  int64_t columns;
  int64_t stride;       // -1 repeats a scalar, 0 slices a shared 1D input.
  int64_t outputLength;
  uint64_t padBits;
  uint64_t padMask;     // Ignores the sign bit when comparing to floating zero.
  uint32_t padIsNan;
};

struct ArraySortTiling {
  int64_t length;
  uint32_t indexBytes;
  uint32_t bits;
};

struct ArrayRelabelTiling {
  int64_t length;
  uint64_t slots;
  uint32_t indexBytes;
};

// Isolate scalar metadata written by different AIV cores on separate cache lines.
constexpr uint32_t kSequenceCountStride = 16;
