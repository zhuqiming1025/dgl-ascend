#ifdef DGL_USE_ASCEND

#include "array_sequence.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../../runtime/workspace.h"
#include "array_sequence_tiling.h"

extern "C" uint32_t aclrtlaunch_array_sequence(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_array_sort(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_array_relabel(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*);

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}
namespace aten {
namespace impl {
namespace {

void* Data(const NDArray& a) {
  if (!a.defined() || !a->data) return nullptr;
  return static_cast<char*>(a->data) + a->byte_offset;
}

// Scatter_ accepts views and may write into an input's storage.
NDArray SnapshotIfOverlapping(NDArray input, NDArray out) {
  const auto src = reinterpret_cast<uintptr_t>(Data(input));
  const auto dst = reinterpret_cast<uintptr_t>(Data(out));
  const auto src_bytes = input.NumElements() * (input->dtype.bits / 8);
  const auto dst_bytes = out.NumElements() * (out->dtype.bits / 8);
  if (src + src_bytes <= dst || dst + dst_bytes <= src) return input;
  auto copy = NDArray::Empty({input.NumElements()}, input->dtype, input->ctx);
  copy.CopyFrom(input);
  return copy;
}

uint32_t ElementBytes(const NDArray& a, bool integer_only = false) {
  CHECK(a.IsContiguous());
  CHECK_EQ(a->dtype.lanes, 1);
  CHECK(a->dtype.code == kDGLInt || (!integer_only && a->dtype.code == kDGLFloat));
  CHECK(a->dtype.bits == 32 || a->dtype.bits == 64);
  return a->dtype.bits / 8;
}

using Kernel = decltype(&aclrtlaunch_array_sequence);

uint32_t SequenceBlocks(DGLContext ctx, int64_t parallel_length) {
  uint32_t blocks = 1;
  if (parallel_length > 1024) {
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) ==
        ACL_SUCCESS && cores > 0) {
      blocks = static_cast<uint32_t>(std::min(cores, 1 + (parallel_length - 1) / 1024));
    }
  }
  return blocks;
}

template <typename Tiling>
void Launch(Kernel kernel, DGLContext ctx, const Tiling& tiling,
            NDArray first, NDArray second, NDArray third, NDArray fourth,
            uint32_t blocks = 1) {
  CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  const auto stream = runtime::getCurrentAscendStream();
  runtime::Workspace<void> descriptor(runtime::DeviceAPI::Get(ctx), ctx, sizeof(tiling));
  CHECK_EQ(aclrtMemcpy(descriptor.get(), sizeof(tiling), &tiling, sizeof(tiling),
                       ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
  CHECK_EQ(kernel(blocks, stream, Data(first), Data(second), Data(third),
                  Data(fourth), descriptor.get()), ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
}

void Scan(DGLContext ctx, ArraySequenceTiling t, NDArray input, NDArray indices,
          NDArray output, NDArray count) {
  const int64_t parallel = t.rows >= 8192 ? t.rows : 0;
  const uint32_t blocks = SequenceBlocks(ctx, parallel);
  if (blocks == 1) {
    Launch(aclrtlaunch_array_sequence, ctx, t, input, indices, output, count);
    return;
  }
  const bool compact = t.op == SequenceOp::NonZero;
  const bool offsets = t.op == SequenceOp::SliceOffsets;
  // Compact straight into the final output once each core knows its offset.
  auto partial = compact ? input : output;
  auto totals = NewIdArray(blocks * kSequenceCountStride, ctx, 64);
  t.op = compact ? SequenceOp::BlockNonZero
                 : (offsets ? SequenceOp::BlockSliceOffsets : SequenceOp::BlockPrefixSum);
  Launch(aclrtlaunch_array_sequence, ctx, t, input, indices, partial, totals, blocks);
  t.op = compact ? SequenceOp::MergeNonZero
                 : (offsets ? SequenceOp::FinishOffsets : SequenceOp::AddBlockSums);
  Launch(aclrtlaunch_array_sequence, ctx, t, partial, totals, output, count, blocks);
}

int64_t ReadCount(IdArray count) {
  int64_t n;
  CHECK_EQ(aclrtMemcpy(&n, sizeof(n), Data(count), sizeof(n),
                       ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
  return n;
}

void Zero(NDArray a) {
  if (a.NumElements() == 0) return;
  CHECK_EQ(aclrtSetDevice(a->ctx.device_id), ACL_SUCCESS);
  size_t bytes = a.NumElements() * (a->dtype.bits / 8);
  CHECK_EQ(aclrtMemsetAsync(Data(a), bytes, 0, bytes,
                           runtime::getCurrentAscendStream()), ACL_SUCCESS);
}

// Repeat and ConcatSlices share the exclusive sum and output-slice copy.
std::pair<NDArray, IdArray> CopySlices(NDArray array, IdArray lengths, bool repeat) {
  CHECK_NDIM(lengths, 1, "lengths");
  CHECK_SAME_CONTEXT(array, lengths);
  const auto ctx = array->ctx;
  ArraySequenceTiling t{};
  t.op = SequenceOp::SliceOffsets;
  t.valueBytes = ElementBytes(array);
  t.indexBytes = ElementBytes(lengths, true);
  t.rows = lengths->shape[0];
  if (repeat) {
    CHECK_NDIM(array, 1, "array");
    CHECK_EQ(t.rows, array->shape[0]);
    t.columns = std::numeric_limits<int64_t>::max();
    t.stride = -1;
  } else {
    CHECK(array->ndim == 1 || array->ndim == 2);
    if (array->ndim == 2) CHECK_LE(t.rows, array->shape[0]);
    t.columns = array->shape[array->ndim - 1];
    t.stride = array->ndim == 1 ? 0 : t.columns;
  }
  t.outputLength = t.indexBytes == 4 ? std::numeric_limits<int32_t>::max()
                                     : std::numeric_limits<int64_t>::max();
  auto offsets = NewIdArray(t.rows, ctx, lengths->dtype.bits);
  int64_t total = 0;
  if (t.rows) {
    auto count = NewIdArray(1, ctx, 64);
    Scan(ctx, t, {}, lengths, offsets, count);
    total = ReadCount(count);
    CHECK_GE(total, 0) << "Invalid slice lengths or output size overflow";
  }
  CHECK_LE(static_cast<uint64_t>(total),
           std::numeric_limits<size_t>::max() / t.valueBytes);
  auto packed = NDArray::Empty({total}, array->dtype, ctx);
  if (total) {
    t.op = SequenceOp::CopySlices;
    t.outputLength = total;
    Launch(aclrtlaunch_array_sequence, ctx, t, array, offsets, packed, {}, SequenceBlocks(ctx, total));
  }
  return {packed, offsets};
}

}  // namespace

NDArray ScatterAscend(NDArray array, IdArray indices) {
  auto out = NDArray::Empty({indices->shape[0]}, array->dtype, array->ctx);
  Zero(out);
  ScatterAscend(indices, array, out);
  return out;
}

void ScatterAscend(IdArray index, NDArray value, NDArray out) {
  CHECK_NDIM(index, 1, "index");
  CHECK_NDIM(value, 1, "value");
  CHECK_NDIM(out, 1, "out");
  CHECK_SAME_CONTEXT(index, value);
  CHECK_SAME_CONTEXT(index, out);
  CHECK_SAME_DTYPE(value, out);
  CHECK_EQ(index->shape[0], value->shape[0]);
  ArraySequenceTiling t{};
  t.op = SequenceOp::Scatter;
  t.valueBytes = ElementBytes(value);
  t.indexBytes = ElementBytes(index, true);
  t.rows = index->shape[0];
  t.outputLength = out->shape[0];
  if (!t.rows) return;
  auto count = NewIdArray(1, out->ctx, 64);
  value = SnapshotIfOverlapping(value, out);
  index = SnapshotIfOverlapping(index, out);
  Launch(aclrtlaunch_array_sequence, out->ctx, t, value, index, out, count);
  CHECK_EQ(ReadCount(count), 0) << "Scatter index out of bounds";
}

NDArray RepeatAscend(NDArray array, IdArray repeats) {
  return CopySlices(array, repeats, true).first;
}

std::pair<NDArray, IdArray> ConcatSlicesAscend(NDArray array, IdArray lengths) {
  return CopySlices(array, lengths, false);
}

template <typename DType>
std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray array, DType pad_value) {
  CHECK_NDIM(array, 2, "array");
  ArraySequenceTiling t{};
  t.op = SequenceOp::PaddingLengths;
  t.valueBytes = ElementBytes(array);
  t.rows = array->shape[0];
  t.columns = array->shape[1];
  t.padMask = ~uint64_t{0};
  std::memcpy(&t.padBits, &pad_value, sizeof(DType));
  if constexpr (std::is_floating_point<DType>::value) {
    t.padIsNan = std::isnan(pad_value);
    if (pad_value == 0) {
      t.padBits = 0;
      t.padMask ^= uint64_t{1} << (8 * sizeof(DType) - 1);
    }
  }
  auto lengths = NewIdArray(t.rows, array->ctx, 64);
  if (t.rows) {
    Launch(aclrtlaunch_array_sequence, array->ctx, t, array, {}, lengths, {}, SequenceBlocks(array->ctx, t.rows));
  }
  auto packed = CopySlices(array, lengths, false);
  return {packed.first, lengths, packed.second};
}

template std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray, int32_t);
template std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray, int64_t);
template std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray, float);
template std::tuple<NDArray, IdArray, IdArray> PackAscend(NDArray, double);

IdArray CumSumAscend(IdArray array, bool prepend_zero) {
  ArraySequenceTiling t{};
  t.op = SequenceOp::PrefixSum;
  t.valueBytes = ElementBytes(array, true);
  t.rows = array.NumElements();
  t.prependZero = prepend_zero;
  auto result = NewIdArray(t.rows + prepend_zero, array->ctx, array->dtype.bits);
  if (result.NumElements()) {
    Scan(array->ctx, t, array, {}, result, {});
  }
  return result;
}

IdArray NonZeroAscend(NDArray array) {
  CHECK_NDIM(array, 1, "array");
  ArraySequenceTiling t{};
  t.op = SequenceOp::NonZero;
  t.valueBytes = ElementBytes(array, true);
  t.rows = array->shape[0];
  auto result = NewIdArray(t.rows, array->ctx, 64);
  if (!t.rows) return result;
  auto count = NewIdArray(1, array->ctx, 64);
  Scan(array->ctx, t, array, {}, result, count);
  return result.CreateView({ReadCount(count)}, result->dtype);
}

std::pair<IdArray, IdArray> SortAscend(IdArray array, int num_bits) {
  CHECK_NDIM(array, 1, "array");
  ArraySortTiling t{};
  t.length = array.NumElements();
  t.indexBytes = ElementBytes(array, true);
  CHECK_GE(num_bits, 0);
  CHECK_LE(num_bits, array->dtype.bits);
  t.bits = num_bits == 0 ? array->dtype.bits : num_bits;
  auto sorted = NewIdArray(t.length, array->ctx, array->dtype.bits);
  auto order = NewIdArray(t.length, array->ctx, 64);
  auto scratch = NewIdArray(t.length, array->ctx, 64);
  if (t.length) {
    Launch(aclrtlaunch_array_sort, array->ctx, t, array, sorted, order, scratch);
  }
  return {sorted, order};
}

IdArray RelabelAscend(const std::vector<IdArray>& arrays) {
  const auto ctx = arrays.front()->ctx;
  ArrayRelabelTiling t{};
  t.indexBytes = ElementBytes(arrays.front(), true);
  int64_t total = 0;
  for (const auto& arr : arrays) {
    CHECK_NDIM(arr, 1, "array");
    CHECK_SAME_DTYPE(arr, arrays.front());
    CHECK_SAME_CONTEXT(arr, arrays.front());
    CHECK_LE(arr->shape[0], std::numeric_limits<int64_t>::max() - total);
    total += arr->shape[0];
  }
  if (!total) return NewIdArray(0, ctx, arrays.front()->dtype.bits);
  CHECK_LE(total, std::numeric_limits<int64_t>::max() / 32);
  auto mapping = NewIdArray(total, ctx, arrays.front()->dtype.bits);
  t.slots = 1;
  while (t.slots < 2 * static_cast<uint64_t>(total)) t.slots <<= 1;
  auto table = NewIdArray(static_cast<int64_t>(t.slots), ctx, 64);
  auto count = NewIdArray(1, ctx, 64);
  // Snapshot all IDs before any in-place update. Inputs may be overlapping
  // views, and each occurrence must be relabeled using its original value.
  auto values = NewIdArray(total, ctx, arrays.front()->dtype.bits);
  int64_t offset = 0;
  for (const auto& arr : arrays) {
    auto view = values.CreateView({arr->shape[0]}, arr->dtype, offset);
    view.CopyFrom(arr);
    offset += arr->shape[0] * t.indexBytes;
  }
  Zero(table);
  Zero(count);
  t.length = total;
  Launch(aclrtlaunch_array_relabel, ctx, t, values, mapping, table, count);
  const int64_t used = ReadCount(count);
  if (t.indexBytes == 4)
    CHECK_LE(used - 1, std::numeric_limits<int32_t>::max());
  offset = 0;
  for (auto arr : arrays) {
    arr.CopyFrom(values.CreateView({arr->shape[0]}, arr->dtype, offset));
    offset += arr->shape[0] * t.indexBytes;
  }
  return mapping.CreateView({used}, mapping->dtype);
}

}  // namespace impl
}  // namespace aten
}  // namespace dgl

#endif  // DGL_USE_ASCEND
