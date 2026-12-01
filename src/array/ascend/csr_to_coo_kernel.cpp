#include "sparse_output_buffer.h"

using namespace AscendC;

namespace {
template <typename Id>
__aicore__ inline void ExpandRows(GM_ADDR ptr, GM_ADDR output, GM_ADDR tiling) {
  const int64_t rows = *reinterpret_cast<const __gm__ int64_t*>(tiling);
  const auto* offsets = reinterpret_cast<const __gm__ Id*>(ptr);
  const int64_t chunk = rows / GetBlockNum(), extra = rows % GetBlockNum();
  const int64_t block = GetBlockIdx();
  const int64_t begin = chunk * block + (block < extra ? block : extra);
  const int64_t end = begin + chunk + (block < extra);
  if (begin == end) return;
  TPipe pipe;
  SparseOutputBuffer<Id> out;
  Id start = offsets[begin];
  out.Init(&pipe, output, start);
  for (int64_t row = begin; row < end; ++row) {
    const Id next = offsets[row + 1];
    out.AppendRepeated(static_cast<Id>(row), next - start);
    start = next;
  }
  out.Flush();
}
}  // namespace

extern "C" __global__ __aicore__ void csr_to_coo_int32(
    GM_ADDR ptr, GM_ADDR output, GM_ADDR tiling) {
  ExpandRows<int32_t>(ptr, output, tiling);
}

extern "C" __global__ __aicore__ void csr_to_coo_int64(
    GM_ADDR ptr, GM_ADDR output, GM_ADDR tiling) {
  ExpandRows<int64_t>(ptr, output, tiling);
}
