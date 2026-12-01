#include "binary_elewise_tiling.h"
#include "vector_id.h"
#include "vector_id_math.h"

using namespace AscendC;
using dgl::aten::ascend::BinaryOp;
using dgl::aten::ascend::BinaryOperands;
using dgl::aten::ascend::kBinaryTile;

namespace {

template <typename T>
__aicore__ inline void RunBinary(
    GM_ADDR array, GM_ADDR other, GM_ADDR result, uint64_t length, T scalar,
    BinaryOperands operands, BinaryOp op) {
  GlobalTensor<T> first, second, dst;
  first.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(array));
  second.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(other));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(result));

  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, 3 * kBinaryTile * sizeof(T));
  dgl_ascend::VectorIdMath<T, kBinaryTile> math;
  math.Init(&pipe);
  TBuf<TPosition::VECCALC> div_workspace;
  bool divide = op == BinaryOp::Div || op == BinaryOp::Mod;
  if (divide)
    pipe.InitBuffer(div_workspace, 15 * kBinaryTile * sizeof(int32_t));
  auto a = buffer.Get<T>();
  auto b = a[kBinaryTile];
  auto out = a[2 * kBinaryTile];
  const uint64_t stride = static_cast<uint64_t>(GetBlockNum()) * kBinaryTile;
  for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * kBinaryTile;
       offset < length; offset += stride) {
    const uint32_t size =
        length - offset < kBinaryTile ? length - offset : kBinaryTile;
    const DataCopyExtParams copy{
        1, static_cast<uint32_t>(size * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(a, first[offset], copy, pad);
    if (operands == BinaryOperands::Arrays)
      DataCopyPad(b, second[offset], copy, pad);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (operands != BinaryOperands::Arrays) {
      dgl_ascend::Fill(b, scalar, size);
      PipeBarrier<PIPE_V>();
    }
    auto lhs = operands == BinaryOperands::ScalarLeft ? b : a;
    auto rhs = operands == BinaryOperands::ScalarLeft ? a : b;
    if (divide)
      math.DivMod(
          out, lhs, rhs, size, op == BinaryOp::Mod,
          div_workspace.Get<int32_t>());
    else
      math.Apply(out, lhs, rhs, size, op);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(dst[offset], out, copy);
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace

extern "C" __global__ __aicore__ void binary_elewise_i32(
    GM_ADDR array, GM_ADDR other, GM_ADDR dst, uint64_t length, int64_t scalar,
    uint32_t operands, uint32_t op) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  RunBinary<int32_t>(
      array, other, dst, length, static_cast<int32_t>(scalar),
      static_cast<BinaryOperands>(operands), static_cast<BinaryOp>(op));
}

extern "C" __global__ __aicore__ void binary_elewise_i64(
    GM_ADDR array, GM_ADDR other, GM_ADDR dst, uint64_t length, int64_t scalar,
    uint32_t operands, uint32_t op) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  RunBinary<int64_t>(
      array, other, dst, length, scalar, static_cast<BinaryOperands>(operands),
      static_cast<BinaryOp>(op));
}
