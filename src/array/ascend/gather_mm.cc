#ifdef DGL_USE_ASCEND

#include "../kernel_decl.h"
#include "array_sequence.h"
#include "grouped_mm.h"
#include "grouped_mm_tiling.h"
#include "index_select.h"
#include "scatter_add.h"
#include "sparse_launch.h"

extern "C" uint32_t aclrtlaunch_gather_mm_k1(
    uint32_t blockDim, aclrtStream stream,
    void* aData, void* bData, void* cWsData,
    void* seglenData, void* groupOffsetsData,
    void* idxAPermData, void* idxBGroupData,
    uint32_t m, uint32_t k, uint32_t n,
    uint32_t numGroups, uint32_t nTile, uint32_t kTile);

extern "C" uint32_t aclrtlaunch_gather_mm_k2(
    uint32_t blockDim, aclrtStream stream,
    void* aData, void* bData, void* cData,
    void* seglenData, void* groupOffsetsData,
    void* idxAPermData, void* idxBPermData, void* idxCGroupData,
    uint32_t m, uint32_t k, uint32_t n,
    uint32_t numGroups, uint32_t nTile);

extern "C" uint32_t aclrtlaunch_grouped_mm_groups(
    uint32_t, aclrtStream, void*, void*, void*, int64_t, int64_t);

namespace dgl {
namespace aten {
namespace ascend {
namespace {
extern "C" uint32_t aclrtlaunch_grouped_mm(
    uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);

bool TryGatherCube(const GroupedMMTiling& p, NDArray a, NDArray b, NDArray c,
                   IdArray ia, IdArray ib, IdArray ic, aclrtStream stream) {
  const bool outer = p.mode == GroupedMM::GatherOuter;
  if (p.feature != 32 || (!outer && p.mode != GroupedMM::Gather) ||
      p.rows < 128 || !p.k || p.k > 64 || p.k % 8 || !p.n || p.n > 64 || p.n % 8 ||
      p.rows > INT32_MAX || p.a_rows > INT32_MAX || p.b_rows > INT32_MAX ||
      p.c_rows > INT32_MAX || p.a_rows > INT32_MAX / p.k ||
      p.b_rows > INT32_MAX / (outer ? p.n : p.k * p.n) ||
      p.c_rows > INT32_MAX / (outer ? p.k * p.n : p.n) ||
      p.rows > INT32_MAX / p.n) return false;
  const int64_t groups = outer ? p.c_rows : p.b_rows;
  if (!groups || groups > p.rows) return false;
  const uint32_t blocks = std::min<int64_t>(groups, 20);
  const auto ctx = a->ctx;
  const auto ids = Range(0, p.rows, 32, ctx);
  const auto group_ids = Range(0, groups, 32, ctx);
  auto key_arg = outer ? ic : ib;
  auto keys = key_arg.defined() ? AsNumBits(key_arg, 32) : ids;
  IdArray sorted, order;
  std::tie(sorted, order) = impl::SortAscend(keys, 0);
  auto positions = AsNumBits(order, 32);
  auto permute = [&](IdArray idx) {
    return idx.defined() ? IndexSelect(AsNumBits(idx, 32), positions) : positions;
  };
  auto pa = permute(ia);
  auto counts = NewIdArray(groups, ctx, 32);
  auto starts = NewIdArray(groups, ctx, 32);
  CheckSparseLaunch(aclrtlaunch_grouped_mm_groups(
      SparseBlockCount(ctx, groups), stream, SparsePointer(sorted), SparsePointer(starts),
      SparsePointer(counts), p.rows, groups), "prepare grouped Cube MM");
  const uint32_t n_tile = std::max<int64_t>(16, p.n / 16 * 16);
  CheckSparseLaunch(aclrtMemsetAsync(SparsePointer(c), c.GetSize(), 0, c.GetSize(), stream),
                    "clear grouped Cube MM output");
  if (outer) {
    auto pb = permute(ib);
    CheckSparseLaunch(aclrtlaunch_gather_mm_k2(
        blocks, stream, SparsePointer(a), SparsePointer(b), SparsePointer(c),
        SparsePointer(counts), SparsePointer(starts), SparsePointer(pa), SparsePointer(pb),
        SparsePointer(group_ids), p.rows, p.k, p.n, groups, n_tile), "gather_mm_k2");
    CheckSparseLaunch(aclrtSynchronizeStream(stream), "gather_mm_k2 sync");
  } else {
    auto temp = NDArray::Empty({p.rows, p.n}, a->dtype, ctx);
    auto destinations = permute(ic);
    const uint32_t k_tile = std::max<int64_t>(8, p.k / 8 * 8);
    CheckSparseLaunch(aclrtlaunch_gather_mm_k1(
        blocks, stream, SparsePointer(a), SparsePointer(b), SparsePointer(temp),
        SparsePointer(counts), SparsePointer(starts), SparsePointer(pa), SparsePointer(group_ids),
        p.rows, p.k, p.n, groups, n_tile, k_tile), "gather_mm_k1");
    // The Cube workspace is grouped by weight matrix. Restore the original
    // row order, or add colliding output rows through the shared row kernel.
    if (ic.defined())
      ScatterAccumulate({{temp, destinations, NDArray()}}, c, 0);
    else
      CopyIndexedRows(temp, destinations, c, true);
  }
  return true;
}

void LaunchGrouped(const GroupedMMTiling& tiling, NDArray a, NDArray b, NDArray c,
                   IdArray ia, IdArray ib, IdArray ic, IdArray offsets) {
  const auto ctx = a->ctx;
  CHECK_SAME_CONTEXT(a, b);
  CHECK_SAME_CONTEXT(a, c);
  CHECK_SAME_DTYPE(a, b);
  CHECK_SAME_DTYPE(a, c);
  CheckSparseLaunch(aclrtSetDevice(ctx.device_id), "aclrtSetDevice");
  const auto stream = runtime::getCurrentAscendStream();
  runtime::Workspace<void> config(runtime::DeviceAPI::Get(ctx), ctx, sizeof(tiling));
  CheckSparseLaunch(aclrtMemcpy(config.get(), sizeof(tiling), &tiling, sizeof(tiling),
                                ACL_MEMCPY_HOST_TO_DEVICE), "grouped MM configuration");
  auto launch = [&](uint32_t blocks, NDArray keys, IdArray order, IdArray errors) {
    CheckSparseLaunch(aclrtlaunch_grouped_mm(
        blocks, stream, SparsePointer(a), SparsePointer(b), SparsePointer(c),
        SparsePointer(ia), SparsePointer(ib), SparsePointer(keys), SparsePointer(order),
        SparsePointer(offsets), config.get(), SparsePointer(errors)), "grouped MM");
    CheckSparseLaunch(aclrtSynchronizeStream(stream), "synchronize grouped MM");
  };
  const uint32_t check_blocks = SparseBlockCount(ctx, std::max<int64_t>(1, tiling.rows));
  auto errors = NewIdArray(check_blocks * 4, ctx, 64);
  launch(check_blocks, ic, {}, errors);
  const auto status = errors.ToVector<int64_t>();
  for (size_t i = 0; i < status.size(); i += 4)
    CHECK_EQ(status[i], 0) << "Invalid grouped MM index or segment lengths";
  if (!tiling.outputs) return;
  if (TryGatherCube(tiling, a, b, c, ia, ib, ic, stream)) return;
  NDArray keys, order;
  if (ic.defined()) std::tie(keys, order) = impl::SortAscend(ic, 0);
  launch(SparseBlockCount(ctx, tiling.outputs), keys, order, {});
}

uint32_t FeatureCode(NDArray a) {
  return a->dtype.code == kDGLBfloat ? 17 : a->dtype.bits;
}

IdArray IndexOperand(IdArray idx, DGLContext ctx, int64_t length) {
  if (!idx.defined() || IsNullArray(idx)) return {};
  CHECK(idx->ctx == ctx);
  CHECK_EQ(idx->ndim, 1);
  CHECK_EQ(idx->shape[0], length);
  CHECK(idx->dtype.code == kDGLInt && (idx->dtype.bits == 32 || idx->dtype.bits == 64));
  return idx;
}
}  // namespace

void GroupedGatherMM(NDArray a, NDArray b, NDArray c, IdArray ia, IdArray ib, IdArray ic) {
  const bool outer = b->ndim == 2;
  CHECK(outer || b->ndim == 3);
  CHECK_EQ(c->ndim, outer ? 3 : 2);
  CHECK_EQ(c->shape[c->ndim - 1], b->shape[b->ndim - 1]);
  CHECK_EQ(a->shape[1], outer ? c->shape[1] : b->shape[1]);
  // An explicitly empty device index differs from the CPU sentinel used for None.
  int64_t rows = a->shape[0];
  for (auto idx : {ia, ib, ic}) {
    if (idx.defined() && idx->ctx == a->ctx) {
      rows = idx->shape[0];
      break;
    }
  }
  ia = IndexOperand(ia, a->ctx, rows);
  ib = IndexOperand(ib, a->ctx, rows);
  ic = IndexOperand(ic, a->ctx, rows);
  if (!ic.defined() && rows) CHECK_EQ(rows, c->shape[0]);
  GroupedMMTiling t{rows, a->shape[0], b->shape[0], c->shape[0], a->shape[1],
                    b->shape[b->ndim - 1], c.NumElements(),
                    outer ? GroupedMM::GatherOuter : GroupedMM::Gather,
                    FeatureCode(a), ia.defined() ? ia->dtype.bits : 0u,
                    ib.defined() ? ib->dtype.bits : 0u, ic.defined() ? ic->dtype.bits : 0u};
  if (rows == 0) {
    CHECK_SAME_CONTEXT(a, c);
    CHECK_SAME_DTYPE(a, c);
    if (t.outputs) {
      CheckSparseLaunch(aclrtSetDevice(a->ctx.device_id), "aclrtSetDevice");
      CheckSparseLaunch(aclrtMemset(SparsePointer(c), c.GetSize(), 0, c.GetSize()), "empty gather MM");
    }
    return;
  }
  LaunchGrouped(t, a, b, c, ia, ib, ic, {});
}

void GroupedSegmentMM(NDArray a, NDArray b, NDArray c, IdArray lens,
                      bool transpose, bool backward) {
  CHECK_EQ(c->ndim, backward ? 3 : 2);
  const int64_t groups = lens.NumElements();
  CHECK_EQ(groups, backward ? c->shape[0] : b->shape[0]);
  CHECK_EQ(c->shape[c->ndim - 1], b->shape[transpose ? 1 : b->ndim - 1]);
  if (backward) {
    CHECK_EQ(c->shape[1], a->shape[1]);
  } else {
    CHECK_EQ(c->shape[0], a->shape[0]);
  }
  auto ctx = a->ctx;
  if (lens->ctx != ctx) lens = lens.CopyTo(ctx);
  auto offsets = impl::CumSumAscend(AsNumBits(lens, 64), true);
  GroupedMMTiling t{a->shape[0], a->shape[0], b->shape[0], c->shape[0],
                    a->shape[1], c->shape[c->ndim - 1], c.NumElements(),
                    backward ? GroupedMM::SegmentOuter :
                        transpose ? GroupedMM::SegmentTranspose : GroupedMM::Segment,
                    FeatureCode(a), 0, 0, 0};
  LaunchGrouped(t, a, b, c, {}, {}, {}, offsets);
}
}  // namespace ascend

#define DGL_GATHER_MM_IMPL(Index, Feature)                                      \
  template <>                                                                   \
  void GatherMM<kDGLAscend, Index, Feature>(                                    \
      NDArray a, NDArray b, NDArray c, NDArray ia, NDArray ib) {                 \
    ascend::GroupedGatherMM(a, b, c, ia, ib, {});                               \
  }                                                                             \
  template <>                                                                   \
  void GatherMMScatter<kDGLAscend, Index, Feature>(                             \
      NDArray a, NDArray b, NDArray c, NDArray ia, NDArray ib, NDArray ic) {     \
    ascend::GroupedGatherMM(a, b, c, ia, ib, ic);                               \
  }
DGL_GATHER_MM_IMPL(int32_t, float)
DGL_GATHER_MM_IMPL(int64_t, float)
DGL_GATHER_MM_IMPL(int32_t, uint16_t)
DGL_GATHER_MM_IMPL(int64_t, uint16_t)
DGL_GATHER_MM_IMPL(int32_t, double)
DGL_GATHER_MM_IMPL(int64_t, double)
#undef DGL_GATHER_MM_IMPL

}  // namespace aten
}  // namespace dgl
#endif  // DGL_USE_ASCEND
