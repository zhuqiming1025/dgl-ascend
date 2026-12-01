"""Pinned CPU graph structures and independent CPU registrations on Ascend.

For graphs larger than NPU memory, materialize CSR on the CPU for outbound
sampling and walks, or CSC for inbound sampling, before calling pin_memory_().
A COO-only graph may need a full device-side conversion on each call. The
non-fused CSR/CSC sampler accesses pinned topology directly. The fused sampler
also allocates a per-node ID mapping.

A CANN host mapping belongs to one NPU at a time. DGL groups active views by
device within a process so multi-relation operations can acquire all their
inputs safely. Calls on another NPU wait until every active view is released,
even for disjoint arrays. Synchronize each kernel using a borrowed mapping
before releasing it and release borrowed views before switching devices.
"""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

import dgl
from dgl import backend as F
from dgl._ffi.runtime_ctypes import DGLArrayHandle
from dgl.utils import gather_pinned_tensor_rows, pin_memory_inplace
from dgl.utils.pin_memory import _CAPI_DGLIndexSelectCPUFromGPU


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="requires an Ascend device",
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("fmt,direction", [("csr", "out"), ("csc", "in"), ("coo", "in")])
def test_pinned_graph_sampling_and_queries(dtype, fmt, direction):
    src = torch.tensor([0, 2, 1, 2, 3], dtype=dtype)
    dst = torch.tensor([1, 1, 2, 3, 2], dtype=dtype)
    g = dgl.graph((src, dst)).formats(fmt)
    g.edata["w"] = torch.tensor([1.0, 0, 1, 1, 1], dtype=torch.float64)
    g.edata["mask"] = g.edata["w"].bool()
    cpu_seeds = torch.tensor([1, 2], dtype=dtype)
    seeds = cpu_seeds.npu()
    g.pin_memory_()
    try:
        for weight in (None, "w", "mask"):
            sub = g.sample_neighbors(seeds, 4, edge_dir=direction, prob=weight)
            assert sub.device == seeds.device
            eids = sub.edata[dgl.EID].cpu().long()
            endpoints = src if direction == "out" else dst
            selected = torch.isin(endpoints, cpu_seeds)
            if weight:
                selected &= g.edata["w"].bool()
            assert sorted(eids.tolist()) == selected.nonzero().flatten().tolist()
            u, v = sub.edges()
            torch.testing.assert_close(u.cpu(), src[eids])
            torch.testing.assert_close(v.cpu(), dst[eids])
        degrees = g.out_degrees if direction == "out" else g.in_degrees
        endpoints = src if direction == "out" else dst
        torch.testing.assert_close(
            degrees(seeds).cpu(),
            torch.tensor([(endpoints == n).sum() for n in cpu_seeds], dtype=dtype),
        )
        torch.testing.assert_close(g.edge_ids(src[:3].npu(), dst[:3].npu()).cpu(),
                                   torch.arange(3, dtype=dtype))
        assert g.sample_neighbors(seeds[:0], 1, edge_dir=direction).device == seeds.device
        assert dgl.sampling.select_topk(g, 0, "w", seeds, edge_dir=direction).device == seeds.device
        if fmt == "csc":
            mapping = {}
            for weight, count in ((None, 4), ("mask", 3)):
                block = g.sample_neighbors_fused(
                    seeds, 4, prob=weight, mapping=mapping
                )
                assert block.device == seeds.device == block.srcdata[dgl.NID].device
                torch.testing.assert_close(block.dstdata[dgl.NID], seeds)
                assert block.num_edges() == count
        if direction == "out":
            trace, eids = dgl.sampling.node2vec_random_walk(
                g, seeds, 1, 1, 2, prob="w", return_eids=True
            )
            assert trace.cpu().tolist() == [[1, 2, 3], [2, 3, 2]]
            assert eids.cpu().tolist() == [[2, 3], [3, 4]]
    finally:
        g.unpin_memory_()
    assert not g.is_pinned()
    assert not F.is_pinned(g.edata["w"])


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_pinned_metapath_walk(fmt):
    g = dgl.heterograph(
        {("u", "uv", "v"): ([0, 0, 1], [0, 1, 0]),
         ("v", "vu", "u"): ([0, 1], [1, 0])},
        num_nodes_dict={"u": 3, "v": 2},
    ).formats(fmt)
    g.edges["uv"].data["p"] = torch.tensor([0, 1, 1.0])
    g.edges["vu"].data["p"] = torch.tensor([1, 1.0])
    g.pin_memory_()
    try:
        seeds = torch.tensor([0, 2, 1], device="npu")
        for restart in (None, torch.zeros(2)):
            nodes, edges, types = dgl.sampling.random_walk(
                g, seeds, metapath=["uv", "vu"], prob="p",
                restart_prob=restart, return_eids=True,
            )
            assert nodes.device == seeds.device == edges.device == types.device
            assert nodes.cpu().tolist() == [[0, 1, 0], [2, -1, -1], [1, 0, 1]]
            assert edges.cpu().tolist() == [[1, 1], [-1, -1], [2, 0]]
            assert types.cpu().tolist() == [g.get_ntype_id(t) for t in ("u", "v", "u")]
    finally:
        g.unpin_memory_()


def test_overlapping_view_pin_owners():
    base = torch.arange(8192 * 2, dtype=torch.int32).reshape(-1, 2)
    left, right = base[10:1300], base[1100:3100]
    tail = base[3100:3102]
    indices = torch.tensor([0, 10, len(right) - 1], device="npu")
    h1 = pin_memory_inplace(left)
    assert F.is_pinned(left)
    assert not F.is_pinned(right)
    h2 = pin_memory_inplace(right)
    h3 = pin_memory_inplace(right[:])
    assert not F.is_pinned(tail)
    h1.unpin_memory_()
    del h2
    assert F.is_pinned(right)
    assert not F.is_pinned(left)
    torch.testing.assert_close(gather_pinned_tensor_rows(right, indices).cpu(),
                               right[[0, 10, -1]])
    h3.unpin_memory_()
    assert not F.is_pinned(right)


def test_dlpack_byte_offset_registration():
    base = torch.arange(60, dtype=torch.int64).reshape(20, 3)
    view = base[5:10]
    # DLPack producers can represent a slice with an allocation base and
    # nonzero byte_offset instead of an already-adjusted data pointer.
    capsule = torch.utils.dlpack.to_dlpack(view)
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    dl_tensor = ctypes.cast(get_pointer(capsule, b"dltensor"), DGLArrayHandle).contents
    dl_tensor.data = base.data_ptr()
    dl_tensor.byte_offset = view.data_ptr() - base.data_ptr()
    host = dgl.ndarray.from_dlpack(capsule)
    host.pin_memory_()
    try:
        assert F.is_pinned(view)
        assert not F.is_pinned(base[:5])
        ids = F.to_dgl_nd(torch.tensor([4, 0], device="npu"))
        actual = F.from_dgl_nd(_CAPI_DGLIndexSelectCPUFromGPU(host, ids))
        torch.testing.assert_close(actual.cpu(), base[[9, 5]])
    finally:
        host.unpin_memory_()
    assert not F.is_pinned(view)


@pytest.mark.skipif(not hasattr(torch, "npu") or torch.npu.device_count() < 2,
                    reason="requires two Ascend devices")
def test_two_devices_share_pinned_cpu_graph():
    g = dgl.graph(([0, 1, 2], [1, 2, 0])).formats("csr")
    g.pin_memory_()
    try:
        start = Barrier(2)

        def query(i):
            with torch.npu.device(i):
                seeds = torch.tensor([2, 0], device=f"npu:{i}")
                start.wait(timeout=30)
                for _ in range(8):
                    g1 = g.sample_neighbors(seeds, 1, edge_dir="out")
                    assert g1.device == seeds.device
                    assert sorted(g1.edata[dgl.EID].cpu().tolist()) == [0, 2]

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(query, (0, 1)))
    finally:
        g.unpin_memory_()
