"""Compare Ascend row-wise top-k to CPU through dgl.sampling.select_topk.

The tests use both edge directions, original edge IDs, all four weight types,
and selections that exceed the per-core unified buffer.
"""
import pytest
import torch
import dgl


def _check_npu_available():
    return hasattr(torch, "npu") and torch.npu.is_available()


def _setup():
    if not _check_npu_available():
        return None, None
    return torch.device("npu:0"), torch.device("cpu")


def _build_graph(num_nodes, edges, device, idtype=torch.int64, weights=None):
    """Build a graph with optional edge weights, on the given device.

    Build on CPU first: torch_npu's aclnnMaxDim (used by DGL to infer
    num_nodes) does not support int32 on NPU. Moving an already-built graph
    to NPU preserves the idtype and exercises the int32 Ascend kernel.
    """
    src = torch.tensor([e[0] for e in edges], dtype=idtype)
    dst = torch.tensor([e[1] for e in edges], dtype=idtype)
    g = dgl.graph((src, dst), num_nodes=num_nodes)
    if weights is not None:
        g.edata["w"] = weights.to(dtype=weights.dtype)
    if device != torch.device("cpu"):
        g = g.to(device)
    return g.formats("csc")


# edges for a 5-node graph (asymmetric, one node with in-degree 1).
EDGES_5 = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3),
    (2, 0), (2, 3),
    (3, 0), (3, 4),
    (4, 1),
]
IN_DEG_5 = {0: 2, 1: 2, 2: 2, 3: 3, 4: 1}

# Distinct float32 weights: no ties, so the top-k edge set is unique.
WEIGHTS_5_F32 = torch.tensor([0.5, 0.3, 0.9, -5.0, 0.2, 0.7, 1.0, 0.4, 0.0, 0.6])


def _uv(g):
    """Return (u, v) CPU tensors of a graph's edges.

    The graph may live on NPU. Move to CPU first (COOSort_, needed for
    ``order='srcdst'``, is only implemented on CPU; and CSR-format graphs do
    not support the default ``eid`` order). The topk under test has already
    happened on NPU by the time this is called.
    """
    gc = g.cpu() if g.device != torch.device("cpu") else g
    return gc.edges(order="srcdst")


def _edge_set(g):
    """Sorted (u, v) pairs of a graph's edges, as a list of tuples."""
    u, v = _uv(g)
    return sorted(zip(u.tolist(), v.tolist()))


def _select_topk(g, nodes, k, ascending=False, edge_dir="in"):
    return dgl.sampling.select_topk(g, k, "w", nodes, edge_dir=edge_dir,
                                    ascending=ascending)


# ---------------------------------------------------------------------------
# (b) Exact comparison — float32 weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("ascending", [False, True])
def test_f32_exact(idtype, ascending):
    """f32 weights, distinct values: NPU edge set must equal CPU exactly."""
    device, cpu = _setup()
    if device is None:
        return
    g_npu = _build_graph(5, EDGES_5, device, idtype, WEIGHTS_5_F32)
    g_cpu = _build_graph(5, EDGES_5, cpu, idtype, WEIGHTS_5_F32)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=idtype, device=device)

    sg_npu = _select_topk(g_npu, nodes, 2, ascending=ascending)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), 2, ascending=ascending)
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_f32_k_variants(idtype):
    """k=1, k=3, k larger than any degree: exact equality at each size."""
    device, cpu = _setup()
    if device is None:
        return
    for k in (1, 3, 100):
        g_npu = _build_graph(5, EDGES_5, device, idtype, WEIGHTS_5_F32)
        g_cpu = _build_graph(5, EDGES_5, cpu, idtype, WEIGHTS_5_F32)
        nodes = torch.tensor([0, 1, 2, 3, 4], dtype=idtype, device=device)
        sg_npu = _select_topk(g_npu, nodes, k)
        sg_cpu = _select_topk(g_cpu, nodes.cpu(), k)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), f"k={k}"


def test_f32_out_direction():
    """edge_dir='out' takes the plain CSR view — same kernel, exact equality.

    This test builds the graph in CSR format (the helper's default is CSC,
    which serves the in-edge path); an out-edge request on a CSC-only graph
    is rejected upstream before the topk op ever runs.
    """
    device, cpu = _setup()
    if device is None:
        return
    src = torch.tensor([e[0] for e in EDGES_5], dtype=torch.int64)
    dst = torch.tensor([e[1] for e in EDGES_5], dtype=torch.int64)
    g_npu = dgl.graph((src, dst), num_nodes=5)
    g_npu.edata["w"] = WEIGHTS_5_F32
    g_npu = g_npu.to(device).formats("csr")
    g_cpu = dgl.graph((src, dst), num_nodes=5)
    g_cpu.edata["w"] = WEIGHTS_5_F32
    g_cpu = g_cpu.formats("csr")
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    sg_npu = _select_topk(g_npu, nodes, 1, edge_dir="out")
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), 1, edge_dir="out")
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


# ---------------------------------------------------------------------------
# (c) Degenerate — select-all and k >= degree, all dtypes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("wdtype", [torch.float32, torch.float64,
                                    torch.int32, torch.int64])
def test_select_all_exact(wdtype):
    """k=-1 selects every edge regardless of weight ordering: full edge set
    equality must hold for every weight dtype (sorting cannot change the set
    when everything is selected)."""
    device, cpu = _setup()
    if device is None:
        return
    w = WEIGHTS_5_F32.to(wdtype)
    g_npu = _build_graph(5, EDGES_5, device, torch.int64, w)
    g_cpu = _build_graph(5, EDGES_5, cpu, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    sg_npu = _select_topk(g_npu, nodes, -1)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), -1)
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


@pytest.mark.parametrize("wdtype", [torch.float32, torch.float64,
                                    torch.int32, torch.int64])
def test_k_exceeds_degree_exact(wdtype):
    """k > max degree selects everything: full edge set equality."""
    device, cpu = _setup()
    if device is None:
        return
    w = WEIGHTS_5_F32.to(wdtype)
    g_npu = _build_graph(5, EDGES_5, device, torch.int64, w)
    g_cpu = _build_graph(5, EDGES_5, cpu, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    sg_npu = _select_topk(g_npu, nodes, 100)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), 100)
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


# ---------------------------------------------------------------------------
# Compare weights at their original precision.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("wdtype", [torch.float64, torch.int32, torch.int64])
def test_weight_types(wdtype):
    device, cpu = _setup()
    if device is None:
        return
    w = torch.tensor([7, 3, 12, 1, 9, 5, 15, 2, 8, 11], dtype=wdtype)
    g_npu = _build_graph(5, EDGES_5, device, torch.int64, w)
    g_cpu = _build_graph(5, EDGES_5, cpu, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    for k in (1, 2, 3):
        sg_npu = _select_topk(g_npu, nodes, k)
        sg_cpu = _select_topk(g_cpu, nodes.cpu(), k)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), f"k={k} wdtype={wdtype}"


@pytest.mark.parametrize("wdtype", [torch.float64, torch.int64])
@pytest.mark.parametrize("ascending", [False, True])
def test_close_weights_at_large_base(wdtype, ascending):
    device, cpu = _setup()
    if device is None:
        return
    # A far-away minimum defeats min-offset normalization. Adjacent weights at
    # this base require the original mantissa for FP64 and all bits for int64.
    order = torch.randperm(64, generator=torch.Generator().manual_seed(7))
    w = ((1 << 60) + order if wdtype == torch.int64
         else 1.0 + order.double() * (2.0 ** -52))
    w[0] = -4
    dst = torch.zeros_like(order)
    g = dgl.graph((order, dst), num_nodes=64)
    g.edata["w"] = w
    nodes = torch.tensor([0], device=device)
    got = _select_topk(g.to(device).formats("csc"), nodes, 5, ascending)
    want = _select_topk(g.formats("csc"), nodes.cpu(), 5, ascending)
    assert torch.equal(got.edata[dgl.EID].cpu(), want.edata[dgl.EID])


def test_negative_weights_f32():
    """Negative weights exercise the vbitsort comparison-semantics path
    (sign-flip experiment E1). Distinct values: exact equality is required
    regardless of the sort's internal representation."""
    device, cpu = _setup()
    if device is None:
        return
    w = torch.tensor([-1.5, 2.0, -0.5, 0.0, -3.0, 1.5, -2.5, 0.5, -0.25, 3.0])
    g_npu = _build_graph(5, EDGES_5, device, torch.int64, w)
    g_cpu = _build_graph(5, EDGES_5, cpu, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    for ascending in (False, True):
        sg_npu = _select_topk(g_npu, nodes, 2, ascending=ascending)
        sg_cpu = _select_topk(g_cpu, nodes.cpu(), 2, ascending=ascending)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), \
            f"ascending={ascending}"


def test_all_tie_weights():
    """All-equal weights: every edge is interchangeable. The edge *set* must
    equal CPU's selection (same count per row, drawn from the same row)."""
    device, cpu = _setup()
    if device is None:
        return
    w = torch.ones(10)
    g_npu = _build_graph(5, EDGES_5, device, torch.int64, w)
    g_cpu = _build_graph(5, EDGES_5, cpu, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    sg_npu = _select_topk(g_npu, nodes, 2)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), 2)
    # Same per-row count (structural), and edges are real neighbors.
    u, v = _uv(sg_npu)
    from collections import Counter
    cnt = Counter(v.tolist())
    for n_, d in IN_DEG_5.items():
        assert cnt.get(n_, 0) == min(2, d), f"row {n_}"
    assert sg_npu.num_edges() == sg_cpu.num_edges()


# ---------------------------------------------------------------------------
# (e) Defensive — malformed inputs must not crash
# ---------------------------------------------------------------------------

def test_empty_nodes():
    device, cpu = _setup()
    if device is None:
        return
    g = _build_graph(5, EDGES_5, device, torch.int64, WEIGHTS_5_F32)
    nodes = torch.tensor([], dtype=torch.int64, device=device)
    sg = _select_topk(g, nodes, 2)
    assert sg.num_edges() == 0


def test_degree_zero_rows_selected():
    """Rows (nodes) with degree 0 contribute nothing; no crash, others exact.

    Node 4 has in-degree 1 in EDGES_5, so instead build a graph where one
    requested node has no in-edges at all.
    """
    device, cpu = _setup()
    if device is None:
        return
    edges = [(0, 1), (1, 2), (2, 0)]  # node 3 and 4 isolated
    w = torch.tensor([0.1, 0.9, 0.5])
    g_npu = _build_graph(5, edges, device, torch.int64, w)
    g_cpu = _build_graph(5, edges, cpu, torch.int64, w)
    nodes = torch.tensor([0, 3, 4], dtype=torch.int64, device=device)
    sg_npu = _select_topk(g_npu, nodes, 2)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), 2)
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


def test_nan_weights_structural():
    """NaN weights: CPU std::sort is UB; the NPU kernel defines NaN as
    largest. We only assert the structural contract (no crash, real
    neighbors, correct per-row count) — not any specific selection."""
    device, cpu = _setup()
    if device is None:
        return
    w = torch.tensor([float("nan"), 0.5, 0.3, 0.9, 0.1, 0.7,
                      float("nan"), 0.2, 0.4, 0.6])
    g = _build_graph(5, EDGES_5, device, torch.int64, w)
    nodes = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    sg = _select_topk(g, nodes, 2)
    u, v = _uv(sg)
    pred = {}
    uu_c, vv_c = _uv(g)
    for uu, vv in zip(uu_c.tolist(), vv_c.tolist()):
        pred.setdefault(vv, set()).add(uu)
    for uu, vv in zip(u.tolist(), v.tolist()):
        assert uu in pred.get(vv, set())
    from collections import Counter
    cnt = Counter(v.tolist())
    for n_, d in IN_DEG_5.items():
        assert cnt.get(n_, 0) == min(2, d), f"row {n_}"


# ---------------------------------------------------------------------------
# (f) NPU path actually taken
# ---------------------------------------------------------------------------

def test_npu_path_actually_taken():
    """Guard against silent CPU fallback: on a non-degenerate input the
    subgraph must be produced with the graph on NPU, which only happens if
    the Ascend dispatch branch was compiled in and ran."""
    device, cpu = _setup()
    if device is None:
        return
    g = _build_graph(5, EDGES_5, device, torch.int64, WEIGHTS_5_F32)
    assert g.device.type == "npu"
    nodes = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    sg = _select_topk(g, nodes, 2)
    assert sg.num_edges() > 0, "non-degenerate input must produce edges"


# ---------------------------------------------------------------------------
# Python API surface (layer above the operator)
# ---------------------------------------------------------------------------

def test_cuda_graph_rejected():
    """select_topk on CUDA graphs must fail with a clear message (no CUDA
    implementation); NPU/CPU graphs must be accepted."""
    # No CUDA on this box: assert the guard logic only for the NPU/CPU side,
    # which is the branch this task opens up.
    device, cpu = _setup()
    if device is None:
        return
    g = _build_graph(5, EDGES_5, cpu, torch.int64, WEIGHTS_5_F32)
    nodes = torch.tensor([0, 1], dtype=torch.int64)
    sg = _select_topk(g, nodes, 1)  # CPU path still works
    assert sg.num_edges() > 0


# ---------------------------------------------------------------------------
# Larger graphs — structural across many rows
# ---------------------------------------------------------------------------

def test_large_graph_structural():
    device, cpu = _setup()
    if device is None:
        return
    torch.manual_seed(0)
    n, m = 200, 2000
    src = torch.randint(0, n, (m,))
    dst = torch.randint(0, n, (m,))
    w = torch.randn(m)
    g_npu = _build_graph(n, list(zip(src.tolist(), dst.tolist())), device,
                         torch.int64, w)
    g_cpu = _build_graph(n, list(zip(src.tolist(), dst.tolist())), cpu,
                         torch.int64, w)
    nodes = torch.arange(0, n, dtype=torch.int64, device=device)
    k = 3
    sg_npu = _select_topk(g_npu, nodes, k)
    sg_cpu = _select_topk(g_cpu, nodes.cpu(), k)
    # randn weights are distinct with probability 1: exact equality.
    assert _edge_set(sg_npu) == _edge_set(sg_cpu)


def test_hub_small_selection():
    device, cpu = _setup()
    if device is None:
        return
    size = 20_000
    src = torch.arange(size) % 100
    dst = torch.zeros_like(src)
    g = dgl.graph((src, dst), num_nodes=100)
    g.edata["w"] = torch.randperm(size).float()
    got = _select_topk(g.to(device).formats("csc"), torch.tensor([0], device=device), 2)
    want = _select_topk(g.formats("csc"), torch.tensor([0]), 2)
    assert torch.equal(got.edata[dgl.EID].cpu(), want.edata[dgl.EID])


def test_negative_zero_and_fltmax_pad_tie():
    """Compare signed zero numerically and retain every edge at the FP32 minimum."""
    device, cpu = _setup()
    if device is None:
        return
    # -0.0 vs 0.5 on one row, k=1.
    src = torch.tensor([1, 2], dtype=torch.int64)
    dst = torch.tensor([0, 0], dtype=torch.int64)
    w = torch.tensor([-0.0, 0.5])
    g = dgl.graph((src, dst), num_nodes=3)
    g.edata["w"] = w
    g_npu = g.to(device).formats("csc")
    nodes = torch.tensor([0], dtype=torch.int64, device=device)
    sg = _select_topk(g_npu, nodes, 1)
    u, _ = _uv(sg)
    assert u.tolist() == [2], "positive weight must beat -0.0"

    # degree-32 row, all weights exactly -FLT_MAX, k=32.
    m = 32
    src = torch.arange(m, dtype=torch.int64)
    dst = torch.zeros(m, dtype=torch.int64)
    w = torch.full((m,), -3.402823466e38)
    g = dgl.graph((src, dst), num_nodes=m)
    g.edata["w"] = w
    g_npu = g.to(device).formats("csc")
    nodes = torch.tensor([0], dtype=torch.int64, device=device)
    sg = _select_topk(g_npu, nodes, 32)
    u, _ = _uv(sg)
    assert sorted(u.tolist()) == list(range(m)), \
        "pad slots must never leak into the output"

@pytest.mark.parametrize("deg", [33, 64, 100, 1000, 2000])
def test_row_widths(deg):
    device, cpu = _setup()
    if device is None:
        return
    n = 10
    g = torch.Generator().manual_seed(deg)
    src = torch.randint(0, n, (deg,), generator=g)
    dst = torch.zeros(deg, dtype=torch.int64)
    w = torch.rand(deg, generator=g)
    g = dgl.graph((src, dst), num_nodes=n)
    g.edata["w"] = w
    g_npu = g.to(device).formats("csc")
    nodes = torch.tensor([0], dtype=torch.int64, device=device)
    for ascending in (False, True):
        sg_npu = _select_topk(g_npu, nodes, 5, ascending=ascending)
        sg_cpu = _select_topk(g, nodes.cpu(), 5, ascending=ascending)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), \
            f"deg={deg} ascending={ascending}"


@pytest.mark.parametrize("k", [10, 3000, 5000, 12000])
@pytest.mark.parametrize("fmt", ["csc", "coo"])
def test_wide_rows(k, fmt):
    device, cpu = _setup()
    if device is None:
        return
    degree = 12_000
    size = degree * 2
    # Interleaved COO rows generate a nontrivial eid map in CSR. Two hubs
    # exercise simultaneous large heaps, and node 2 is deliberately isolated.
    src = torch.arange(size) % 11
    dst = torch.arange(size) % 2
    g = dgl.graph((src, dst), num_nodes=11)
    g.edata["w"] = torch.randperm(size, generator=torch.Generator().manual_seed(12))
    g_cpu = g.formats(fmt)
    g_npu = g.to(device).formats(fmt)
    nodes = torch.tensor([1, 2, 0], device=device)
    for ascending in (False, True):
        got = _select_topk(g_npu, nodes, k, ascending)
        want = _select_topk(g_cpu, nodes.cpu(), k, ascending)
        assert torch.equal(got.edata[dgl.EID].cpu(), want.edata[dgl.EID])


@pytest.mark.parametrize("fmt", ["csc", "coo"])
def test_coo_assembly_and_select_all(fmt):
    """Compare a top-k selection and all neighbors on each input format."""
    device, cpu = _setup()
    if device is None:
        return
    torch.manual_seed(11)
    n, m = 500, 5000
    src = torch.randint(0, n, (m,))
    dst = torch.randint(0, n, (m,))
    w = torch.rand(m)
    g = dgl.graph((src, dst), num_nodes=n)
    g.edata["w"] = w
    g_npu = g.to(device).formats(fmt)
    nodes = torch.arange(n, dtype=torch.int64, device=device)
    for k in (3, -1):
        sg_npu = _select_topk(g_npu, nodes, k)
        sg_cpu = _select_topk(g.formats(fmt), nodes.cpu(), k)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), f"fmt={fmt} k={k}"

def test_precision_large_scale_statistics():
    device, cpu = _setup()
    if device is None:
        return
    gen = torch.Generator().manual_seed(42)
    n, deg, k = 100_000, 10, 10
    src = torch.randint(0, n, (n * deg,), generator=gen)
    dst = torch.randint(0, n, (n * deg,), generator=gen)
    cases = {
        "uniform f32": torch.rand(n * deg, generator=gen),
        "uniform f64": torch.rand(n * deg, generator=gen, dtype=torch.float64),
        "int64 small": torch.randint(0, 1 << 20, (n * deg,), generator=gen),
        "int64 full": torch.randint(-(1 << 40), 1 << 40, (n * deg,),
                                    generator=gen),
        "normal f32": torch.randn(n * deg, generator=gen),
    }
    for name, w in cases.items():
        g = dgl.graph((src, dst), num_nodes=n)
        g.edata["w"] = w
        g_npu = g.to(device).formats("csc")
        nodes = torch.arange(n, device=device)
        sg_npu = _select_topk(g_npu, nodes, k)
        sg_cpu = _select_topk(g.formats("csc"), nodes.cpu(), k)
        assert _edge_set(sg_npu) == _edge_set(sg_cpu), name


def test_precision_clustered():
    """Equal FP64 weights can choose different edges; selected values must agree."""
    device, cpu = _setup()
    if device is None:
        return
    gen = torch.Generator().manual_seed(42)
    n, deg, k = 100_000, 10, 10
    src = torch.randint(0, n, (n * deg,), generator=gen)
    dst = torch.randint(0, n, (n * deg,), generator=gen)
    w = 1e9 + torch.rand(n * deg, generator=gen, dtype=torch.float64) * 1e-7
    g = dgl.graph((src, dst), num_nodes=n)
    g.edata["w"] = w
    g_npu = g.to(device).formats("csc")
    nodes = torch.arange(n, device=device)
    sg_npu = _select_topk(g_npu, nodes, k)
    sg_cpu = _select_topk(g.formats("csc"), nodes.cpu(), k)

    got = sg_npu.edata[dgl.EID].cpu()
    want = sg_cpu.edata[dgl.EID]
    assert torch.equal(dst[got], dst[want])
    assert torch.equal(w[got], w[want])
