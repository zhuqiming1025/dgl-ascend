"""CPU reference checks for sparse products, sums and traversal frontiers."""
import dgl
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend device required",
)


def edge_values(graph):
    src, dst = graph.cpu().edges()
    return sorted(zip(src.tolist(), dst.tolist(), graph.edata["w"].cpu().tolist()))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weighted_csr(idtype, dtype):
    # Row 2 has two edges to the same column. Their weights cancel exactly.
    src = torch.tensor([2, 0, 2, 1], dtype=idtype)
    dst = torch.tensor([0, 1, 0, 2], dtype=idtype)
    a = dgl.graph((src, dst), num_nodes=4)
    b = dgl.graph((dst, src), num_nodes=4)
    a.edata["w"] = torch.tensor([2, 3, -2, 5], dtype=dtype)
    b.edata["w"] = torch.tensor([1, -2, 3, 7], dtype=dtype)
    aa, bb = a.to("npu"), b.to("npu")
    for actual, expected in [
        (dgl.adj_product_graph(aa, bb, "w"), dgl.adj_product_graph(a, b, "w")),
        (dgl.adj_sum_graph([aa, bb, aa], "w"), dgl.adj_sum_graph([a, b, a], "w")),
    ]:
        assert actual.device.type == "npu"
        assert actual.idtype == idtype
        assert actual.edata["w"].dtype == dtype
        assert edge_values(actual) == edge_values(expected)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_traversal_frontiers(idtype):
    g = dgl.graph(([1, 0, 0, 4, 3], [2, 1, 2, 5, 4]), num_nodes=7, idtype=idtype)
    npu = g.to("npu")

    def check(actual, expected):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert a.device.type == "npu"
            torch.testing.assert_close(a.cpu(), b)

    for reverse in (False, True):
        check(dgl.topological_nodes_generator(npu, reverse),
              dgl.topological_nodes_generator(g, reverse))
        seeds = torch.tensor([0, 3, 6] if not reverse else [2, 5, 6], dtype=idtype)
        check(dgl.dfs_edges_generator(npu, seeds.to("npu"), reverse),
              dgl.dfs_edges_generator(g, seeds, reverse))
        for actual, expected in zip(
            dgl.dfs_labeled_edges_generator(npu, seeds.to("npu"), reverse, True, True),
            dgl.dfs_labeled_edges_generator(g, seeds, reverse, True, True),
        ):
            check(actual, expected)


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
def test_per_etype_respects_edge_weights(fmt):
    graph = dgl.graph(([2, 0, 1, 1, 0, 2], [1, 2, 0, 2, 1, 0]), num_nodes=4)
    graph = graph.formats(fmt).to("npu")
    nodes = torch.arange(4, device="npu")
    # EIDs [0, 3) and [3, 6) form two logical edge types.
    weights = [torch.tensor([0, 1, 1], device="npu", dtype=torch.float32), None]
    picked = dgl.sampling.sample_etype_neighbors(
        graph, nodes, [0, 3, 6], torch.tensor([-1, -1]), prob=weights,
        edge_dir="out" if fmt == "csr" else "in",
    )
    assert sorted(picked.edata[dgl.EID].cpu().tolist()) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("replace", [False, True])
def test_global_negative_sampling(replace):
    graph = dgl.graph(([3, 1, 0], [2, 4, 1]), num_nodes=50).to("npu")
    src, dst = dgl.sampling.global_uniform_negative_sampling(
        graph, 16, exclude_self_loops=True, replace=replace)
    assert src.device.type == dst.device.type == "npu"
    edges = list(zip(src.cpu().tolist(), dst.cpu().tolist()))
    assert edges and len(edges) <= 16
    assert not (set(edges) & {(3, 2), (1, 4), (0, 1)})
    assert all(u != v for u, v in edges)
    if not replace:
        assert len(edges) == len(set(edges))


def test_topological_cycle_and_empty_dfs():
    cycle = dgl.graph(([0, 1], [1, 0]), num_nodes=3).to("npu")
    with pytest.raises(dgl.DGLError, match="loop detected"):
        dgl.topological_nodes_generator(cycle)
    edges, labels = dgl.dfs_labeled_edges_generator(cycle, [2])
    assert len(edges) == len(labels) == 0
