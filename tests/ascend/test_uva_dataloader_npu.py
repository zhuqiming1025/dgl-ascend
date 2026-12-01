"""Public classic-DataLoader UVA path with pinned graph structure and features."""

import dgl
import pytest
import torch
from dgl import backend as F
from dgl.dataloading import DataLoader, NeighborSampler

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="requires an Ascend device",
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("device_from_indices", [False, True])
def test_uva_multilayer_loader(dtype, device_from_indices):
    device = torch.device("npu", torch.npu.device_count() - 1)
    src = torch.tensor([2, 0, 3, 2, 1, 0, 4], dtype=dtype)
    dst = torch.tensor([1, 3, 1, 3, 2, 1, 3], dtype=dtype)
    graph = dgl.graph((src, dst), num_nodes=6)
    # Pin a row view and a boolean feature in place.
    features = torch.arange(56, dtype=torch.float32).reshape(8, 7)[1:-1]
    mask = torch.arange(6).remainder(2).bool()
    scores = torch.arange(len(src)) + 10
    graph.ndata["features"] = features
    graph.ndata["mask"] = mask
    graph.edata["scores"] = scores
    sampler = NeighborSampler([-1, -1], prefetch_node_feats=["features", "mask"],
                              prefetch_edge_feats=["scores"])
    seeds = torch.tensor([3, 1, 5], dtype=dtype)
    loader = DataLoader(graph, seeds.to(device) if device_from_indices else seeds, sampler,
                        device=None if device_from_indices else device, use_uva=True,
                        batch_size=2, num_workers=0)
    try:
        assert graph.device.type == "cpu" and graph.is_pinned()
        assert F.is_pinned(features) and F.is_pinned(mask)
        # Writes after pinning must be visible through the same CPU storage.
        features.add_(17)
        outputs = []
        for inputs, batch, blocks in loader:
            outputs.extend(batch.cpu().tolist())
            assert inputs.device == batch.device == device
            first = blocks[0].srcdata
            torch.testing.assert_close(first["features"].cpu(), features[inputs.cpu().long()])
            torch.testing.assert_close(first["mask"].cpu(), mask[inputs.cpu().long()])
            for block in blocks:
                assert block.device == device
                u, v = block.edges(order="eid")
                eids = block.edata[dgl.EID].cpu().long()
                torch.testing.assert_close(block.edata["scores"].cpu(), scores[eids])
                torch.testing.assert_close(block.srcdata[dgl.NID][u.long()].cpu(), src[eids])
                torch.testing.assert_close(block.dstdata[dgl.NID][v.long()].cpu(), dst[eids])
        assert outputs == seeds.tolist()
    finally:
        graph.unpin_memory_()
    assert not graph.is_pinned() and not F.is_pinned(features)


def test_shared_feature_owners():
    backing = torch.arange(512, dtype=torch.float32)
    features = backing[40:52].view(4, 3)
    neighbor = backing[60:72].view(4, 3)
    graphs = [
        dgl.graph(([0, 1], [2, 3]), num_nodes=4) for _ in range(2)
    ]
    for graph in graphs:
        graph.ndata["f"] = features
        graph.create_formats_()
    try:
        for graph in graphs:
            graph.pin_memory_()
        assert F.is_pinned(features) and not F.is_pinned(neighbor)
        graphs[0].unpin_memory_()
        assert F.is_pinned(features)
        ids = torch.tensor([3, 1], device="npu")
        torch.testing.assert_close(
            dgl.utils.gather_pinned_tensor_rows(features, ids).cpu(), features[[3, 1]]
        )
    finally:
        for graph in graphs:
            graph.unpin_memory_()
    assert not F.is_pinned(features)


def test_uva_heterograph_loader():
    edges = {
        ("user", "reads", "item"): ([2, 0, 1], [0, 1, 1]),
        ("item", "read_by", "user"): ([1, 1, 0], [0, 1, 2]),
    }
    edges[("author", "writes", "item")] = ([], [])
    graph = dgl.heterograph(edges)
    for ntype in graph.ntypes:
        graph.nodes[ntype].data["value"] = torch.arange(graph.num_nodes(ntype)) + 10
    graph.edges["writes"].data["empty"] = torch.empty((0, 3))
    device = torch.device("npu", torch.npu.device_count() - 1)
    sampler = NeighborSampler(
        [-1, -1], prefetch_node_feats={t: ["value"] for t in graph.ntypes},
        prefetch_edge_feats={("author", "writes", "item"): ["empty"]},
    )
    loader = DataLoader(graph, {"item": torch.tensor([1])}, sampler,
                        device=device, use_uva=True, batch_size=1, num_workers=0)
    try:
        inputs, _, blocks = next(iter(loader))
        for ntype, ids in inputs.items():
            actual = blocks[0].srcnodes[ntype].data["value"]
            torch.testing.assert_close(actual.cpu(), ids.cpu() + 10)
        for block in blocks:
            assert block.device == device
            empty = block.edges["writes"].data["empty"]
            assert empty.shape == (0, 3) and empty.device == device
            for etype in block.canonical_etypes:
                left, right = block.edges(etype=etype, order="eid")
                eid = block.edges[etype].data[dgl.EID].cpu()
                src, dst = edges[etype]
                torch.testing.assert_close(block.srcnodes[etype[0]].data[dgl.NID][left].cpu(),
                                           torch.tensor(src, dtype=graph.idtype)[eid])
                torch.testing.assert_close(block.dstnodes[etype[2]].data[dgl.NID][right].cpu(),
                                           torch.tensor(dst, dtype=graph.idtype)[eid])
    finally:
        graph.unpin_memory_()
