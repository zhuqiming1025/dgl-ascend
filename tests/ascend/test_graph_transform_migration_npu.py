"""Ascend graph transforms, random-walk trace packing and PinSAGE ranking."""
import unittest

import torch
import dgl
from dgl.sampling.pinsage import _select_pinsage_neighbors


@unittest.skipUnless(hasattr(torch, "npu") and torch.npu.is_available(), "requires an Ascend device")
class TestGraphMigration(unittest.TestCase):
    def test_sort_by_tag(self):
        for dtype in (torch.int32, torch.int64):
            graph = dgl.graph(([1, 1, 2, 1, 0], [2, 0, 2, 2, 1]),
                              num_nodes=4, idtype=dtype)
            for method, fmt in ((dgl.sort_csr_by_tag, "csr"), (dgl.sort_csc_by_tag, "csc")):
                for kind, tags in (("node", [2, 1, 0, 1]), ("edge", [2, 1, 0, 1, 2])):
                    tags = torch.tensor(tags, dtype=torch.int64)
                    golden = method(graph, tags, tag_type=kind)
                    actual = method(graph.to("npu"), tags.npu(), tag_type=kind)
                    torch.testing.assert_close(actual.ndata["_TAG_OFFSET"].cpu(),
                                               golden.ndata["_TAG_OFFSET"])
                    for a, b in zip(actual.adj_tensors(fmt), golden.adj_tensors(fmt)):
                        torch.testing.assert_close(a.cpu(), b)
                empty = dgl.graph(([], []), num_nodes=2, idtype=dtype).to("npu")
                actual = method(empty, torch.empty(0, device="npu", dtype=dtype), tag_type="edge")
                self.assertEqual(tuple(actual.ndata["_TAG_OFFSET"].shape), (2, 1))

    def test_large_to_block(self):
        for dtype in (torch.int32, torch.int64):
            # Each relation alone exceeds the small unified-buffer hash table.
            n = 5000
            nodes = torch.arange(n, dtype=dtype)
            edges = {
                ("a", "writes", "b"): (nodes.roll(3), nodes.flip([0])),
                ("a", "reads", "b"): (nodes.flip([0]), nodes.roll(7)),
                ("b", "empty", "a"): (nodes[:0], nodes[:0]),
            }
            graph = dgl.heterograph(edges, idtype=dtype).to("npu")
            dst = {"b": nodes.roll(11).npu()}
            supplied = {"b": dst["b"], "a": nodes.roll(17).npu()}
            for include_dst in (False, True):
                for src_nodes in (None, supplied):
                    block = dgl.to_block(graph, dst, include_dst_in_src=include_dst,
                                         src_nodes=src_nodes)
                    torch.testing.assert_close(block.dstnodes["b"].data[dgl.NID], dst["b"])
                    if src_nodes is not None:
                        for t, ids in src_nodes.items():
                            torch.testing.assert_close(block.srcnodes[t].data[dgl.NID], ids)
                    elif include_dst:
                        torch.testing.assert_close(block.srcnodes["b"].data[dgl.NID], dst["b"])
                    for etype in edges:
                        src, target = block.edges(etype=etype, order="eid")
                        eid = block.edges[etype].data[dgl.EID].cpu().long()
                        u, v = edges[etype]
                        torch.testing.assert_close(block.srcnodes[etype[0]].data[dgl.NID][src.long()].cpu(), u[eid])
                        torch.testing.assert_close(block.dstnodes[etype[2]].data[dgl.NID][target.long()].cpu(), v[eid])
            with self.assertRaises(dgl.DGLError):
                dgl.to_block(graph, {"b": dst["b"][:-1]})

    def test_shared_compaction(self):
        for dtype in (torch.int32, torch.int64):
            graphs = [
                dgl.heterograph({
                    ("a", "ab", "b"): ([4, 1, 4], [3, 7, 0]),
                    ("b", "bb", "b"): ([], []),
                }, num_nodes_dict={"a": 7, "b": 9}, idtype=dtype),
                dgl.heterograph({
                    ("a", "ab", "b"): ([5, 1], [3, 6]),
                    ("b", "bb", "b"): ([2], [0]),
                }, num_nodes_dict={"a": 7, "b": 9}, idtype=dtype),
            ]
            keep = {"a": torch.tensor([2, 4], dtype=dtype)}
            for graph in graphs:
                for n in graph.ntypes:
                    graph.nodes[n].data["feat"] = torch.arange(graph.num_nodes(n))
            expect = dgl.compact_graphs(graphs, always_preserve=keep)
            actual = dgl.compact_graphs([g.to("npu") for g in graphs],
                                        always_preserve={"a": keep["a"].npu()})
            for got, ref in zip(actual, expect):
                for n in ref.ntypes:
                    self.assertEqual(got.num_nodes(n), ref.num_nodes(n))
                    torch.testing.assert_close(got.nodes[n].data["feat"].cpu(), ref.nodes[n].data["feat"])
                    torch.testing.assert_close(got.nodes[n].data[dgl.NID].cpu(), ref.nodes[n].data[dgl.NID])
                for e in ref.canonical_etypes:
                    for a, b in zip(got.edges(etype=e, order="eid"), ref.edges(etype=e, order="eid")):
                        torch.testing.assert_close(a.cpu(), b)

    def test_reorder_preserves_features(self):
        src = torch.tensor([3, 1, 2, 1, 0])
        dst = torch.tensor([0, 0, 0, 4, 1])
        g = dgl.graph((src, dst), num_nodes=6).to("npu")
        g.ndata["n"] = torch.arange(6, device="npu")
        g.edata["e"] = torch.arange(5, device="npu")
        nodes = torch.tensor([5, 4, 1, 2, 0, 3])
        for algorithm in ("custom", "src", "dst"):
            perm = [3, 0, 4, 1, 2]
            result = dgl.reorder_graph(
                g, node_permute_algo="custom", edge_permute_algo=algorithm,
                permute_config={"nodes_perm": nodes, "edges_perm": perm}, store_ids=True)
            rsrc, rdst = [x.cpu() for x in result.edges(order="eid")]
            eids = result.edata[dgl.EID].cpu()
            torch.testing.assert_close(result.edata["e"].cpu(), eids)
            torch.testing.assert_close(result.ndata["n"].cpu(), nodes)
            torch.testing.assert_close(nodes[rsrc], src[eids])
            torch.testing.assert_close(nodes[rdst], dst[eids])
            if algorithm == "custom":
                self.assertEqual(eids.tolist(), perm)
            else:
                keys = rsrc if algorithm == "src" else rdst
                self.assertTrue((keys[1:] >= keys[:-1]).all())
        self.assertNotIn("__orig__", g.edata)

    def test_pack_traces(self):
        for dtype in (torch.int32, torch.int64):
            traces = torch.tensor([[4, 3, -1], [1, 5, 2], [-1, -1, -1]], dtype=dtype)
            types = torch.tensor([1, 0, 1], dtype=dtype)
            expected = dgl.sampling.pack_traces(traces, types)
            for x, y in zip(dgl.sampling.pack_traces(traces.npu(), types.npu()), expected):
                torch.testing.assert_close(x.cpu(), y)

    def test_pinsage_neighborhood(self):
        for dtype in (torch.int32, torch.int64):
            groups = [[1, 3, 3, 1, 4, -1], [-1]*6, [0, 1, 2, 3, 4, 5]]
            src = torch.tensor(groups, dtype=dtype).flatten()
            dst = torch.tensor([4]*6+[1]*6+[3]*6, dtype=dtype)
            for k in (0, 1, 3, 20):
                expected = _select_pinsage_neighbors(src.clone(), dst, 6, k)
                actual = _select_pinsage_neighbors(src.npu(), dst.npu(), 6, k)
                for x, y in zip(actual, expected):
                    torch.testing.assert_close(x.cpu(), y)

    def test_pinsage_public_sampler(self):
        for dtype in (torch.int32, torch.int64):
            ids = torch.arange(4, dtype=dtype)
            graph = dgl.heterograph({
                ("user", "uses", "item"): (ids, ids),
                ("item", "back", "user"): (ids, ids),
            }).to("npu")
            # Each two-hop walk returns to its seed. Three walks of two
            # traversals each give exactly six visits per requested node.
            sampler = dgl.sampling.PinSAGESampler(graph, "user", "item", 2, 0, 3, 2)
            seeds = torch.tensor([0, 2, 3], dtype=dtype, device=graph.device)
            result = sampler(seeds)
            u, v = result.edges()
            self.assertEqual(result.device, graph.device)
            torch.testing.assert_close(u, seeds)
            torch.testing.assert_close(v, seeds)
            self.assertEqual(result.edata["weights"].cpu().tolist(), [6, 6, 6])


if __name__ == "__main__":
    unittest.main()
