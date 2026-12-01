"""Device graph reordering, true METIS objectives, and HALO ownership on Ascend."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import dgl
import torch
from dgl.transforms.functional import rcmk_perm


def grid(width):
    v = torch.arange(width * width).view(width, width)
    src = torch.cat(
        [v[:-1].flatten(), v[:, :-1].flatten(), v[1:, 1:].flatten()]
    )
    dst = torch.cat(
        [v[1:].flatten(), v[:, 1:].flatten(), v[:-1, :-1].flatten()]
    )
    return dgl.graph((src, dst))


def quality(g, labels, k, objective):
    src, dst = g.edges(order="eid")
    cross = labels[src] != labels[dst]
    if objective == "cut":
        return cross.sum().item()
    # Input is directed; METIS counts distinct remote partitions touching
    # each vertex in the symmetrized graph.
    remote = torch.cat(
        (
            src[cross] * k + labels[dst[cross]],
            dst[cross] * k + labels[src[cross]],
        )
    )
    return remote.unique().numel()


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend"
)
class TestGraphPartition(unittest.TestCase):
    def test_rcmk_bandwidth_and_formats(self):
        path = torch.tensor([12, 0, 8, 4, 6, 2, 11, 9, 3, 7, 1, 10, 5])
        # A scrambled path with a parallel edge, self-loop, and isolated vertices.
        src = torch.cat((path[:-1], path[:1], path[6:7]))
        dst = torch.cat((path[1:], path[1:2], path[6:7]))
        g = dgl.graph((src, dst), num_nodes=16)
        reference = torch.from_numpy(rcmk_perm(g))

        def bandwidth(perm):
            pos = perm.argsort()
            return (pos[src] - pos[dst]).abs().max().item()

        self.assertEqual(bandwidth(reference), 1)
        for fmt in ("csr", "csc", "coo"):
            for dtype in (torch.int32, torch.int64):
                graph = g.astype(dtype).formats(fmt).to("npu")
                graph.ndata["vertex"] = torch.arange(16, device=graph.device)
                graph.edata["edge"] = torch.arange(
                    len(src), device=graph.device
                )
                for algorithm in ("rcmk", "metis"):
                    out = dgl.reorder_graph(
                        graph,
                        node_permute_algo=algorithm,
                        permute_config={"k": 2},
                    )
                    nids = out.ndata[dgl.NID].cpu()
                    eids = out.edata[dgl.EID].cpu().long()
                    self.assertEqual(nids.dtype, dtype)
                    torch.testing.assert_close(
                        nids.sort().values.long(), torch.arange(16)
                    )
                    self.assertEqual(graph.formats()["created"], [fmt])
                    if algorithm == "rcmk":
                        self.assertEqual(bandwidth(nids), bandwidth(reference))
                    rs, rd = [x.cpu().long() for x in out.edges(order="eid")]
                    torch.testing.assert_close(nids[rs].long(), src[eids])
                    torch.testing.assert_close(nids[rd].long(), dst[eids])
                    torch.testing.assert_close(
                        out.ndata["vertex"].cpu(), nids.long()
                    )
                    torch.testing.assert_close(out.edata["edge"].cpu(), eids)

    def test_empty_isolates_and_oversubscribed_parts(self):
        for n in (0, 1, 9):
            g = dgl.graph(([], []), num_nodes=n).to("npu")
            perm = rcmk_perm(g)
            torch.testing.assert_close(
                perm.sort().values.cpu(), torch.arange(n)
            )
            for k in (1, 2, n + 2):
                for weights in (False, True):
                    types = (
                        torch.arange(n, device=g.device) % 2
                        if weights
                        else None
                    )
                    got = dgl.metis_partition_assignment(g, k, types, weights)
                    if not n:
                        self.assertIsNone(got)
                    else:
                        self.assertEqual(got.device, g.device)
                        self.assertTrue(((0 <= got) & (got < k)).all().item())
        with self.assertRaises(dgl.DGLError):
            dgl.metis_partition_assignment(
                g, 2, mode="recursive", objtype="vol"
            )
        with self.assertRaises(dgl.DGLError):
            dgl.metis_partition_assignment(g, 0)

    def test_metis_objectives_and_constraints(self):
        g = grid(64)
        types = torch.arange(g.num_nodes()) % 3 * 7
        npu = g.to("npu")
        for mode, objective, labels, balance_edges in [
            ("k-way", "cut", None, False),
            ("recursive", "cut", None, False),
            ("k-way", "vol", None, False),
            ("k-way", "cut", None, True),
            ("k-way", "cut", types, False),
            ("k-way", "cut", types, True),
            ("recursive", "cut", types, True),
        ]:
            with self.subTest(
                mode=mode,
                objective=objective,
                types=labels is not None,
                balance_edges=balance_edges,
            ):
                ref = dgl.metis_partition_assignment(
                    g, 4, labels, balance_edges, mode, objective
                )
                got = dgl.metis_partition_assignment(
                    npu, 4, labels, balance_edges, mode, objective
                )
                self.assertEqual(got.device, npu.device)
                got = got.cpu()
                self.assertEqual(got.unique().tolist(), [0, 1, 2, 3])
                # METIS is a heuristic. Compare the objective and every requested
                # constraint, independently of the arbitrary partition numbering.
                self.assertLessEqual(
                    quality(g, got, 4, objective),
                    1.20 * quality(g, ref, 4, objective),
                )
                node_types = (
                    types if labels is not None else torch.zeros_like(types)
                )
                for t in node_types.unique():
                    mask = node_types == t
                    weights = []
                    if labels is not None or not balance_edges:
                        weights.append(mask.long())
                    if balance_edges:
                        weights.append(mask * g.in_degrees())
                    for weight in weights:
                        loads = torch.bincount(
                            got, weights=weight.double(), minlength=4
                        )
                        self.assertLessEqual(
                            loads.max().item(), 1.08 * weight.sum().item() / 4
                        )

    def test_halo_and_reshuffle(self):
        src = torch.tensor([5, 1, 2, 3, 5, 1, 4, 7, 7, 6, 5, 5, 2, 2])
        dst = torch.tensor([1, 2, 1, 4, 1, 7, 6, 4, 7, 6, 1, 5, 3, 3])
        g = dgl.graph((src, dst), num_nodes=9)
        labels = torch.tensor([0, 1, 1, 0, 2, 2, 1, 0, 2])
        g.ndata[dgl.NTYPE] = torch.arange(9) % 2
        g.edata[dgl.ETYPE] = torch.arange(len(src)) % 2
        for hops in (0, 1, 2):
            ref, _, _ = dgl.partition_graph_with_halo(g, labels, hops)
            for shuffle in (True, False):
                npu = g.to("npu").formats(("csr", "coo", "csc")[hops])
                subgs, orig_nodes, orig_edges = dgl.partition_graph_with_halo(
                    npu, labels.to(npu.device), hops, shuffle
                )
                self.assertEqual(set(subgs), set(ref))
                if shuffle:
                    for order, group in [
                        (orig_nodes.cpu(), labels * 2 + g.ndata[dgl.NTYPE]),
                        (
                            orig_edges.cpu(),
                            labels[dst] * 2 + g.edata[dgl.ETYPE],
                        ),
                    ]:
                        sorted_groups = group[order]
                        self.assertTrue(
                            (sorted_groups[1:] >= sorted_groups[:-1]).all()
                        )
                for pid, sg in subgs.items():
                    self.assertEqual(sg.device, npu.device)
                    nid = sg.ndata["orig_id" if shuffle else dgl.NID].cpu()
                    eid = sg.edata["orig_id" if shuffle else dgl.EID].cpu()
                    self.assertEqual(
                        sorted(nid.tolist()),
                        sorted(ref[pid].ndata[dgl.NID].tolist()),
                    )
                    self.assertEqual(
                        sorted(eid.tolist()),
                        sorted(ref[pid].edata[dgl.EID].tolist()),
                    )
                    rs, rd = [x.cpu() for x in sg.edges(order="eid")]
                    torch.testing.assert_close(nid[rs], src[eid])
                    torch.testing.assert_close(nid[rd], dst[eid])
                    torch.testing.assert_close(
                        sg.ndata["part_id"].cpu(), labels[nid]
                    )
                    torch.testing.assert_close(
                        sg.ndata["inner_node"].cpu(), (labels[nid] == pid).int()
                    )
                    inner = sg.edata["inner_edge"].cpu()
                    torch.testing.assert_close(
                        inner, (labels[dst[eid]] == pid).to(torch.int8)
                    )
                    if shuffle:
                        self.assertTrue((inner[1:] <= inner[:-1]).all())
                        torch.testing.assert_close(
                            orig_nodes[sg.ndata[dgl.NID]].cpu(), nid
                        )
                        torch.testing.assert_close(
                            orig_edges[sg.edata[dgl.EID]].cpu(), eid
                        )
        full = dgl.metis_partition(
            g.int().to("npu"), 2, extra_cached_hops=2, reshuffle=True
        )
        self.assertEqual(
            sum(int(part.ndata["inner_node"].sum()) for part in full.values()),
            9,
        )

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.device_count() >= 2,
        "requires two Ascend devices",
    )
    def test_concurrent_devices(self):
        g = grid(68)

        def run(device):
            with torch.npu.device(device):
                npu = g.to(device)
                out = dgl.metis_partition_assignment(npu, 4)
                self.assertEqual(out.device, npu.device)
                return out.cpu()

        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(run, ["npu:0", "npu:1"])
        torch.testing.assert_close(first, second)
