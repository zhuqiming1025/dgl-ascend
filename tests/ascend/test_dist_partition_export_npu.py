"""Reopen on-disk partitions of Ascend graphs and recover the source topology."""

import os
import tempfile
import unittest

import dgl
import dgl.distributed
import torch


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend"
)
class TestPartitionExport(unittest.TestCase):
    def check_export(self, hetero, parts, graphbolt):
        v = torch.arange(60)
        if hetero:
            g = dgl.heterograph(
                {
                    ("a", "z", "a"): (v, (v + 1) % 60),
                    ("a", "x", "b"): (v, v % 30),
                    ("b", "y", "a"): (v % 30, (v + 4) % 60),
                    ("b", "empty", "b"): ([], []),
                }
            )
        else:
            g = dgl.graph(
                (torch.cat([v, v]), torch.cat([(v + 1) % 60, (v + 3) % 60]))
            )
        for t, ntype in enumerate(g.ntypes):
            g.nodes[ntype].data["feat"] = (
                torch.arange(2 * g.num_nodes(ntype)).reshape(-1, 2) + 10_000 * t
            )
        for t, etype in enumerate(g.canonical_etypes):
            g.edges[etype].data["feat"] = (
                torch.arange(g.num_edges(etype)) + 10_000 * t
            )
        npu = g.int().formats("csr").to("npu")
        with tempfile.TemporaryDirectory() as tmp:
            nmap, emap = dgl.distributed.partition_graph(
                npu,
                "shard",
                parts,
                tmp,
                num_hops=2,
                return_mapping=True,
                balance_ntypes={"a": v % 2} if hetero else None,
                balance_edges=True,
                num_trainers_per_machine=2,
                graph_formats=["coo", "csc", "csr"],
                use_graphbolt=graphbolt,
                **(
                    {"store_inner_edge": True, "store_inner_node": True}
                    if graphbolt
                    else {}
                ),
            )
            self.assertEqual(npu.formats()["created"], ["csr"])
            if not hetero:
                nmap = {g.ntypes[0]: nmap}
                emap = {g.canonical_etypes[0]: emap}
            self.assertTrue(
                all(
                    t.device == npu.device
                    for t in (*nmap.values(), *emap.values())
                )
            )
            nmap = {t: ids.cpu().long() for t, ids in nmap.items()}
            emap = {t: ids.cpu().long() for t, ids in emap.items()}
            for t, ids in nmap.items():
                torch.testing.assert_close(
                    ids.sort().values, torch.arange(g.num_nodes(t))
                )
            for t, ids in emap.items():
                torch.testing.assert_close(
                    ids.sort().values, torch.arange(g.num_edges(t))
                )
            seen_nodes, seen_edges = [], []
            for pid in range(parts):
                h, nf, ef, book, _, _, _ = dgl.distributed.load_partition(
                    os.path.join(tmp, "shard.json"),
                    pid,
                    use_graphbolt=graphbolt,
                )
                if graphbolt:
                    nd, ed = h.node_attributes, h.edge_attributes
                    src = h.indices.long()
                    dst = torch.arange(len(h.csc_indptr) - 1).repeat_interleave(
                        h.csc_indptr.diff().long()
                    )
                else:
                    self.assertEqual(
                        set(h.formats()["created"]), {"coo", "csr", "csc"}
                    )
                    nd, ed = h.ndata, h.edata
                    src, dst = h.edges(order="eid")
                global_nids, global_eids = (
                    nd[dgl.NID].long(),
                    ed[dgl.EID].long(),
                )
                inner_n = nd["inner_node"].bool()
                inner_e = ed["inner_edge"].bool()
                seen_nodes.append(global_nids[inner_n])
                seen_edges.append(global_eids[inner_e])
                nt, typed_nid = book.map_to_per_ntype(global_nids)
                et, typed_eid = book.map_to_per_etype(global_eids)
                old_nid = torch.empty_like(typed_nid)
                for t in g.ntypes:
                    mask = nt == g.get_ntype_id(t)
                    old_nid[mask] = nmap[t][typed_nid[mask]]
                    owned = mask & inner_n
                    local = book.nid2localnid(typed_nid[owned], pid, t)
                    torch.testing.assert_close(
                        nf[t + "/feat"][local],
                        g.nodes[t].data["feat"][old_nid[owned]],
                    )
                    torch.testing.assert_close(
                        nf[t + "/trainer_id"][local],
                        npu.nodes[t].data["trainer_id"].cpu()[old_nid[owned]],
                    )
                for t in g.canonical_etypes:
                    mask = et == g.get_etype_id(t)
                    eids = emap[t][typed_eid[mask]]
                    original_src, original_dst = g.find_edges(eids, etype=t)
                    torch.testing.assert_close(old_nid[src[mask]], original_src)
                    torch.testing.assert_close(old_nid[dst[mask]], original_dst)
                    owned = mask & inner_e
                    original = emap[t][typed_eid[owned]]
                    local = book.eid2localeid(typed_eid[owned], pid, t)
                    key = ":".join(t)
                    torch.testing.assert_close(
                        ef[key + "/feat"][local],
                        g.edges[t].data["feat"][original],
                    )
                    torch.testing.assert_close(
                        ef[key + "/trainer_id"][local],
                        npu.edges[t].data["trainer_id"].cpu()[original],
                    )
            torch.testing.assert_close(
                torch.cat(seen_nodes).sort().values, torch.arange(g.num_nodes())
            )
            torch.testing.assert_close(
                torch.cat(seen_edges).sort().values, torch.arange(g.num_edges())
            )

    def test_homogeneous(self):
        self.check_export(False, 2, False)

    def test_heterogeneous(self):
        self.check_export(True, 2, False)

    def test_graphbolt(self):
        self.check_export(True, 2, True)

    def test_single_shard(self):
        self.check_export(True, 1, False)

    def test_empty_shards(self):
        for n in (0, 2):
            g = dgl.graph(([], []), num_nodes=n).to("npu")
            with tempfile.TemporaryDirectory() as tmp:
                dgl.distributed.partition_graph(g, "empty", 4, tmp)
                shards = [
                    dgl.distributed.load_partition(
                        os.path.join(tmp, "empty.json"), pid
                    )[0]
                    for pid in range(4)
                ]
                self.assertEqual(sum(h.num_nodes() for h in shards), n)
                self.assertTrue(all(h.num_edges() == 0 for h in shards))
