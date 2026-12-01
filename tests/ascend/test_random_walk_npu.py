"""Public random_walk coverage for Ascend, including mapped CSR edge IDs."""
import unittest

import torch
import torch_npu

import dgl


@unittest.skipUnless(torch.npu.is_available(), "Ascend NPU required")
class TestRandomWalk(unittest.TestCase):
    device = "npu:0"

    def graph(self, dtype, weights):
        def tensor(values):
            return torch.tensor(values, dtype=dtype)
        forward = ("a", "ab", "b")
        reverse = ("b", "ba", "a")
        g = dgl.heterograph({
            forward: ("csr", (tensor([0, 2, 2, 3]), tensor([1, 0, 1]), tensor([2, 0, 1]))),
            reverse: ("csr", (tensor([0, 1, 2]), tensor([2, 0]), tensor([1, 0]))),
        }, num_nodes_dict={"a": 3, "b": 2}, idtype=dtype).formats("csr").to(self.device)
        g.edges[forward].data["p"] = weights.to(self.device)
        return g

    def test_metapath_weights_eids_and_restart(self):
        path = ["ab", "ba", "ab"]
        for dtype in (torch.int32, torch.int64):
            for wd in (torch.float32, torch.float64):
                g = self.graph(dtype, torch.tensor([1., 0., 0.], dtype=wd))
                for restart in (None, 0., torch.tensor([0., 1., 0.], dtype=wd, device=self.device)):
                    trace, eids, types = dgl.sampling.random_walk(
                        g, [0, 1, 2], metapath=path, prob="p", return_eids=True,
                        restart_prob=restart)
                    keep_second = not isinstance(restart, torch.Tensor)
                    self.assertEqual(trace.cpu().tolist(),
                                     [[0, 0, 2 if keep_second else -1, -1],
                                      [1, -1, -1, -1], [2, -1, -1, -1]])
                    self.assertEqual(eids.cpu().tolist(),
                                     [[0, 1 if keep_second else -1, -1],
                                      [-1, -1, -1], [-1, -1, -1]])
                    self.assertEqual(types.cpu().tolist(), [0, 1, 0, 1])
                    self.assertEqual(trace.dtype, dtype)
                    self.assertEqual(types.device, trace.device)

    def test_rng_and_distribution(self):
        g = dgl.graph(([0, 0], [1, 2]), num_nodes=3).to(self.device)
        seeds = torch.zeros(4096, dtype=g.idtype, device=self.device)
        dgl.seed(2026)
        a = dgl.sampling.random_walk(g, seeds, length=1)[0].cpu()
        b = dgl.sampling.random_walk(g, seeds, length=1)[0].cpu()
        dgl.seed(2026)
        c = dgl.sampling.random_walk(g, seeds, length=1)[0].cpu()
        self.assertTrue(torch.equal(a, c))
        self.assertFalse(torch.equal(a, b))
        self.assertLess(abs((a[:, 1] == 1).float().mean().item() - 0.5), 0.04)
        for weights in ([5e-324, 1e-323], [8e307, 1.6e308]):
            g.edata["p"] = torch.tensor(weights, dtype=torch.float64, device=self.device)
            result = dgl.sampling.random_walk(g, seeds, prob="p", length=1)[0].cpu()
            self.assertLess(abs((result[:, 1] == 2).float().mean().item() - 2/3), 0.04)
        stopped = dgl.sampling.random_walk(g, seeds, length=1, restart_prob=0.25)[0].cpu()
        self.assertLess(abs((stopped[:, 1] == -1).float().mean().item() - 0.25), 0.04)

    def test_node2vec_weighted_directed_choices(self):
        for dtype in (torch.int32, torch.int64):
            def tensor(x):
                return torch.tensor(x, dtype=dtype)
            # The three choices after 0 -> 1 return to 0, reach 2 with 2 -> 0,
            # or reach 3 without 3 -> 0. Their CSR order and EIDs differ.
            g = dgl.graph(("csr", (tensor([0, 1, 4, 5, 5]), tensor([1, 3, 0, 2, 0]),
                                   tensor([4, 1, 0, 3, 2]))), num_nodes=4,
                          idtype=dtype).formats("csr").to(self.device)
            seeds = torch.zeros(4096, dtype=dtype, device=self.device)
            g.edata["p"] = torch.tensor([2., 4., 1., 3., 1.], device=self.device)
            for weight, ratios in ((None, [8/13, 0, 4/13, 1/13]),
                                   ("p", [0.5, 0, 0.375, 0.125])):
                dgl.seed(37)
                trace, eids = dgl.sampling.node2vec_random_walk(
                    g, seeds, 0.5, 4., 2, prob=weight, return_eids=True)
                trace, eids = trace.cpu(), eids.cpu()
                self.assertTrue((trace[:, 1] == 1).all() and (eids[:, 0] == 4).all())
                for dest in (0, 2, 3):
                    mask = trace[:, 2] == dest
                    self.assertLess(abs(mask.float().mean().item() - ratios[dest]), 0.04)
                    self.assertTrue((eids[mask, 1] == {0: 0, 2: 3, 3: 1}[dest]).all())
            for p, q, expected in ((5e-324, 1e308, 0), (1e308, 5e-324, 3)):
                trace, eids = dgl.sampling.node2vec_random_walk(
                    g, seeds[:128], p, q, 2, prob="p", return_eids=True)
                self.assertTrue((trace.cpu()[:, 2] == expected).all())
                self.assertTrue((eids.cpu()[:, 1] == {0: 0, 3: 1}[expected]).all())
            trace, eids = dgl.sampling.node2vec_random_walk(
                g, [3], 1., 1., 3, return_eids=True)
            self.assertEqual(trace.cpu().tolist(), [[3, -1, -1, -1]])
            self.assertEqual(eids.cpu().tolist(), [[-1, -1, -1]])
            trace, eids = dgl.sampling.node2vec_random_walk(
                g, [3], 1., 1., 0, return_eids=True)
            self.assertEqual(trace.cpu().tolist(), [[3]])
            self.assertEqual(eids.shape, (1, 0))

    def test_empty_invalid_and_formats(self):
        for fmt in ("coo", "csr", "csc"):
            g = dgl.graph(([0], [1]), num_nodes=2).formats(fmt).to(self.device)
            trace, eids, types = dgl.sampling.random_walk(g, [0], length=0, return_eids=True)
            self.assertEqual(trace.cpu().tolist(), [[0]])
            self.assertEqual(eids.shape, (1, 0))
            self.assertEqual(types.cpu().tolist(), [0])
            trace, eids, types = dgl.sampling.random_walk(
                g, torch.empty(0, dtype=g.idtype, device=self.device),
                length=2, return_eids=True)
            self.assertEqual(trace.shape, (0, 3))
            self.assertEqual(eids.shape, (0, 2))
            self.assertEqual(types.cpu().tolist(), [0, 0, 0])
            trace, eids, _ = dgl.sampling.random_walk(g, [0], length=2, return_eids=True)
            self.assertEqual(trace.cpu().tolist(), [[0, 1, -1]])
            self.assertEqual(eids.cpu().tolist(), [[0, -1]])
            with self.assertRaises(dgl.DGLError):
                dgl.sampling.random_walk(g, [2], length=1)
        with self.assertRaises(dgl.DGLError):
            dgl.sampling.random_walk(g, [0], length=2, restart_prob=torch.ones(1))


if __name__ == "__main__":
    unittest.main()
