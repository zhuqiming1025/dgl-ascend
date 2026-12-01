"""Segmented nearest-neighbor search and farthest-point sampling on Ascend."""

import itertools
import unittest

import torch

from bench_sddmm_csr_npu import dgl, npu_available
from dgl.geometry import farthest_point_sampler, neighbor_matching
from dgl.geometry.capi import _farthest_point_sampler
from dgl.transforms.functional import _nndescent_knn_graph, knn


@unittest.skipUnless(npu_available(), "Ascend NPU is required")
class TestPointSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("npu", torch.npu.current_device())

    def test_batched_knn(self):
        generator = torch.Generator().manual_seed(581)
        x = torch.randn(36, 5, generator=generator)
        y = torch.randn(22, 5, generator=generator)
        for dtype, ids, method, metric in itertools.product(
                (torch.float32, torch.float64), (torch.int32, torch.int64),
                ("bruteforce", "bruteforce-sharemem"), ("euclidean", "cosine")):
            with self.subTest(dtype=dtype, ids=ids, method=method, metric=metric):
                data, queries = x.to(dtype), y.to(dtype)
                sx = torch.tensor([13, 10, 13], dtype=ids)
                sy = torch.tensor([4, 0, 18], dtype=ids)
                out = knn(6, data.to(self.device), sx, queries.to(self.device), sy, method, metric)
                torch.testing.assert_close(out[0].cpu(), torch.arange(22, dtype=ids).repeat_interleave(6))
                if metric == "cosine":
                    data = data / (data.norm(dim=1, keepdim=True) + 1e-5)
                    queries = queries / (queries.norm(dim=1, keepdim=True) + 1e-5)
                for q, row in enumerate(out[1].cpu().reshape(22, 6)):
                    start, size = (0, 13) if q < 4 else (23, 13)
                    dist = ((data[start:start+size] - queries[q]) ** 2).sum(1)
                    expected = dist.topk(6, largest=False).indices + start
                    self.assertEqual(set(row.tolist()), set(expected.tolist()))

    def test_knn_boundaries_and_graph(self):
        x = torch.tensor([[[0.], [1.], [4.]], [[3.], [6.], [8.]]], device=self.device)
        for method in ("bruteforce", "bruteforce-sharemem"):
            graph = dgl.knn_graph(x, 1, algorithm=method, exclude_self=True)
            self.assertEqual(graph.device, self.device)
            self.assertEqual(graph.batch_num_nodes().cpu().tolist(), [3, 3])
            edge = graph.edges()
            self.assertEqual(set(zip(edge[0].cpu().tolist(), edge[1].cpu().tolist())),
                             {(1,0), (0,1), (1,2), (4,3), (5,4), (4,5)})
        flat = x.reshape(6, 1)
        with self.assertWarns(Warning):
            all_ids = knn(7, flat, [3, 3])
        self.assertEqual(all_ids.shape, (2, 18))
        for k, segments in ((0, [6]), (1, [4, 3]), (1, [4, 1])):
            with self.assertRaises(dgl.DGLError):
                knn(k, flat, segments)
        # k=1 with a zero candidate budget can only return the seeded
        # initialization, regardless of the iteration limit.
        def run(steps):
            dgl.seed(928)
            return _nndescent_knn_graph(flat, 1, [3, 3], num_iters=steps, max_candidates=0)
        self.assertTrue(torch.equal(run(0).cpu(), run(5).cpu()))

    def test_query_cache_tail(self):
        data = torch.randn((19, 1031), generator=torch.Generator().manual_seed(350))
        queries = data[[14, 0, 8]].clone()
        for dtype in (torch.float32, torch.float64):
            x, y = data.to(self.device, dtype), queries.to(self.device, dtype)
            out = knn(2, x, [19], y, [3], "bruteforce-sharemem").cpu()[1].reshape(3, 2)
            expected = (data[None] - queries[:, None]).square().sum(-1).topk(2, largest=False).indices
            torch.testing.assert_close(out.sort(1).values, expected.sort(1).values)

    def test_descent(self):
        g = torch.Generator().manual_seed(227)
        data = torch.randn(64, 4, generator=g)
        sizes = [24, 40]
        for dtype, ids in itertools.product((torch.float32, torch.float64), (torch.int32, torch.int64)):
            with self.subTest(dtype=dtype, ids=ids):
                x = data.to(self.device, dtype)
                segs = torch.tensor(sizes, dtype=ids)
                def run(steps):
                    dgl.seed(179)
                    return _nndescent_knn_graph(x, 8, segs, num_iters=steps,
                                               max_candidates=8, sample_rate=1.0)
                initial, final = run(0).cpu(), run(12).cpu()
                self.assertTrue(torch.equal(initial, run(0).cpu()))
                self.assertTrue(torch.equal(final, run(12).cpu()))
                self.assertTrue(torch.equal(final[0], torch.arange(64, dtype=ids).repeat_interleave(8)))
                hits, start = [0, 0], 0
                for size in sizes:
                    exact = torch.cdist(data[start:start+size], data[start:start+size]).topk(
                        8, largest=False).indices + start
                    for j, tensor in enumerate((initial, final)):
                        for i, row in enumerate(tensor[1].view(64, 8)[start:start+size]):
                            self.assertEqual(len(set(row.tolist())), 8)
                            self.assertGreaterEqual(row.min().item(), start)
                            self.assertLess(row.max().item(), start+size)
                            hits[j] += len(set(row.tolist()) & set(exact[i].tolist()))
                    start += size
                self.assertGreater(hits[1], hits[0])
                self.assertGreater(hits[1] / (64 * 8), .85)

    def test_matching(self):
        # The strongest disjoint pairs determine the weighted matching for any
        # visit order. Edge IDs deliberately differ from CSR positions.
        u, v = [2, 0, 3, 1, 0, 2, 3, 1], [3, 1, 2, 0, 3, 1, 0, 2]
        edges = set(zip(u, v))
        for idtype in (torch.int32, torch.int64):
            g = dgl.graph((u, v), num_nodes=5, idtype=idtype).to(self.device)
            for dtype in (torch.float32, torch.float64):
                for relabel in (False, True):
                    with self.subTest(weight=dtype, relabel=relabel, idtype=idtype):
                        w = torch.tensor([1., 1., 1., 1., 2., 2., 2., 2.], dtype=dtype)
                        out = neighbor_matching(g, w.to(self.device), relabel_idx=relabel)
                        expected = [0,1,1,0,2] if relabel else [0,1,1,0,4]
                        self.assertEqual(out.cpu().tolist(), expected)
                        self.assertEqual(out.device, self.device)
            dgl.seed(294)
            labels = neighbor_matching(g, relabel_idx=False).cpu().tolist()
            dgl.seed(294)
            self.assertEqual(labels, neighbor_matching(g, relabel_idx=False).cpu().tolist())
            for i, label in enumerate(labels):
                group = [v for v, l in enumerate(labels) if l == label]
                self.assertLessEqual(len(group), 2)
                if len(group) == 2:
                    self.assertIn(tuple(group), edges)
                self.assertEqual(label, min(group))

    def test_farthest_point_sampler(self):
        data = torch.randn(3, 19, 4, generator=torch.Generator().manual_seed(51))
        for dtype, ids in itertools.product((torch.float32, torch.float64), (torch.int32, torch.int64)):
            with self.subTest(dtype=dtype, ids=ids):
                flat = data.to(dtype).reshape(-1, 4)
                start = torch.tensor([18, 0, 7], dtype=ids)
                ref, expected_dist = torch.empty(3*19, dtype=ids), torch.zeros(57, dtype=dtype)
                _farthest_point_sampler(flat, 3, 19, expected_dist, start, ref)
                result, dist = ref.to(self.device), expected_dist.to(self.device)
                dist.zero_()
                result.zero_()
                _farthest_point_sampler(flat.to(self.device), 3, 19, dist,
                                        start.to(self.device), result)
                torch.testing.assert_close(result.cpu(), ref)
                # CUDA stores each batch at its own offset in the distance
                # workspace. Reconstruct the last nearest distances per batch.
                clouds = flat.view(3, 19, 4)
                sample_ids = ref.reshape(3, 19)[:, :-1].long()
                selected = clouds[torch.arange(3)[:, None], sample_ids]
                closest = (clouds[:, :, None] - selected[:, None]).square().sum(-1).min(-1).values
                torch.testing.assert_close(dist.cpu().reshape(3, 19), closest)
                expected = farthest_point_sampler(data.to(dtype), 6, start_idx=18)
                actual = farthest_point_sampler(data.to(self.device, dtype), 6, start_idx=18)
                torch.testing.assert_close(actual.cpu(), expected)
        one = torch.zeros(2, 1, 3, device=self.device)
        torch.testing.assert_close(farthest_point_sampler(one, 1).cpu(), torch.zeros(2,1,dtype=torch.int64))
        self.assertEqual(farthest_point_sampler(one, 0).shape, (2, 0))
        with self.assertRaises(dgl.DGLError):
            farthest_point_sampler(one, 1, start_idx=1)


if __name__ == "__main__":
    unittest.main()
