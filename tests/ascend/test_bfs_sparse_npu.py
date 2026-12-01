"""BFS on large CSR ID spaces with a small reachable component."""
import os
import unittest

import torch
import torch_npu

import dgl
from dgl import heterograph_index


@unittest.skipUnless(torch.npu.is_available(), "Ascend NPU required")
class TestSparseBFS(unittest.TestCase):
    device = "npu:0"

    def graph(self, n, ptr, col, eids):
        index = heterograph_index.create_unitgraph_from_csr(
            1, n, n, ptr, col, eids, ["csr"])
        return dgl.DGLGraph(index)

    def frontiers(self, fn, graph, seeds):
        return [part.cpu().tolist() for part in fn(graph, seeds)]

    def test_expansion_duplicate_seeds_and_edge_order(self):
        nodes = 65536
        for dtype in (torch.int32, torch.int64):
            cols = torch.tensor(list(range(302, 1, -1)) + [2, 303, 303], dtype=dtype)
            ids = 7 + torch.arange(cols.numel(), dtype=dtype) * 13
            ptr = torch.full((nodes + 1,), cols.numel(), dtype=dtype)
            ptr[0] = 0
            ptr[1:3] = 302
            ptr[3:303] = 303
            g = self.graph(nodes, ptr, cols, ids)
            npu = g.to(self.device)
            for fn in (dgl.bfs_nodes_generator, dgl.bfs_edges_generator):
                expected = self.frontiers(fn, g, [0, 0, nodes - 1])
                self.assertEqual(self.frontiers(fn, npu, [0, 0, nodes - 1]), expected)
            with self.assertRaisesRegex(dgl.DGLError, "class=3"):
                self.frontiers(dgl.bfs_nodes_generator, npu, [nodes])

    def large_zeros(self, n):
        data = torch.empty(n, dtype=torch.int64, device=self.device)
        # Keep individual fills within the 32-bit range of backend kernels.
        for begin in range(0, n, 1 << 26):
            data[begin:begin + (1 << 26)].zero_()
        return data

    @unittest.skipUnless(os.environ.get("DGL_ASCEND_TEST_LARGE_MEMORY") == "1",
                         "requires 17.2 GB of available NPU memory")
    def test_64bit_node_ids(self):
        high = 1 << 31
        n = high + 4
        ptr = self.large_zeros(n + 1)
        def tensor(x):
            return torch.tensor(x, dtype=torch.int64, device=self.device)
        ptr[high:] = tensor([0, 2, 3, 5, 5])
        g = self.graph(n, ptr, tensor([high + 2, high + 1, high + 1, 0, high + 3]),
                       tensor([2**33 + 6, 3, 17, 4, 9]))
        self.assertEqual(self.frontiers(dgl.bfs_nodes_generator, g, [high, high]),
                         [[high, high], [high + 2, high + 1], [0, high + 3]])
        self.assertEqual(self.frontiers(dgl.bfs_edges_generator, g, [high, high]),
                         [[2**33 + 6, 3], [4, 9]])

    @unittest.skipUnless(os.environ.get("DGL_ASCEND_TEST_LARGE_MEMORY") == "1",
                         "requires 17.2 GB of available NPU memory")
    def test_64bit_csr_edge_positions(self):
        high = 1 << 31
        col = self.large_zeros(high + 2)
        col[high:] = torch.tensor([3, 2], dtype=torch.int64, device=self.device)
        ptr = torch.tensor([0, high, high + 2, high + 2, high + 2],
                           dtype=torch.int64, device=self.device)
        g = self.graph(4, ptr, col, col[:0])
        self.assertEqual(self.frontiers(dgl.bfs_nodes_generator, g, [1]), [[1], [3, 2]])
        self.assertEqual(self.frontiers(dgl.bfs_edges_generator, g, [1]), [[high, high + 1]])


if __name__ == "__main__":
    unittest.main()
