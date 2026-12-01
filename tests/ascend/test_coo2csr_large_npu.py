"""Exercise DGL's native COO -> CSR conversion on both sides of the row threshold."""
import unittest

import torch
import torch_npu

import dgl


@unittest.skipUnless(torch.npu.is_available(), "Ascend NPU required")
class TestLargeCooToCsr(unittest.TestCase):
    def check_csr(self, rows, cols, node_count, sorted_rows=False):
        graph = dgl.graph((rows, cols), num_nodes=node_count, row_sorted=sorted_rows)
        device_graph = graph.to("npu:0")
        actual = device_graph.adj_tensors("csr")
        expected = graph.adj_tensors("csr")
        for output, reference in zip(actual, expected):
            self.assertEqual(output.device.type, "npu")
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)

    def test_threshold_and_empty_rows(self):
        for nodes in (4096, 4097, 1_000_000, 1_000_001):
            for dtype in (torch.int32, torch.int64):
                for sorted_rows in (False, True):
                    rows = torch.tensor([nodes - 1, 12, 0, 12, nodes - 1], dtype=dtype)
                    if sorted_rows:
                        rows = rows.sort().values
                    cols = torch.tensor([2, 4, 1, 0, 3], dtype=dtype)
                    with self.subTest(nodes=nodes, dtype=dtype, sorted=sorted_rows):
                        self.check_csr(rows, cols, nodes, sorted_rows)
                empty = torch.empty(0, dtype=dtype)
                self.check_csr(empty, empty, nodes)

    def test_radix_stability(self):
        # The hub spans core boundaries and repeatedly fills one radix buffer.
        nodes = 1_234_569
        count = 32_769
        generator = torch.Generator().manual_seed(42)
        rows = torch.randint(nodes, (count,), generator=generator)
        rows[::2] = nodes - 2
        cols = torch.arange(count) % 313
        for dtype in (torch.int32, torch.int64):
            self.check_csr(rows.to(dtype), cols.to(dtype), nodes)


if __name__ == "__main__":
    unittest.main()
