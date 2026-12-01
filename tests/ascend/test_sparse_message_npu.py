"""Regression cases for COO and heterogeneous Ascend message passing."""

import copy
import unittest

import torch

from bench_sddmm_csr_npu import dgl, npu_available
from dgl._sparse_ops import _gspmm, _gspmm_hetero, _gsddmm
from test_sddmm_csr_hetero_npu import prepare_hetero, reference_outputs, run_hetero


@unittest.skipUnless(npu_available(), "Ascend NPU is required")
class TestSparseMessage(unittest.TestCase):
    def test_gat_training(self):
        from dgl.nn import GATConv

        torch.manual_seed(917)
        src = torch.arange(17)
        graph = dgl.graph((torch.cat([src, src]), torch.cat([src, (src * 3) % 17])))
        device_graph = graph.to("npu:0")
        model = GATConv(8, 5, num_heads=3)
        device_model = copy.deepcopy(model).to("npu:0")
        optimizers = [
            torch.optim.SGD(net.parameters(), lr=0.01) for net in (model, device_model)
        ]
        for _ in range(2):
            x = torch.randn(17, 8, requires_grad=True)
            device_x = x.detach().to("npu:0").requires_grad_()
            ref = model(graph, x)
            got = device_model(device_graph, device_x)
            torch.testing.assert_close(got.cpu(), ref, rtol=5e-4, atol=1e-4)
            grad = torch.randn_like(ref)
            ref.backward(grad)
            got.backward(grad.to(device_x.device))
            for a, b in zip((device_x, *device_model.parameters()), (x, *model.parameters())):
                torch.testing.assert_close(a.grad.cpu(), b.grad, rtol=1e-3, atol=3e-4)
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    def test_coo_spmm_uses_original_eids_and_fp16_ties(self):
        # Converting to CSC moves edge 0 after edges 1 and 2. The two
        # quotients at node 0 round to the same FP16 value.
        graph = dgl.graph(([2, 0, 1], [1, 0, 0]), num_nodes=3).formats("coo")
        lhs = torch.tensor([[1000], [1001], [10]], dtype=torch.float16)
        rhs = torch.tensor([[5], [1025], [1026]], dtype=torch.float16)
        out, (arg_u, arg_e) = _gspmm(
            graph.to("npu:0")._graph, "div", "max", lhs.npu(0), rhs.npu(0)
        )
        expected = torch.tensor([[1000 / 1025], [2], [-float("inf")]], dtype=lhs.dtype)
        torch.testing.assert_close(out.cpu(), expected)
        torch.testing.assert_close(arg_u[:2].cpu(), torch.tensor([[0], [2]]))
        torch.testing.assert_close(arg_e[:2].cpu(), torch.tensor([[1], [0]]))

    def test_hetero_spmm_empty_first_relation_and_winning_types(self):
        graph = dgl.heterograph(
            {
                ("a", "r0", "z"): ([], []),
                ("a", "r1", "z"): ([0, 1], [0, 0]),
                ("b", "r2", "z"): ([0], [0]),
            },
            num_nodes_dict={"a": 2, "b": 1, "z": 1},
            idtype=torch.int32,
        ).formats("csc").to("npu:0")
        u = (torch.tensor([[1., 2.], [6., 1.]]).npu(0),
             torch.tensor([[3., 4.]]).npu(0), None)
        e = tuple(torch.ones((n, 2), device="npu:0") for n in (0, 2, 1))
        out, args = _gspmm_hetero(graph._graph, "mul", "max", len(u), u + e)
        dst = graph.get_ntype_id("z")
        torch.testing.assert_close(out[dst].cpu(), torch.tensor([[6., 4.]]))
        for arg, expected in zip(args, ([1, 0], [1, 0], [0, 1], [1, 2])):
            torch.testing.assert_close(
                arg[dst].cpu(), torch.tensor([expected], dtype=torch.int32)
            )

    def test_bfloat16_message_passing(self):
        src = torch.tensor([2, 0, 1, 1])
        dst = torch.tensor([1, 0, 0, 2])
        node = torch.tensor([[1.5, 20], [-8, 3.5], [5, 0.5]], dtype=torch.bfloat16)
        edge = torch.tensor([[3], [1.5], [4], [-1]], dtype=torch.bfloat16)
        for idtype in (torch.int32, torch.int64):
            graph = dgl.graph((src, dst), num_nodes=3, idtype=idtype)
            for fmt in ("coo", "csc"):
                index = graph.formats(fmt).to("npu:0")._graph
                for msg in ("copy_lhs", "copy_rhs", "mul"):
                    lhs = node.npu() if msg != "copy_rhs" else None
                    rhs = edge.npu() if msg != "copy_lhs" else None
                    values = node[src] if msg == "copy_lhs" else edge
                    if msg == "mul":
                        values = node[src] * edge
                    for reducer in ("sum", "max", "min"):
                        expected = torch.stack([
                            getattr(values[dst == i].float(), reducer)(dim=0)
                            if reducer == "sum" else
                            getattr(values[dst == i].float(), reducer)(dim=0).values
                            for i in range(3)
                        ]).bfloat16()
                        actual = _gspmm(index, msg, reducer, lhs, rhs)[0]
                        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            for fmt in ("coo", "csr"):
                index = graph.formats(fmt).to("npu:0")._graph
                for op in ("add", "sub", "mul", "div", "dot"):
                    a, b = node[src].float(), node[dst].float()
                    expected = (a * b).sum(-1, keepdim=True) if op == "dot" else getattr(torch, op)(a, b)
                    actual = _gsddmm(index, op, node.npu(), node.npu(), "u", "v")
                    torch.testing.assert_close(actual.cpu(), expected.bfloat16(), rtol=0, atol=0)

    def test_hetero_bfloat16_message_passing(self):
        graph = dgl.heterograph(
            {("a", "ab", "b"): ([0, 1], [0, 0]), ("b", "bb", "b"): ([0], [0])},
            num_nodes_dict={"a": 2, "b": 1},
        ).formats("csc").to("npu:0")
        feat = (torch.tensor([[1.5], [2]], dtype=torch.bfloat16, device="npu"),
                torch.tensor([[3]], dtype=torch.bfloat16, device="npu"))
        result, _ = _gspmm_hetero(graph._graph, "copy_lhs", "sum", 2, feat + (None, None))
        self.assertEqual(result[graph.get_ntype_id("b")].cpu().item(), 6.5)
        for fmt in ("coo", "csr"):
            prepared = prepare_hetero("npu:0", dtype=torch.bfloat16, default_format=True)
            prepared.graph = prepared.graph.formats(fmt)
            for actual, expected in zip(run_hetero(prepared, "mul"),
                                        reference_outputs(prepared, "mul")):
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_hetero_coo_dot_with_broadcast(self):
        prepared = prepare_hetero(
            "npu:0", targets=("v", "e"), layouts=[((1, 5, 7), (2, 1, 7))] * 3,
            idtype=torch.int64, dtype=torch.float64, default_format=True,
        )
        prepared.graph = prepared.graph.formats("coo")
        for actual, expected in zip(
            run_hetero(prepared, "dot"), reference_outputs(prepared, "dot")
        ):
            torch.testing.assert_close(actual.cpu(), expected)


if __name__ == "__main__":
    unittest.main()
