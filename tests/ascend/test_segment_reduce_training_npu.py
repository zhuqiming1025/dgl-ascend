"""Native segment reductions, winning indices, and autograd on Ascend."""

import itertools
import unittest

import torch

from bench_sddmm_csr_npu import dgl, npu_available
from dgl._sparse_ops import _segment_reduce


@unittest.skipUnless(npu_available(), "Ascend NPU is required")
class TestSegmentReduceTraining(unittest.TestCase):
    def test_forward_indices_and_gradient(self):
        device = torch.device("npu", torch.npu.current_device())
        lengths = torch.tensor([0, 3, 0, 2, 1, 0])
        # The first segment contains ties, including both signs of zero.
        data = torch.tensor([[1, 4, -0.], [2, 4, 0.], [2, 3, 0.],
                             [3, 8, 2.], [4, 7, 1.], [5, 6, 0.]])
        for dtype, idtype, op, trailing in itertools.product(
            (torch.float16, torch.bfloat16, torch.float32, torch.float64),
            (torch.int32, torch.int64), ("sum", "max", "min"), ((), (1, 3), (257,)),
        ):
            with self.subTest(dtype=dtype, idtype=idtype, op=op, shape=trailing):
                width = 1 if not trailing else trailing[-1]
                x = data.repeat(1, (width + 2) // 3)[:, :width].reshape((6,) + trailing)
                x = x.to(dtype).contiguous()
                offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(idtype)
                ref_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                expected, ids = _segment_reduce(op, x.to(ref_dtype), offsets)
                actual, winners = _segment_reduce(op, x.to(device), offsets.to(device))
                torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
                if op == "sum":
                    self.assertIsNone(winners)
                else:
                    torch.testing.assert_close(winners.cpu(), ids, rtol=0, atol=0)

                src = x.to(device).requires_grad_()
                ref = x.to(ref_dtype).requires_grad_()
                out = dgl.ops.segment_reduce(lengths.to(device, idtype), src, op)
                desired = dgl.ops.segment_reduce(lengths.to(idtype), ref, op)
                torch.testing.assert_close(out.cpu(), desired.to(dtype))
                grad = torch.arange(out.numel(), dtype=torch.float32).reshape(out.shape) % 11
                out.backward(grad.to(device, dtype))
                desired.backward(grad.to(ref_dtype))
                torch.testing.assert_close(src.grad.cpu(), ref.grad.to(dtype), rtol=0, atol=0)

    def test_double_precision_and_infinities(self):
        device = torch.device("npu", torch.npu.current_device())
        # Values differing below FP32 resolution must select different rows.
        delta = 2.0 ** -44
        x = torch.tensor([1., 1. + delta, 1. - delta,
                          1e200, float("nan"), float("inf")], dtype=torch.float64)
        offsets = torch.tensor([0, 3, 5, 6], dtype=torch.int64)
        for op in ("max", "min", "sum"):
            expected, ids = _segment_reduce(op, x, offsets)
            actual, winners = _segment_reduce(op, x.to(device), offsets.to(device))
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)
            if op != "sum":
                torch.testing.assert_close(winners.cpu(), ids)
                result = dgl.ops.segment_reduce(offsets.diff().to(device), x.to(device), op)
                torch.testing.assert_close(result.cpu(), torch.where(torch.isinf(expected), 0., expected),
                                           rtol=0, atol=0, equal_nan=True)

    def test_empty_extents(self):
        device = torch.device("npu", torch.npu.current_device())
        for lengths, width in (([], 5), ([0, 0], 3), ([1, 1], 0)):
            for op in ("sum", "min", "max"):
                with self.subTest(lengths=lengths, width=width, op=op):
                    x = torch.empty((sum(lengths), width), device=device, requires_grad=True)
                    sizes = torch.tensor(lengths, device=device, dtype=torch.int64)
                    y = dgl.ops.segment_reduce(sizes, x, op)
                    torch.testing.assert_close(y.cpu(), torch.zeros(len(lengths), width))
                    y.sum().backward()
                    self.assertEqual(x.grad.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
