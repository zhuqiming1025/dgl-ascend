"""Output sharing and autograd through the public dgl.sparse extension."""
import pytest
import torch

from bench_sddmm_csr_npu import npu_available


@pytest.mark.skipif(not npu_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("ids", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sparse_matmul_and_sampled_matmul(fmt, ids, dtype):
    import dgl.sparse as sp

    device = torch.device("npu", torch.npu.current_device())
    values = torch.tensor([2, 1, 3], dtype=dtype, device=device, requires_grad=True)
    x = torch.tensor([[1, 2], [3, 4]], dtype=dtype, device=device, requires_grad=True)
    y = torch.tensor([[2, 3], [0, 1]], dtype=dtype, device=device, requires_grad=True)
    col = torch.tensor([1, 0, 1], dtype=ids, device=device)
    if fmt == "csr":
        ptr = torch.tensor([0, 2, 3], dtype=ids, device=device)
        graph = sp.from_csr(ptr, col, values, shape=(2, 2))
    else:
        row = torch.tensor([0, 0, 1], dtype=ids, device=device)
        graph = sp.spmatrix(torch.stack([row, col]), values, shape=(2, 2))

    out = sp.spmm(graph, x)
    sampled = sp.sddmm(graph, x, y).val
    (out.sum() + sampled.sum()).backward()

    v, a, b = [t.detach().cpu().float().requires_grad_() for t in (values, x, y)]
    dense = torch.stack([v[1], v[0], v[0]*0, v[2]]).view(2, 2)
    expected = dense @ a
    product = a @ b
    expected_samples = torch.stack([product[0, 1], product[0, 0], product[1, 1]]) * v
    (expected.sum() + expected_samples.sum()).backward()
    for got, want in [(out, expected), (sampled, expected_samples),
                      (values.grad, v.grad), (x.grad, a.grad), (y.grad, b.grad)]:
        torch.testing.assert_close(got.detach().cpu().float(), want.detach())


@pytest.mark.skipif(not npu_available(), reason="requires an Ascend NPU")
def test_sparse_matmul_reads_current_stream():
    import dgl.sparse as sp

    device = torch.device("npu", torch.npu.current_device())
    ptr = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    values = torch.tensor([1.0, 3.0], device=device)
    graph = sp.from_csr(ptr, ptr[:2], values, shape=(2, 2))
    width = 1536
    x = torch.ones((width, width), dtype=torch.float16, device=device)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        for _ in range(8):
            features = (x @ x)[-2:, :1].float()
            assert sp.spmm(graph, features).cpu().flatten().tolist() == [width, 3*width]
