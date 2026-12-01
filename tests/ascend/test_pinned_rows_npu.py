"""Feature-row access across PyTorch pinned host memory and Ascend."""
import pytest
import torch

import dgl
from dgl.utils import gather_pinned_tensor_rows, scatter_pinned_tensor_rows


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="requires an Ascend device",
)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.float16, torch.bfloat16, torch.int32, torch.float64])
@pytest.mark.parametrize("width", [3, 2051])
def test_pinned_rows_and_views(index_dtype, dtype, width):
    base = torch.empty(12, width, dtype=dtype, pin_memory=True)
    values = torch.arange(base.numel()).remainder(89).reshape(base.shape)
    base.copy_(values.remainder(2) if dtype == torch.bool else values)
    data = base[1:-1]
    indices = torch.tensor([9, 1, 9, 0], dtype=index_dtype)
    result = gather_pinned_tensor_rows(data, indices.npu())
    assert result.device.type == "npu"
    torch.testing.assert_close(result.cpu(), data[indices.long()])

    dest = torch.tensor([2, 0, 8, 3], dtype=index_dtype)
    expected = base.clone()
    expected[1:-1][dest.long()] = result.cpu()
    scatter_pinned_tensor_rows(data, dest.npu(), result)
    torch.testing.assert_close(base, expected)


def test_pinned_row_validation():
    indices = torch.tensor([1, 0], device="npu")
    with pytest.raises(dgl.DGLError, match="pinned CPU"):
        gather_pinned_tensor_rows(torch.ones(3, 4), indices)
    pinned = torch.ones(3, 4, pin_memory=True)
    with pytest.raises(dgl.DGLError, match="Index out of range"):
        gather_pinned_tensor_rows(pinned, indices + 5)
    # A failed call must release its temporary registration.
    torch.testing.assert_close(gather_pinned_tensor_rows(pinned, indices).cpu(), pinned[:2])
    assert gather_pinned_tensor_rows(pinned, indices[:0]).shape == (0, 4)
    width_zero = torch.empty(3, 0)
    assert gather_pinned_tensor_rows(width_zero, indices).shape == (2, 0)
    with pytest.raises(dgl.DGLError, match="Index out of range"):
        gather_pinned_tensor_rows(width_zero, indices + 5)
    with pytest.raises(dgl.DGLError, match="contiguous"):
        scatter_pinned_tensor_rows(pinned.T, indices, torch.ones(2, 3, device="npu"))
