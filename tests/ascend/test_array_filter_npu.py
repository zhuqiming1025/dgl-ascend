"""Test dgl.utils.Filter against CPU set membership and query positions."""

import pytest
import torch

from dgl import DGLError
from dgl.utils import Filter


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("empty_set", [False, True])
def test_filter_query_positions(dtype, empty_set):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend device")
    low, high = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    keys = [] if empty_set else [high, -2, 3, 3, low, high]
    ids = torch.tensor(keys, dtype=dtype, device="npu")
    filt = Filter(ids)
    ids.fill_(8)
    membership = set(keys)
    queries = [
        [],
        [high, 3, 1, -2, 3, low, high - 1, high, 8],
        ([3, 3, low + 1, high, -2, -1, 0] * 1025)[:-3],
    ]
    for values in queries:
        q = torch.tensor(values, dtype=dtype, device="npu")
        for include, select in (
            (True, filt.find_included_indices),
            (False, filt.find_excluded_indices),
        ):
            result = select(q)
            expected = [i for i, v in enumerate(values) if (v in membership) == include]
            assert result.device == q.device
            torch.testing.assert_close(result.cpu(), torch.tensor(expected, dtype=dtype))


def test_filter_rejects_invalid_queries():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend device")
    ids = torch.tensor([1, 2], dtype=torch.int64, device="npu")
    filt = Filter(ids)
    with pytest.raises(DGLError):
        filt.find_included_indices(ids.int())
    with pytest.raises(DGLError):
        filt.find_excluded_indices(ids.reshape(1, 2))
    with pytest.raises(DGLError):
        Filter(ids.float())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sampling_exclude_edges_public(dtype):
    import dgl

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend device")
    graph = dgl.graph(([1, 2, 3, 4, 0, 3], [0, 0, 0, 0, 1, 1]), idtype=dtype)
    seeds = torch.tensor([0, 1], dtype=dtype)
    exclude = torch.tensor([1, 3, 4], dtype=dtype)
    expected = dgl.sampling.sample_neighbors(graph, seeds, -1, exclude_edges=exclude)
    got = dgl.sampling.sample_neighbors(
        graph.to("npu"), seeds.npu(), -1, exclude_edges=exclude.npu()
    )
    assert got.device.type == "npu"
    assert sorted(got.edata[dgl.EID].cpu().tolist()) == sorted(
        expected.edata[dgl.EID].tolist()
    )
