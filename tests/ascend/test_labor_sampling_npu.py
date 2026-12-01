"""LABOR shared random draws, edge weights and importance normalization on Ascend."""
import dgl
import pytest
import torch
from dgl import backend as F


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend device required",
)


@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("iterations", [0, 1, -1])
def test_labor_shared_seed(fmt, iterations):
    # Both seed vertices have the same neighbors and therefore the same draws.
    g = dgl.graph(([0] * 8 + [1] * 8, list(range(8)) * 2)).formats(fmt)
    args = dict(
        edge_dir="out",
        importance_sampling=iterations,
        random_seed=F.to_dgl_nd(torch.tensor([787, 311], dtype=torch.int64)),
        seed2_contribution=0.4,
    )
    ids = torch.tensor([0, 1, 4])
    ref, ref_imp = dgl.sampling.sample_labors(g, ids, 3, **args)
    picked, imp = dgl.sampling.sample_labors(g.to("npu"), ids.to("npu"), 3, **args)
    edges = picked.edata[dgl.EID].cpu()
    assert picked.device.type == "npu"
    torch.testing.assert_close(edges, ref.edata[dgl.EID])
    torch.testing.assert_close(edges[edges < 8], edges[edges >= 8] - 8)
    if iterations:
        torch.testing.assert_close(imp[0].cpu(), ref_imp[0])


@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_labor_weight_by_original_eid(fmt, dtype):
    # CSR storage groups rows; its edge ID order becomes [1, 3, 0, 2].
    g = dgl.graph(([1, 0, 1, 0], [2, 3, 3, 2]), idtype=torch.int32)
    g.edata["p"] = torch.tensor([3, 0, 0, 5], dtype=dtype)
    g = g.formats(fmt).to("npu")
    picked, imp = dgl.sampling.sample_labors(
        g, torch.tensor([1, 0], device="npu", dtype=torch.int32), -1,
        edge_dir="out", prob="p",
    )
    assert picked.edata[dgl.EID].cpu().tolist() == [0, 3]
    torch.testing.assert_close(imp[0].cpu(), torch.ones(2, dtype=dtype))


@pytest.mark.parametrize("dtype,scale", [
    (torch.float32, 1e-30), (torch.float32, 1e30),
    (torch.float64, 1e-250), (torch.float64, 1e250),
])
def test_labor_weight_scale(dtype, scale):
    g = dgl.graph(([0, 0, 0, 0], [1, 2, 3, 4])).formats("csr").to("npu")
    args = dict(
        edge_dir="out", prob="p", importance_sampling=1,
        random_seed=F.to_dgl_nd(torch.tensor([333], dtype=torch.int64)),
    )
    seeds = torch.tensor([0], device="npu")
    weights = torch.tensor([1, 2, 4, 8], dtype=dtype)
    g.edata["p"] = weights.to("npu")
    ref, ref_imp = dgl.sampling.sample_labors(g, seeds, 2, **args)
    g.edata["p"] = (weights * scale).to("npu")
    got, imp = dgl.sampling.sample_labors(g, seeds, 2, **args)
    torch.testing.assert_close(got.edata[dgl.EID].cpu(), ref.edata[dgl.EID].cpu())
    torch.testing.assert_close(imp[0].cpu(), ref_imp[0].cpu())
