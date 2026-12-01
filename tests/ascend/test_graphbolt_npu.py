"""GraphBolt sampling, compaction and cache parity on Ascend."""

import pytest
import torch

pytest.importorskip("torch_npu")
import dgl.graphbolt as gb
from dgl.graphbolt.impl.gpu_graph_cache import GPUGraphCache

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend"
)


def on_npu(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, device="npu")


def equal(actual, expected):
    assert actual.device.type == "npu"
    assert actual.cpu().tolist() == expected


def graph(dtype=torch.int64):
    return gb.fused_csc_sampling_graph(
        torch.tensor([0, 3, 3, 5, 7], dtype=dtype),
        torch.tensor([0, 2, 3, 1, 0, 0, 1], dtype=dtype),
        edge_attributes={"mask": torch.tensor([1, 0, 1, 1, 0, 0, 1]).bool()},
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layer", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_sample(dtype, layer, asynchronous):
    g = graph(dtype).to("npu")
    seeds = on_npu([0, 2, 1, 0], dtype)
    fun = g.sample_layer_neighbors if layer else g.sample_neighbors
    for fanout, replace, ptr in [
        (-1, False, [0, 2, 3, 3, 5]),
        (0, False, [0, 0, 0, 0, 0]),
        (2, True, [0, 2, 4, 4, 6]),
        (2, False, [0, 2, 3, 3, 5]),
    ]:
        res = fun(
            seeds,
            torch.tensor([fanout]),
            replace,
            "mask",
            async_op=asynchronous,
        )
        if asynchronous:
            res = res.wait()
        equal(res.sampled_csc.indptr, ptr)
        assert res.sampled_csc.indices.dtype == dtype
        if fanout and not replace:
            equal(res.original_edge_ids, [0, 2, 3, 0, 2])
        if replace:
            src = res.sampled_csc.indices.cpu().tolist()
            assert set(src[0:2] + src[4:6]) <= {0, 3}
            assert src[2:4] == [1, 1]
    empty = g.in_subgraph(nodes=seeds[:0])
    equal(empty.sampled_csc.indptr, [0])
    equal(g.in_subgraph(seeds).original_edge_ids, [0, 1, 2, 3, 4, 0, 1, 2])


def test_labor_and_full_exponent_weights():
    g = gb.fused_csc_sampling_graph(
        on_npu([0, 3, 6, 6]),
        on_npu([0, 1, 2, 0, 1, 2]),
        edge_attributes={
            "w": on_npu([1e-300, 1e-100, 1e300] * 2, torch.float64)
        },
    )
    seeds = on_npu([0, 1])
    for w in [None, "w"]:
        values = []
        for _ in range(2):
            sub = g.sample_layer_neighbors(
                seeds,
                torch.tensor([1]),
                probs_name=w,
                random_seed=torch.tensor([123, 456]),
                seed2_contribution=0.3,
            )
            values.append(sub.sampled_csc.indices.cpu().tolist())
        assert values[0] == values[1]
        assert values[0][0] == values[0][1]
        if w:
            assert values[0] == [2, 2]


@pytest.mark.parametrize("layer", [False, True])
def test_temporal(layer):
    g = graph().to("npu")
    g.add_node_attribute("ts", on_npu([3, 6, 2, 8]))
    g.add_edge_attribute("ts", on_npu([4, 5, 6, 2, 4, 6, 7]))
    fun = (
        g.temporal_sample_layer_neighbors
        if layer
        else g.temporal_sample_neighbors
    )
    sub = fun(
        on_npu([0, 2, 3]),
        on_npu([7, 7, 8]),
        torch.tensor([-1]),
        seeds_pre_time_window=on_npu([5, 4, 5]),
        node_timestamp_attr_name="ts",
        edge_timestamp_attr_name="ts",
    )
    equal(sub.sampled_csc.indptr, [0, 1, 1, 2])
    equal(sub.original_edge_ids, [0, 6])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_compact_and_membership(dtype):
    top = torch.iinfo(dtype).max
    a, b, c = top - 2, top - 1, top
    src, dst = on_npu([b, c, a, b], dtype), on_npu([c, a], dtype)
    compact = torch.ops.graphbolt.unique_and_compact(src, dst, dst, 0, 1)
    equal(compact[0], [c, a, b])
    equal(compact[1], [2, 0, 1, 2])
    equal(compact[2], [0, 1])
    equal(gb.isin(src, dst), [False, True, True, False])
    equal(
        gb.expand_indptr(
            on_npu([0, 2, 2, 3], dtype), node_ids=on_npu([a, b, c], dtype)
        ),
        [a, a, c],
    )


@pytest.mark.parametrize("pin", ["resident", "inplace", "copy"])
def test_public_cached_pipeline(pin):
    g = graph()
    g = (
        g.pin_memory_()
        if pin == "inplace"
        else g.to("npu" if pin == "resident" else "pinned")
    )
    n = on_npu([0, 2, 1, 0])
    sub = g.sample_neighbors(
        seeds=n, fanouts=torch.tensor([-1]), probs_name="mask", async_op=True
    ).wait()
    equal(sub.original_edge_ids, [0, 2, 3, 0, 2])
    loader = gb.ItemSampler(
        gb.ItemSet(n, names="seeds"), batch_size=2
    ).sample_neighbor(
        g,
        [-1, -1],
        overlap_fetch=True,
        num_gpu_cached_edges=7,
        asynchronous=True,
    )
    for _ in range(2):
        batches = list(loader)
        assert all(x.input_nodes.device.type == "npu" for x in batches)
        for x in batches:
            assert x.blocks[0].device.type == "npu"
    assert 0 < g._gpu_graph_cache.miss_rate < 1
    x = torch.arange(24).reshape(6, 4)
    base = gb.TorchBasedFeature(x.npu() if pin == "resident" else x)
    if pin != "resident":
        base.pin_memory_()
    f = gb.gpu_cached_feature(base, 4 * x[0].nbytes)
    for _ in range(2):
        equal(f.read(n), x[n.cpu()].tolist())
    assert 0 < f.miss_rate < 1
    stages = list(f.read_async(n))
    equal(stages[-1].wait(), x[n.cpu()].tolist())


def test_graph_cache_duplicates_and_budget():
    cache = GPUGraphCache(3, 2, torch.int32, [torch.int64], True, device="npu")
    ptr, data = on_npu([0, 2, 3, 6], torch.int32), on_npu(
        [10, 11, 12, 13, 14, 15]
    )
    keys = on_npu([2, 0, 0, 1], torch.int32)
    for expected in [[2, 0, 0, 1], [2, 1], [2]]:
        missing, replace = cache.query(keys)
        equal(missing, expected)
        fetched = torch.ops.graphbolt.index_select_csc_batched(
            ptr, [data], missing, False, None
        )
        out, fields = replace(*fetched)
        equal(out, [0, 3, 5, 7, 8])
        equal(fields[0], [13, 14, 15, 10, 11, 10, 11, 12])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_heterogeneous(dtype):
    nt = {"a": 0, "b": 1}
    et = {"a:x:a": 0, "b:y:a": 1, "a:z:b": 2}
    args = (
        torch.tensor([0, 2, 3, 5, 5]),
        torch.tensor([1, 2, 3, 1, 0]),
        torch.tensor([0, 2, 4]),
        torch.tensor([0, 1, 1, 2, 2]),
        nt,
        et,
    )
    args = tuple(t.to(dtype) for t in args[:4]) + args[4:]
    cpu = gb.fused_csc_sampling_graph(*args)
    seeds = {"a": torch.tensor([1, 0]), "b": torch.tensor([0])}
    seeds = {k: v.to(dtype) for k, v in seeds.items()}
    ref = cpu.sample_neighbors(seeds, torch.tensor([-1, -1, -1]))
    for g in [cpu.to("npu"), cpu.pin_memory_()]:
        sub = g.sample_neighbors(
            {t: v.npu() for t, v in seeds.items()}, torch.tensor([-1, -1, -1])
        )
        for t in et:
            assert sub.sampled_csc[t].indptr.dtype == dtype
            equal(sub.sampled_csc[t].indptr, ref.sampled_csc[t].indptr.tolist())
            equal(
                sub.sampled_csc[t].indices, ref.sampled_csc[t].indices.tolist()
            )
            equal(sub.original_edge_ids[t], ref.original_edge_ids[t].tolist())


def test_disk_feature(tmp_path):
    import numpy as np

    path = tmp_path / "feature.npy"
    x = np.arange(28, dtype="float32").reshape(7, 4)
    np.save(path, x)
    feature = gb.DiskBasedFeature(str(path))
    ids = on_npu([6, 1, 5, 1])
    expected = x[ids.cpu().numpy()].tolist()
    equal(feature.read(ids), expected)
    stages = list(feature.read_async(ids))
    assert len(stages) == feature.read_async_num_stages(ids.device)
    equal(stages[-1].wait(), expected)


def test_feature_cache_update_and_shrink():
    x = torch.arange(36).reshape(9, 4)
    f = gb.gpu_cached_feature(
        gb.TorchBasedFeature(x).pin_memory_(), 4 * x[0].nbytes
    )
    keys = on_npu([0, 2, 0])
    pending = list(f.read_async(keys))[-1]
    new = on_npu([[-5] * 4])
    f.update(new, on_npu([0]))
    pending.wait()
    equal(f.read(keys), [[-5] * 4, [8, 9, 10, 11], [-5] * 4])
    assert x[0].tolist() == [-5] * 4
    f.update(on_npu([[33, 33], [44, 44]]))
    equal(f.read(on_npu([1, 0])), [[44, 44], [33, 33]])
    f.update(on_npu([], torch.long).reshape(0, 2))
    equal(f.read(on_npu([])), [])


@pytest.mark.skipif(torch.npu.device_count() < 2, reason="requires two NPUs")
def test_pinned_concurrent_cards():
    g = graph().pin_memory_()
    x = torch.arange(28).reshape(7, 4)
    feat = gb.TorchBasedFeature(x).pin_memory_()
    futures = []
    for card in [0, 1, 0, 1]:
        ids = torch.tensor([0, 2], device=torch.device("npu", card))
        # Submit and drop futures, then submit to the other card before waiting.
        g.sample_neighbors(ids, torch.tensor([1]), async_op=True)
        list(feat.read_async(ids))
        futures.append(
            (
                g.sample_neighbors(ids, torch.tensor([-1]), async_op=True),
                list(feat.read_async(ids))[-1],
                card,
            )
        )
    bad = g.sample_neighbors(on_npu([0]), torch.tensor([-2]), async_op=True)
    with pytest.raises(AssertionError) as exc:
        bad.wait()
    # Keeping an exception alive must not keep its mapped graph alive.
    assert exc.value is not None
    other = torch.tensor([0], device="npu:1")
    equal(g.in_subgraph(other).original_edge_ids, [0, 1, 2])
    for sample, read, card in reversed(futures):
        ids = sample.wait().original_edge_ids
        assert ids.device.index == card
        equal(ids, [0, 1, 2, 3, 4])
        equal(read.wait(), [[0, 1, 2, 3], [8, 9, 10, 11]])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cooperative_rank_assignment(dtype):
    top = torch.iinfo(dtype).max
    vals = [1, 4, 5, 2, top, top - 1, top - 2, 0, 2, 1]
    ids = on_npu(vals, dtype)

    # Scalar Philox4x32-10 reference for the CUDA partitioning function.
    def owner(node):
        mask = 2**32 - 1
        block, lane = divmod(node, 4)
        x, y, z, w = block & mask, block >> 32, 0, 0
        a, b = 999961, 0
        for _ in range(10):
            p, q = x * 0xD2511F53, z * 0xCD9E8D57
            x, y, z, w = (
                (q >> 32) ^ y ^ a,
                q & mask,
                (p >> 32) ^ w ^ b,
                p & mask,
            )
            a, b = (a + 0x9E3779B9) & mask, (b + 0xBB67AE85) & mask
        return [x, y, z, w][lane] % 7

    for rank in [0, 2, 6]:
        ((nodes, inv, offs),) = torch.ops.graphbolt.rank_sort_async(
            [ids], rank, 7
        ).wait()
        expected = sorted(vals, key=lambda v: (owner(v) - rank) % 7)
        equal(nodes, expected)
        equal(nodes[inv], vals)
        assert offs.tolist() == [
            sum((owner(v) - rank) % 7 < i for v in vals) for i in range(8)
        ]
        unique, compact, _ = gb.unique_and_compact([ids], rank, 7)
        equal(unique[compact[0]], vals)
        equal(unique, list(dict.fromkeys(expected)))


def _cooperative_worker(rank, init_method):
    from datetime import timedelta
    import torch.distributed as dist

    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    dist.init_process_group(
        "hccl",
        rank=rank,
        world_size=2,
        device_id=device,
        init_method=init_method,
        timeout=timedelta(seconds=90),
    )
    try:
        g = graph().to(device)
        seeds = torch.tensor([rank, 2, 1 - rank, 3], device=device)
        loader = gb.ItemSampler(
            gb.ItemSet(seeds, names="seeds"), batch_size=2
        ).sample_neighbor(g, [-1], cooperative=True, asynchronous=True)
        for batch in loader:
            sg = batch.sampled_subgraphs[0]
            values = (
                batch.input_nodes.float().reshape(-1, 1).requires_grad_(True)
            )
            out = gb.CooperativeConv()(sg, values)
            assert torch.equal(out.flatten().long(), sg.original_row_node_ids)
            out.sum().backward()
            assert values.grad is not None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.npu.device_count() < 2, reason="requires two NPUs")
def test_hccl_cooperative_sampling_and_grad(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _cooperative_worker, args=((tmp_path / "group").as_uri(),), nprocs=2
    )


def test_dataloader_with_feature_fetch():
    g = graph().pin_memory_()
    x = torch.arange(16).reshape(4, 4)
    node_feature = gb.gpu_cached_feature(
        gb.TorchBasedFeature(x).pin_memory_(), x.nbytes
    )
    edge_x = torch.arange(14).reshape(7, 2)
    edge_feature = gb.cpu_cached_feature(gb.TorchBasedFeature(edge_x), 16000)
    fs = gb.BasicFeatureStore(
        {("node", None, "x"): node_feature, ("edge", None, "y"): edge_feature}
    )
    pipe = gb.ItemSampler(
        gb.ItemSet(torch.tensor([0, 2, 3, 1]), names="seeds"), batch_size=2
    )
    pipe = (
        pipe.copy_to("npu")
        .sample_neighbor(
            g,
            [-1],
            overlap_fetch=True,
            num_gpu_cached_edges=7,
            asynchronous=True,
        )
        .fetch_feature(fs, ["x"], ["y"])
    )
    for batch in gb.DataLoader(pipe):
        equal(batch.node_features["x"], x[batch.input_nodes.cpu()].tolist())
        equal(
            batch.edge_features[0]["y"],
            edge_x[batch.sampled_subgraphs[0].original_edge_ids.cpu()].tolist(),
        )


def test_pinned_overlapping_attributes():
    storage = torch.arange(14)
    g = gb.fused_csc_sampling_graph(
        torch.tensor([0, 3, 3, 5, 7]),
        torch.tensor([0, 2, 3, 1, 0, 0, 1]),
        node_attributes={"ts": storage[:4]},
        edge_attributes={gb.ORIGINAL_EDGE_ID: storage[:7]},
    )
    g.pin_memory_()
    sub = g.sample_neighbors(on_npu([2, 3]), torch.tensor([-1]))
    equal(sub.original_edge_ids, [3, 4, 5, 6])


def test_large_uniform_replacement():
    g = graph(torch.int32).to("npu")
    result = g.sample_neighbors(
        on_npu([0, 1, 3], torch.int32),
        torch.tensor([4096]),
        replace=True,
        probs_name="mask",
    )
    equal(result.sampled_csc.indptr, [0, 4096, 4096, 8192])
    ids = result.original_edge_ids.cpu()
    assert set(ids[:4096].tolist()) == {0, 2}
    assert ids[4096:].unique().tolist() == [6]


@pytest.mark.parametrize("card", [0, 1])
def test_weighted_replacement_long_tailed_rows(card):
    if torch.npu.device_count() <= card:
        pytest.skip("NPU unavailable")
    dev = torch.device("npu", card)
    gb.seed(20261201)
    # Empty and singleton rows surround unequal, non-power-of-two trees.
    # Row 0 has huge weights, row 2 is subnormal, and row 4 has equal
    # extremely small weights. A single FP32 prefix sum loses entire rows.
    degrees = [3, 0, 2, 7, 3, 4097, 1] + [1] * 128
    ptr = torch.tensor([0] + degrees).cumsum(0)
    weights = torch.ones(ptr[-1], dtype=torch.float64)
    weights[:3] = torch.tensor([0.0, 1e300, 3e300], dtype=torch.float64)
    weights[3:5] = torch.tensor([1e-315, 3e-315], dtype=torch.float64)
    weights[5:12] = 0
    weights[12:15] = 1e-300
    weights[15:4112] = 1.0
    weights[4112:] = 1e-310
    indices = torch.arange(weights.numel()) % len(degrees)
    g = gb.fused_csc_sampling_graph(
        ptr.to(dev), indices.to(dev), edge_attributes={"w": weights.to(dev)}
    )
    seeds = torch.tensor([5, 0, 3, 4, 2, 0, 1] + list(range(6, len(degrees))))
    k = 513
    res = g.sample_neighbors(
        seeds.to(dev), torch.tensor([k]), replace=True, probs_name="w"
    )
    eids = res.original_edge_ids.cpu()
    boundaries = res.sampled_csc.indptr.cpu().tolist()
    assert res.original_edge_ids.device == dev
    assert torch.equal(indices[eids], res.sampled_csc.indices.cpu())
    for i, row in enumerate(seeds.tolist()):
        ids = eids[boundaries[i] : boundaries[i + 1]]
        assert ids.numel() == (0 if row in (1, 3) else k)
        assert ((ids >= ptr[row]) & (ids < ptr[row + 1])).all()
        assert (weights[ids] > 0).all()
        if row in (0, 2):
            high = (ids == ptr[row + 1] - 1).sum().item()
            assert abs(high - 0.75 * k) < 6 * (k * 0.75 * 0.25) ** 0.5
        elif row == 4:
            counts = torch.bincount(ids - ptr[row], minlength=3)
            assert ((counts - k / 3).abs() < 6 * (k * 2 / 9) ** 0.5).all()
        elif row == 5:
            assert (ids - ptr[row]).max() > 0.95 * degrees[row]


def test_heterogeneous_temporal_weighted_replacement():
    g = gb.fused_csc_sampling_graph(
        on_npu([0, 3, 3, 5, 5]),
        on_npu([1, 2, 3, 0, 1]),
        node_type_offset=on_npu([0, 2, 4]),
        type_per_edge=on_npu([0, 1, 1, 2, 2]),
        node_type_to_id={"a": 0, "b": 1},
        edge_type_to_id={"a:x:a": 0, "b:y:a": 1, "a:z:b": 2},
        edge_attributes={
            "ts": on_npu([5, 6, 5, 7, 10]),
            "w": on_npu([1e300, 1e-300, 0.0, 1e-315, 2e300], torch.float64),
        },
    )
    sub = g.temporal_sample_neighbors(
        {"a": on_npu([1, 0, 0]), "b": on_npu([0])},
        {"a": on_npu([8, 8, 5]), "b": on_npu([10])},
        torch.tensor([3, 5, 7]),
        replace=True,
        probs_name="w",
        edge_timestamp_attr_name="ts",
    )
    for etype, k, eid in [("a:x:a", 3, 0), ("b:y:a", 5, 1), ("a:z:b", 7, 3)]:
        equal(sub.original_edge_ids[etype], [eid] * k)
        equal(
            sub.sampled_csc[etype].indptr, [0, k] if eid == 3 else [0, 0, k, k]
        )
