"""
End-to-end distributed GNN training verification on Ascend NPU covering 8 components:
  1. Graph partitioning (METIS)
  2. Distributed graph storage (partition + HALO, partition book)
  3. Distributed neighbor sampling (NeighborSampler + mini-batch DataLoader)
  4. Cross-device communication (NodeEmbedding HCCL all-to-all)
  5. Forward propagation (SpMM + linear)
  6. Backward propagation (gradient through SpMM + linear)
  7. Gradient synchronization (DistributedDataParallel)
  8. Parameter updates (Adam + SparseAdagrad)

Each epoch verifies specific components; convergence verifies end-to-end correctness.

Usage:
  torchrun --standalone --nproc-per-node=2 tests/ascend/test_dist_gcn_full_pipeline_npu.py
  Add --dataset synthetic to run without downloading Cora. For a multi-host
  torchrun job, pass --partition-root with a shared directory on every host.
"""

import argparse
import os
import tempfile
os.environ['DGL_SPMM_SUM_AIV_ONLY'] = '1'
os.environ['DGL_SPMM_USE_PYTORCH_STREAM'] = '1'
import torch
import torch.nn as nn
import torch.distributed as dist
import dgl
import dgl.function as fn
import dgl.distributed
from dgl.data import CoraGraphDataset
from dgl.nn.pytorch.sparse_emb import NodeEmbedding
from dgl.optim.pytorch.sparse_optim import SparseAdagrad
from dgl.dataloading import NeighborSampler, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP


def warmup_npu_mm_backward(device):
    """Warmup torch_npu matrix multiply backward to work around a cold-start bug
    where the first mm/addmm backward call returns all-zeros.
    """
    dummy_x = torch.randn(2, 4, device=device, requires_grad=True)
    dummy_w = torch.randn(4, 4, device=device, requires_grad=True)
    dummy_out = torch.mm(dummy_x, dummy_w.T)
    dummy_out.sum().backward()


class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)

    def forward(self, block, h):
        with block.local_scope():
            block.srcdata['h'] = h.half()
            block.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
            h = block.dstdata['h'].float()
            return self.linear(h)


class GCN(nn.Module):
    def __init__(self, in_feats, hidden, out_feats):
        super().__init__()
        self.layer1 = GCNLayer(in_feats, hidden)
        self.layer2 = GCNLayer(hidden, out_feats)

    def forward(self, blocks, h):
        h = torch.relu(self.layer1(blocks[0], h))
        h = self.layer2(blocks[1], h)
        return h


def verify_sampling(blocks, inner_mask, rank):
    assert len(blocks) == 2, f"[Rank {rank}] Expected 2 blocks, got {len(blocks)}"
    for i, b in enumerate(blocks):
        assert b.num_src_nodes() > 0, f"[Rank {rank}] block[{i}] has no src nodes"
        assert b.num_dst_nodes() > 0, f"[Rank {rank}] block[{i}] has no dst nodes"
    print(f"  [Rank {rank}] Sampling OK: block[0] {blocks[0].num_src_nodes()}→{blocks[0].num_dst_nodes()}, "
          f"block[1] {blocks[1].num_src_nodes()}→{blocks[1].num_dst_nodes()}", flush=True)


def verify_forward(logits_npu, blocks, h, model, rank, device):
    h_cpu = h.cpu().float()
    blocks_cpu = [b.to('cpu') for b in blocks]

    state = model.module.state_dict()
    l1_weight = state['layer1.linear.weight']
    l1_bias = state['layer1.linear.bias']
    l2_weight = state['layer2.linear.weight']
    l2_bias = state['layer2.linear.bias']

    with torch.no_grad():
        with blocks_cpu[0].local_scope():
            blocks_cpu[0].srcdata['h'] = h_cpu
            blocks_cpu[0].update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
            h1_ref = blocks_cpu[0].dstdata['h']
        h1_ref = torch.relu(torch.nn.functional.linear(h1_ref, l1_weight.cpu(), l1_bias.cpu()))

        with blocks_cpu[1].local_scope():
            blocks_cpu[1].srcdata['h'] = h1_ref
            blocks_cpu[1].update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
            h2_ref = blocks_cpu[1].dstdata['h']
        logits_ref = torch.nn.functional.linear(h2_ref, l2_weight.cpu(), l2_bias.cpu())

    diff = (logits_npu.cpu().float() - logits_ref).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    ref_max = logits_ref.abs().max().item()
    npu_max = logits_npu.cpu().float().abs().max().item()
    print(f"  [Rank {rank}] Forward max_diff={max_diff:.6f}  mean_diff={mean_diff:.6f}  "
          f"ref_max={ref_max:.4f}  npu_max={npu_max:.4f}", flush=True)
    assert torch.allclose(logits_npu.cpu().float(), logits_ref, atol=1e-1, rtol=1e-1), \
        f"[Rank {rank}] Forward mismatch: max_diff={max_diff:.4f} atol=1e-1 rtol=1e-1"


def verify_backward(model, emb, rank):
    has_grad = False
    for name, p in model.module.named_parameters():
        if p.grad is not None:
            has_grad = True
            assert torch.isfinite(p.grad).all(), \
                f"[Rank {rank}] Non-finite grad in {name}"
            assert p.grad.abs().max().item() > 0, \
                f"[Rank {rank}] Zero grad in {name}"
    assert has_grad, f"[Rank {rank}] No model parameters received gradients"

    gradients = [value.grad for _, value in emb.trace if value.grad is not None]
    assert gradients, f"[Rank {rank}] No gradient for sampled embedding rows"
    assert all(torch.isfinite(grad).all().item() for grad in gradients)
    assert any(torch.count_nonzero(grad).item() for grad in gradients)
    print(f"  [Rank {rank}] Backward OK", flush=True)


def verify_ddp_sync(model, rank):
    for name, p in model.module.named_parameters():
        reference = p.detach().clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(p.detach(), reference, rtol=0, atol=0,
                                   msg=f"DDP parameter {name} differs on rank {rank}")
    print(f"  [Rank {rank}] DDP sync OK", flush=True)


def make_training_graph(dataset):
    if dataset == "cora":
        data = CoraGraphDataset(transform=dgl.AddSelfLoop())
        return data[0], data.num_classes
    # Constant degree and class-local neighbours make convergence reproducible.
    labels = torch.arange(512) % 4
    dst = torch.arange(512).repeat_interleave(8)
    src = (dst + 4 * torch.arange(8).repeat(512)) % 512
    # Cross-class edges exercise two-hop HALO reads after partitioning.
    src[::104] = (dst[::104] + 1) % 512
    graph = dgl.graph((src, dst), num_nodes=512)
    graph.ndata["label"] = labels
    return graph, 4


def worker_fn(rank, world_size, device, dataset, partition_root, epochs):
    # Only the writer needs the source dataset. Remote ranks read their own
    # graph/feature shards and the common partition metadata.
    temporary_partitions = None
    metadata = [None]
    if rank == 0:
        full_g, num_classes = make_training_graph(dataset)
        if partition_root is not None:
            os.makedirs(partition_root, exist_ok=True)
        temporary_partitions = tempfile.TemporaryDirectory(dir=partition_root, prefix="dgl-gcn-")
        dgl.distributed.partition_graph(
            full_g.to(device), dataset, world_size, temporary_partitions.name,
            num_hops=2, part_method="metis", graph_formats=["coo", "csc", "csr"],
        )
        config = os.path.join(temporary_partitions.name, dataset + ".json")
        metadata[0] = (config, full_g.num_nodes(), num_classes)
    dist.broadcast_object_list(metadata, src=0, device=device)
    part_config, num_nodes, num_classes = metadata[0]
    if not os.path.isfile(part_config):
        raise FileNotFoundError(f"{part_config} is unavailable on rank {rank}. Set --partition-root to a shared directory.")
    part_g, node_feats, _, gpb, _, _, _ = dgl.distributed.load_partition(
        part_config, rank, load_feats=True
    )
    in_feats, hidden = 32, 64
    part_g = part_g.int()
    part_g = part_g.formats(['coo', 'csc', 'csr'])
    part_g.create_formats_()

    inner_mask = part_g.ndata['inner_node'].bool()
    seed_nodes = torch.where(inner_mask)[0].to(torch.int32)
    global_nid_map = part_g.ndata[dgl.NID].to(device)
    # Partitions use reshuffled global IDs. The saved label shard is in
    # partition-book order, which can differ from the source dataset order.
    local_ids = gpb.nid2localnid(part_g.ndata[dgl.NID][inner_mask], rank).long()
    label_key = next(key for key in node_feats if key.endswith("/label"))
    labels_by_node = torch.empty(part_g.num_nodes(), dtype=torch.long)
    labels_by_node[seed_nodes.long()] = node_feats[label_key][local_ids].long()
    labels_by_node = labels_by_node.to(device)

    local_count = inner_mask.sum().item()
    halo_count = part_g.num_nodes() - local_count
    print(f"  [Rank {rank}] [2] Dist storage OK: {local_count} local + {halo_count} HALO nodes", flush=True)

    # ── 3. Distributed neighbor sampling ─────────────────────────────
    counts = [None] * world_size
    dist.all_gather_object(counts, local_count)
    if min(counts) == 0:
        raise ValueError(f"Training requires a nonempty shard on each rank: {counts}")
    # Sparse all-to-all and DDP perform collectives on every batch.
    seed_nodes = seed_nodes[torch.arange(max(counts)) % local_count]
    sampler = NeighborSampler([5, 5], fused=False)
    dataloader = DataLoader(
        part_g.to(device), seed_nodes.to(device), sampler,
        device=device,
        batch_size=64,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    # ── 4. Cross-device communication ────────────────────────────────
    emb = NodeEmbedding(num_nodes, in_feats, "node_feat", device=device)
    emb_opt = SparseAdagrad([emb], lr=0.1)

    # ── 5/7/8. Model + DDP + optimizer ──────────────────────────────
    torch.manual_seed(42 + rank)
    model = GCN(in_feats, hidden, num_classes).to(device)
    model = DDP(model, device_ids=None)
    model_opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fcn = nn.CrossEntropyLoss()

    # Warmup torch_npu mm backward (cold-start bug workaround)
    warmup_npu_mm_backward(device)
    if rank == 0:
        print("  [Warmup] NPU mm backward warmup done", flush=True)

    # ── Training loop ────────────────────────────────────────────────
    losses = []
    accs = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (input_nodes, output_nodes, blocks) in enumerate(dataloader):
            input_gids = global_nid_map[input_nodes]

            # Component 4: Cross-device communication (HCCL all-to-all)
            h = emb(input_gids, device=device)

            # Component 5: Forward propagation
            #   SpMM (half) + Linear + ReLU on NPU
            logits = model(blocks, h)
            labels = labels_by_node[output_nodes.long()]
            loss = loss_fcn(logits, labels)

            # ── Epoch 0, batch 0: sampling verification (warm-up, no forward/backward verify) ──
            if epoch == 0 and batch_idx == 0:
                print(f"  [Rank {rank}] [3] Sampling verifying...", flush=True)
                verify_sampling(blocks, inner_mask, rank)

            model_opt.zero_grad()
            emb_opt.zero_grad()

            # Component 6: Backward propagation
            loss.backward()

            # ── Epoch 0, batch 1: forward + backward verification ──
            if epoch == 0 and batch_idx == 1:
                print(f"  [Rank {rank}] [5] Forward verifying (vs CPU)...", flush=True)
                verify_forward(logits, blocks, h, model, rank, device)
                print(f"  [Rank {rank}] [6] Backward verifying...", flush=True)
                verify_backward(model, emb, rank)

            # Component 7: Gradient sync (DDP allreduce) + Component 8: Parameter update
            model_opt.step()
            emb_opt.step()

            epoch_loss += loss.item() * labels.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        stats = torch.tensor([epoch_loss, correct, total], device=device)
        dist.all_reduce(stats)
        total_loss, total_correct, total = stats.cpu().tolist()
        avg_loss = total_loss / total
        avg_acc = total_correct / total
        losses.append(avg_loss)
        accs.append(avg_acc)

        if rank == 0:
            print(f"  [Epoch {epoch:02d}] loss={avg_loss:.4f}  acc={avg_acc:.4f}  [{total} samples]", flush=True)

        # Component 7 verification: DDP parameter sync across ranks
        if epoch % 5 == 0:
            dist.barrier()
            print(f"  [Rank {rank}] [7] DDP sync verifying...", flush=True)
            verify_ddp_sync(model, rank)

    # ── Final verification ───────────────────────────────────────────
    assert torch.isfinite(torch.tensor(losses)).all(), \
        f"[Rank {rank}] Non-finite loss detected"
    assert losses[-1] < losses[0], \
        f"[Rank {rank}] Loss did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert accs[-1] > accs[0], \
        f"[Rank {rank}] Accuracy did not improve: {accs[0]:.4f} -> {accs[-1]:.4f}"
    assert emb.weight.norm().item() > 0, \
        f"[Rank {rank}] Embedding norm is zero"

    if rank == 0:
        print(f"  Convergence: {losses[0]:.4f} -> {losses[-1]:.4f}, "
              f"Acc: {accs[0]:.4f} -> {accs[-1]:.4f}", flush=True)
        print(f"  PASS [dist_gcn_full_pipeline]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cora", "synthetic"), default="cora")
    parser.add_argument("--partition-root", help="Shared parent directory for the per-run partition files")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("convergence comparison requires at least two epochs")
    assert "RANK" in os.environ, "Run with torchrun"
    local_rank = int(os.environ["LOCAL_RANK"])
    device_id = local_rank
    torch.npu.set_device(f"npu:{device_id}")
    dist.init_process_group(backend="hccl", device_id=torch.device(f"npu:{device_id}"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")

    if rank == 0:
        print("=== Distributed GNN pipeline verification "
              f"(world_size={world_size}) ===", flush=True)

    try:
        torch.manual_seed(2026)
        dgl.seed(2026)
        worker_fn(rank, world_size, device, args.dataset, args.partition_root, args.epochs)
    except Exception as e:
        import traceback
        print(f"  [Rank {rank}] FAIL [dist_gcn_full_pipeline]: {e}", flush=True)
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()

