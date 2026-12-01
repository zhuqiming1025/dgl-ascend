"""Train the same sampled GraphSAGE workload with HCCL or NCCL.

Example for one host:
    torchrun --standalone --nproc-per-node=2 tests/ascend/bench_distributed_sage.py --device npu

For multiple hosts, launch torchrun on each allocated host with the same
--nnodes, --rdzv-id and --rdzv-endpoint, plus --nproc-per-node for that host.
Pass --min-hosts 2 to the script when validating inter-host communication.
"""

import argparse
import json
import os
import socket
import time

import torch
import torch.distributed as dist

import dgl
from dgl.nn import SAGEConv
from torch.nn.parallel import DistributedDataParallel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["npu", "cuda"], required=True)
    parser.add_argument("--min-hosts", type=int, default=1)
    parser.add_argument("--nodes", type=int, default=16384)
    parser.add_argument("--degree", type=int, default=12)
    parser.add_argument("--fanout", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if min(args.nodes, args.degree, args.batch_size, args.features, args.steps,
           args.fanout, args.min_hosts) <= 0 or args.warmup < 0:
        parser.error("sizes and steps must be positive and warmup must be nonnegative")

    accel = getattr(torch, args.device)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(args.device, local_rank)
    accel.set_device(device)
    backend = "hccl" if args.device == "npu" else "nccl"
    dist.init_process_group(backend=backend, device_id=device)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        # Hostnames are reported so that two launches on one physical host
        # can be distinguished from an actual multi-host result.
        hosts = [None] * world
        dist.all_gather_object(hosts, socket.gethostname())
        if len(set(hosts)) < args.min_hosts:
            raise RuntimeError(f"Expected {args.min_hosts} hosts, observed {hosts}")

        torch.manual_seed(2026)
        dgl.seed(2026 + rank)
        dst = torch.arange(args.nodes).repeat_interleave(args.degree)
        src = torch.randint(args.nodes, (dst.numel(),))
        graph = dgl.graph((src, dst), num_nodes=args.nodes).int().formats("csc").to(device)
        features = torch.randn(args.nodes, args.features).to(device)
        targets = torch.randint(4, (args.nodes,)).to(device)
        layer = SAGEConv(args.features, 4, "mean").to(device)
        model = DistributedDataParallel(layer, device_ids=[local_rank])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        sampler = dgl.dataloading.NeighborSampler([args.fanout], fused=False)
        # Disjoint rank-local batches when batch_size * world <= nodes.
        offsets = torch.arange(args.batch_size, dtype=torch.int32, device=device)
        edge_count = 0
        for step in range(args.warmup + args.steps):
            if step == args.warmup:
                dist.barrier()
                accel.synchronize(device)
                start = time.perf_counter()
            seeds = (offsets + (rank + step * world) * args.batch_size) % args.nodes
            input_nodes, output_nodes, blocks = sampler.sample_blocks(graph, seeds)
            block = blocks[0]
            logits = model(block, features[input_nodes.long()])
            loss = torch.nn.functional.cross_entropy(logits, targets[output_nodes.long()])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step >= args.warmup:
                edge_count += block.num_edges()

        accel.synchronize(device)
        elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float32, device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        edges = torch.tensor(edge_count, dtype=torch.int64, device=device)
        dist.all_reduce(edges)
        # Model updates on different seed batches must yield identical replicas.
        for param in model.parameters():
            ref = param.detach().clone()
            dist.broadcast(ref, src=0)
            torch.testing.assert_close(param.detach(), ref)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        if rank == 0:
            seconds = elapsed.item()
            print(json.dumps({
                **vars(args), "world_size": world, "hosts": hosts, "backend": backend,
                "device_name": accel.get_device_name(device),
                "seconds": seconds,
                "seeds_per_second": args.steps * world * args.batch_size / seconds,
                "sampled_edges_per_second": edges.item() / seconds,
                "last_local_loss": loss.item(),
            }, sort_keys=True), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
