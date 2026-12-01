"""Exercise DistEmbedding updates with a DGL KV server and HCCL trainers.

Start one DistGraphServer per partition and launch this file with torchrun
on the trainer hosts. Set DGL_DIST_MODE=distributed, DGL_IP_CONFIG and
DGL_CONF_PATH to the server list and graph partition JSON. With DGL_ROLE=server
the same entry point starts a server using the standard DGL server environment.
"""

import json
import os

import torch
import torch.distributed as dist

import dgl.distributed as dgldist
from dgl.distributed.optim import SparseAdagrad, SparseAdam


def main():
    dgldist.initialize(os.environ["DGL_IP_CONFIG"])
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl", device_id=device)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        with open(os.environ["DGL_CONF_PATH"], encoding="utf-8") as config:
            graph = dgldist.DistGraph(json.load(config)["graph_name"])
        for optimizer_type in (SparseAdagrad, SparseAdam):
            emb = dgldist.DistEmbedding(
                graph.num_nodes(), 3, optimizer_type.__name__,
                part_policy=graph.get_node_partition_policy(graph.ntypes[0]),
            )
            optimizer = optimizer_type([emb], lr=0.1)
            ids = torch.tensor([0, graph.num_nodes() - 1, 0], dtype=torch.int64)
            if rank == 0:
                # KV rows are host resident. Clients may compute the gradient
                # on either CPU or NPU while HCCL always exchanges NPU tensors.
                emb(ids, device=device).sum().backward()
            else:
                emb(ids[:1], device=device)
            optimizer.step()
            optimizer.zero_grad()
            if rank == world - 1:
                emb(ids, device=torch.device("cpu")).sum().backward()
            optimizer.step()
            with torch.no_grad():
                actual = emb(torch.arange(graph.num_nodes()))
            expected = torch.zeros_like(actual)
            expected[ids.unique()] = -0.2 if optimizer_type is SparseAdam else -(0.1 + 0.1 / 2**0.5)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            if rank == 0:
                print(f"PASS DistGraph/HCCL {optimizer_type.__name__}", flush=True)
    finally:
        dist.destroy_process_group()
        dgldist.exit_client()


if __name__ == "__main__":
    main()
