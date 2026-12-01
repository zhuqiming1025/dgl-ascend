"""Lifetime management for GraphBolt access to DGL registered host tensors."""

from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from inspect import signature
from traceback import clear_frames

import torch

from ... import ndarray as nd


def npu_only():
    return (
        not torch.cuda.is_available()
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    )


def pin_inplace(tensor, owners):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or not tensor.numel()
    ):
        return tensor
    key = (tensor.data_ptr(), tensor.nbytes)
    if key in owners:
        return tensor
    if not tensor.is_contiguous():
        raise ValueError(
            "GraphBolt in-place pinning requires contiguous tensors"
        )
    owner = nd.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))
    owner.pin_memory_()
    owners[key] = owner
    return tensor


def mapped(tensor, device):
    if tensor is None or tensor.device == device:
        return tensor
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError(
            "NPU access requires contiguous registered CPU memory or local NPU tensors"
        )
    if not tensor.numel():
        return torch.empty_like(tensor, device=device)
    owner = nd.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))
    alias = nd.ascend_mapped_array(owner, device.index)
    return torch.utils.dlpack.from_dlpack(alias.to_dlpack())


# A CANN host range can be mapped by one card at a time. Create and release
# leases on the worker itself, even if the caller drops its Future.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graphbolt-uva")


def submit(device, operation, *args):
    stream = torch.npu.current_stream(device)

    def work():
        with torch.npu.device(device), torch.npu.stream(stream):
            try:
                return operation(*args)
            except Exception as exc:
                # A stored exception must not retain borrowed device mappings.
                clear_frames(exc.__traceback__)
                raise

    class Waiter:
        def __init__(self, future):
            self.future = future

        def wait(self):
            future, self.future = self.future, None
            return future.result()

    return Waiter(_pool.submit(work))


def mapped_sampling(func):
    parameters = signature(func)

    @wraps(func)
    def run(graph, *args, **kwargs):
        seeds = args[0] if args else kwargs.get("seeds", kwargs.get("nodes"))
        probe = (
            next(iter(seeds.values()), None)
            if isinstance(seeds, dict)
            else seeds
        )
        if (
            probe is None
            or probe.device.type != "npu"
            or graph.csc_indptr.device == probe.device
        ):
            return func(graph, *args, **kwargs)
        from .fused_csc_sampling_graph import fused_csc_sampling_graph

        device = probe.device
        bound = parameters.bind(graph, *args, **kwargs)
        asynchronous = bound.arguments.get("async_op", False)
        if asynchronous:
            bound.arguments["async_op"] = False

        # Keep offsets on the host for GraphBolt's per-type metadata.
        def sample():
            view = fused_csc_sampling_graph(
                mapped(graph.csc_indptr, device),
                mapped(graph.indices, device),
                graph.node_type_offset,
                mapped(graph.type_per_edge, device),
                graph.node_type_to_id,
                graph.edge_type_to_id,
                (
                    None
                    if graph.node_attributes is None
                    else {
                        k: mapped(v, device)
                        for k, v in graph.node_attributes.items()
                    }
                ),
                (
                    None
                    if graph.edge_attributes is None
                    else {
                        k: mapped(v, device)
                        for k, v in graph.edge_attributes.items()
                    }
                ),
            )
            try:
                return func(view, *bound.args[1:], **bound.kwargs)
            except Exception as exc:
                clear_frames(exc.__traceback__)
                raise
            finally:
                torch.npu.current_stream(device).synchronize()
                del view

        return submit(device, sample) if asynchronous else sample()

    return run


def slice_csc(ptr, fields, seeds, with_edge_ids):
    device = seeds.device
    ptr = mapped(ptr, device)
    fields = [mapped(t, device) for t in fields]
    try:
        return torch.ops.graphbolt.index_select_csc_batched(
            ptr, fields, seeds, with_edge_ids, None
        )
    finally:
        torch.npu.current_stream(device).synchronize()
