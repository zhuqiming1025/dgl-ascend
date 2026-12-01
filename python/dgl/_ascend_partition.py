"""Ascend graph partition construction using device-resident topology and IDs."""

import torch

from .base import DGLError, EID, ETYPE, NID, NTYPE
from .convert import graph


def _labels(g, node_part):
    if not g.is_homogeneous:
        raise DGLError("Graph partitioning requires a homogeneous graph")
    labels = torch.as_tensor(node_part, device=g.device)
    if labels.shape != (g.num_nodes(),) or labels.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise DGLError("node_part must have one integer partition ID per node")
    if labels.numel() and labels.min().item() < 0:
        raise DGLError("Partition IDs must be nonnegative")
    return labels.long()


def _sorted_by(primary, secondary):
    # Stable two-pass sorting avoids overflow from packing types and partition IDs.
    order = torch.argsort(secondary, stable=True)
    return order[torch.argsort(primary[order], stable=True)]


def reshuffle_graph(g, node_part):
    nodes = torch.arange(g.num_nodes(), dtype=g.idtype, device=g.device)
    if node_part is None:
        g.ndata["orig_id"] = nodes
        g.edata["orig_id"] = torch.arange(
            g.num_edges(), dtype=g.idtype, device=g.device
        )
        return g, None
    labels = _labels(g, node_part)
    order = (
        _sorted_by(labels, g.ndata[NTYPE])
        if NTYPE in g.ndata
        else torch.argsort(labels, stable=True)
    )
    old_to_new = torch.empty_like(nodes)
    old_to_new[order] = nodes
    src, dst = g.formats("coo").edges(order="eid")
    src, dst = old_to_new[src.long()], old_to_new[dst.long()]
    sorted_part = labels[order]
    # Incoming CSR order groups edges by destination. With edge types, first
    # group by destination partition and then by type within that partition.
    edge_order = torch.argsort(dst, stable=True)
    if ETYPE in g.edata:
        by_type = torch.argsort(g.edata[ETYPE][edge_order], stable=True)
        edge_order = edge_order[by_type]
        by_part = torch.argsort(
            sorted_part[dst[edge_order].long()], stable=True
        )
        edge_order = edge_order[by_part]
    result = graph(
        (src[edge_order], dst[edge_order]),
        num_nodes=g.num_nodes(),
        idtype=g.idtype,
        device=g.device,
    )
    result.ndata["orig_id"] = order.to(g.idtype)
    result.edata["orig_id"] = edge_order.to(g.idtype)
    return result, sorted_part


def _first_occurrences(ids):
    """Return distinct IDs in discovery order, preserving adjacency-list order."""
    if ids.numel() < 2:
        return ids
    values, positions = torch.sort(ids, stable=True)
    first = torch.ones_like(values, dtype=torch.bool)
    first[1:] = values[1:] != values[:-1]
    return ids[torch.sort(positions[first]).values]


def partition_graph_with_halo(g, node_part, hops, reshuffle, num_parts=None):
    if hops < 0:
        raise DGLError("extra_cached_hops must be nonnegative")
    if reshuffle:
        g, labels = reshuffle_graph(g, node_part)
        orig_nids, orig_eids = g.ndata["orig_id"], g.edata["orig_id"]
    else:
        labels = _labels(g, node_part)
        orig_nids = orig_eids = None
    # Materialize each orientation once. A restricted input keeps its formats.
    incoming = g.formats("csc")
    outgoing = g.formats("csr") if hops else None
    by_part = torch.argsort(labels, stable=True)
    parts, counts = torch.unique_consecutive(
        labels[by_part], return_counts=True
    )
    # The Python dictionary needs just the part IDs and sizes on the host.
    groups = torch.stack((parts, counts), dim=1).cpu().tolist()
    if num_parts is not None:
        counts = dict(groups)
        groups = [(pid, counts.get(pid, 0)) for pid in range(num_parts)]
    inverse = torch.full((g.num_nodes(),), -1, dtype=g.idtype, device=g.device)
    result = {}
    offset = 0
    for pid, count in groups:
        inner = by_part[offset : offset + count].to(g.idtype)
        offset += count
        node_batches = [inner]
        edge_batches = [] if count else [(inner, inner, inner)]
        inverse[inner.long()] = torch.arange(
            count, dtype=g.idtype, device=g.device
        )
        nlocal = count

        def discover(candidates):
            nonlocal nlocal
            fresh = _first_occurrences(
                candidates[inverse[candidates.long()] == -1]
            )
            inverse[fresh.long()] = torch.arange(
                nlocal, nlocal + fresh.numel(), dtype=g.idtype, device=g.device
            )
            nlocal += fresh.numel()
            node_batches.append(fresh)
            return fresh

        frontier = inner
        for depth in range(max(1, hops)):
            if not frontier.numel():
                break
            src, dst, eid = incoming.in_edges(frontier, form="all")
            if hops == 0 or depth:
                keep = (
                    labels[src.long()] == pid
                    if not hops
                    else labels[src.long()] != pid
                )
                src, dst, eid = src[keep], dst[keep], eid[keep]
            edge_batches.append((src, dst, eid))
            if hops:
                frontier = discover(src)
        if hops and count:
            src, dst, eid = outgoing.out_edges(inner, form="all")
            keep = labels[dst.long()] != pid
            src, dst, eid = src[keep], dst[keep], eid[keep]
            edge_batches.append((src, dst, eid))
            discover(dst)

        nodes = torch.cat(node_batches)
        src, dst, eid = (torch.cat(items) for items in zip(*edge_batches))
        inner_edge = labels[dst.long()] == pid
        if reshuffle:
            # Match DGL's contiguous local IDs for inner edges followed by
            # outer edges, sorting each group by reshuffled global edge ID.
            order = _sorted_by((~inner_edge).int(), eid)
            src, dst, eid, inner_edge = (
                src[order],
                dst[order],
                eid[order],
                inner_edge[order],
            )
        subg = graph(
            (inverse[src.long()], inverse[dst.long()]),
            num_nodes=nlocal,
            idtype=g.idtype,
            device=g.device,
        )
        subg.ndata[NID] = nodes
        subg.edata[EID] = eid
        subg.ndata["part_id"] = labels[nodes.long()]
        subg.ndata["inner_node"] = (subg.ndata["part_id"] == pid).int()
        subg.edata["inner_edge"] = inner_edge.to(torch.int8)
        if reshuffle:
            subg.ndata["orig_id"] = orig_nids[nodes.long()]
            subg.edata["orig_id"] = orig_eids[eid.long()]
        result[pid] = subg
        inverse[nodes.long()] = -1
    return result, orig_nids, orig_eids
