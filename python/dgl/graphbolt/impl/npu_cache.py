"""Device-resident caches for the GraphBolt sampling and feature pipelines."""

from threading import RLock

import torch


def cache_device(device=None):
    if device is not None:
        device = torch.device(device)
        if device.type == "npu" and device.index is None:
            return torch.device("npu", torch.npu.current_device())
        return device
    if (
        not torch.cuda.is_available()
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    ):
        return torch.device("npu", torch.npu.current_device())
    return torch.device("cuda")


def lookup(sorted_keys, keys):
    if not sorted_keys.numel():
        return torch.zeros_like(keys, dtype=torch.long), torch.zeros_like(
            keys, dtype=torch.bool
        )
    pos = torch.searchsorted(sorted_keys, keys).clamp_max(
        sorted_keys.numel() - 1
    )
    return pos, sorted_keys[pos] == keys


def first_occurrences(keys):
    order = torch.argsort(keys, stable=True)
    ordered = keys[order]
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    return order[first]


class DeviceResult:
    def __init__(self, result, device):
        self.result = result
        self.device = device
        self.event = torch.npu.Event()
        self.event.record(torch.npu.current_stream(device))

    def wait(self):
        self.event.wait(torch.npu.current_stream(self.device))
        result, self.result = self.result, None
        return result


class NpuCache:
    def __init__(self, device):
        self.device = device
        self.lock = RLock()
        self.event = None
        self.keys = torch.empty(0, dtype=torch.long, device=device)

    def begin(self, keys):
        if keys.device != self.device:
            raise ValueError("Cache queries must be on the cache device")
        if self.event is not None:
            self.event.wait(torch.npu.current_stream(self.device))

    def publish(self):
        self.event = torch.npu.Event()
        self.event.record(torch.npu.current_stream(self.device))


class NpuGraphCache(NpuCache):
    def __init__(self, device, capacity, threshold, ptr_dtype, dtypes):
        super().__init__(device)
        self.capacity = capacity
        self.threshold = threshold
        self.ptr_dtype = ptr_dtype
        self.offsets = self.keys
        self.degrees = self.keys
        self.seen = self.keys
        self.counts = self.keys
        self.used = 0
        self.fields = [
            torch.empty(capacity, dtype=d, device=device) for d in dtypes
        ]
        self.publish()

    def query(self, keys):
        with self.lock:
            self.begin(keys)
            pos, hit = lookup(self.keys, keys)
            missing = (~hit).nonzero().flatten()
            miss_keys = keys[missing]
            # The payload is append-only. A concurrent replacement may append
            # rows without invalidating the offsets observed by this query.
            cached = (
                self.offsets[pos[hit]],
                self.degrees[pos[hit]],
                self.fields,
            )
            distinct, freq = torch.unique(
                miss_keys.long(), sorted=True, return_counts=True
            )
            merged = torch.unique(torch.cat((self.seen, distinct)), sorted=True)
            counts = torch.zeros_like(merged)
            counts[torch.searchsorted(merged, self.seen)] = self.counts
            counts[torch.searchsorted(merged, distinct)] += freq
            self.seen, self.counts = merged, counts
            admit = (
                counts[torch.searchsorted(merged, miss_keys.long())]
                >= self.threshold
            )
            self.publish()

        def replace(ptr, fields):
            if len(fields) != len(self.fields):
                raise ValueError(
                    "CSC cache fields differ from the declared schema"
                )
            starts, degrees, snapshot = cached
            lengths = torch.empty_like(keys, dtype=torch.long)
            lengths[hit], lengths[missing] = degrees, ptr.diff().long()
            output_ptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            rows = torch.ops.graphbolt.expand_indptr(
                output_ptr, torch.int64, None, None
            )
            edge_pos = torch.arange(rows.numel(), device=keys.device)
            offsets = torch.empty_like(lengths)
            offsets[hit], offsets[missing] = starts, ptr[:-1].long()
            src = (offsets - output_ptr[:-1])[rows] + edge_pos
            old = hit[rows]
            output = []
            for existing, fetched in zip(snapshot, fields):
                field = fetched.new_empty(rows.numel())
                if existing.numel():
                    field[old] = existing[src[old]]
                field[~old] = fetched[src[~old]]
                output.append(field)
            with self.lock:
                self.begin(keys)
                _, present = lookup(self.keys, miss_keys)
                candidate = (admit & ~present).nonzero().flatten()
                candidate = (
                    candidate[first_occurrences(miss_keys[candidate])]
                    .sort()
                    .values
                )
                degree = ptr.diff()[candidate].long()
                free = self.capacity - self.used
                # An oversize row cannot prevent smaller rows from being admitted.
                fits = degree <= free
                candidate, degree = candidate[fits], degree[fits]
                fits = degree.cumsum(0) <= free
                candidate, degree = candidate[fits], degree[fits]
                if not candidate.numel():
                    self.publish()
                    return output_ptr.to(self.ptr_dtype), output
                new_ptr, extra = torch.ops.graphbolt.index_select_csc_batched(
                    ptr, fields, candidate, False, None
                )
                new_keys = torch.cat((self.keys, miss_keys[candidate].long()))
                order = torch.argsort(new_keys)
                self.keys = new_keys[order]
                self.offsets = torch.cat(
                    (self.offsets, new_ptr[:-1].long() + self.used)
                )[order]
                self.degrees = torch.cat((self.degrees, degree))[order]
                end = self.used + extra[0].numel()
                for dst, src in zip(self.fields, extra):
                    dst[self.used : end].copy_(src)
                self.used = end
                self.publish()
            return output_ptr.to(self.ptr_dtype), output

        return miss_keys, replace


class NpuFeatureCache(NpuCache):
    def __init__(self, shape, dtype, device):
        super().__init__(device)
        self.capacity = shape[0]
        self.rows = torch.empty(shape, dtype=dtype, device=device)
        self.slots = self.keys
        self.age = self.keys
        self.clock = 0
        self.revision = 0
        self.publish()

    def query(self, keys):
        with self.lock:
            self.begin(keys)
            pos, hit = lookup(self.keys, keys)
            output = self.rows.new_empty((keys.numel(), *self.rows.shape[1:]))
            output[hit] = self.rows[self.slots[pos[hit]]]
            age = self.age.clone()
            self.clock += 1
            age[pos[hit]] = self.clock
            self.age = age
            misses = (~hit).nonzero().flatten()
            self.publish()
            return output, misses, keys[misses]

    def query_async(self, keys):
        return DeviceResult(self.query(keys), self.device)

    def replace(self, keys, values, revision=None):
        with self.lock:
            self.begin(keys)
            if revision is None:
                self.revision += 1
            elif revision != self.revision:
                # An update completed after this cache miss was issued.
                return
            if not keys.numel():
                return
            keys = keys.long()
            # Retain the last update when a minibatch supplies a repeated key.
            latest = keys.numel() - 1 - first_occurrences(keys.flip([0]))
            keys, values = keys[latest], values[latest]
            _, keep = lookup(keys, self.keys)
            all_keys = torch.cat((self.keys[~keep], keys))
            old_slots = self.slots[~keep]
            self.clock += 1
            age = torch.cat(
                (self.age[~keep], torch.full_like(keys, self.clock))
            )
            selected = torch.argsort(age, stable=True, descending=True)[
                : self.capacity
            ]
            selected = selected[torch.argsort(all_keys[selected])]
            # Reuse freed slots. Only incoming feature rows move; sorting and
            # eviction operate on keys, slot indices and access times.
            old = selected < old_slots.numel()
            slots = torch.empty_like(selected)
            slots[old] = old_slots[selected[old]]
            available = torch.ones_like(slots, dtype=torch.bool)
            available[slots[old]] = False
            slots[~old] = available.nonzero().flatten()
            self.rows.index_copy_(
                0, slots[~old], values[selected[~old] - old_slots.numel()]
            )
            self.keys, self.slots, self.age = (
                all_keys[selected],
                slots,
                age[selected],
            )
            self.publish()
