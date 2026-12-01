#ifdef DGL_USE_ASCEND
#include "host_memory.h"

#include <acl/acl.h>
#include <dgl/runtime/dlpack_convert.h>
#include <dgl/runtime/registry.h>
#include <dlpack/dlpack.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace dgl {
namespace runtime {
namespace {
struct Span {
  uintptr_t lo, hi;
  bool Contains(Span s) const { return lo <= s.lo && hi >= s.hi; }
  bool Overlaps(Span s) const { return lo < s.hi && s.lo < hi; }
};

Span Interval(void* ptr, size_t size) {
  uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
  CHECK(ptr != nullptr && size <= std::numeric_limits<uintptr_t>::max() - lo);
  return {lo, lo + size};
}

Span Pages(Span range) {
  static const uintptr_t page = sysconf(_SC_PAGESIZE);
  CHECK_LE(range.hi, std::numeric_limits<uintptr_t>::max() - page + 1);
  return {range.lo / page * page, (range.hi + page - 1) / page * page};
}

bool PinnedAllocation(Span requested, Span* allocation) {
  void* p = reinterpret_cast<void*>(requested.lo);
  aclrtPtrAttributes attr{};
  if (aclrtPointerGetAttributes(p, &attr) != ACL_SUCCESS ||
      (attr.location.type != ACL_MEM_LOCATION_TYPE_HOST &&
       attr.location.type != ACL_MEM_LOCATION_TYPE_HOST_NUMA))
    return false;
  void* base = nullptr;
  size_t bytes = 0;
  if (aclrtMemGetAddressRange(p, &base, &bytes) != ACL_SUCCESS) return false;
  *allocation = Interval(base, bytes);
  return allocation->Contains(requested);
}

void* Lookup(Span s) {
  void* first = nullptr;
  void* last = nullptr;
  if (aclrtHostGetDevicePointer(reinterpret_cast<void*>(s.lo), &first, 0) !=
          ACL_SUCCESS ||
      aclrtHostGetDevicePointer(reinterpret_cast<void*>(s.hi - 1), &last, 0) !=
          ACL_SUCCESS ||
      reinterpret_cast<uintptr_t>(last) - reinterpret_cast<uintptr_t>(first) !=
          s.hi - s.lo - 1)
    return nullptr;
  return first;
}

int CurrentDevice() {
  int device = 0;
  if (aclrtGetDevice(&device) != ACL_SUCCESS) {
    device = 0;
    CHECK_EQ(aclrtSetDevice(device), ACL_SUCCESS);
  }
  return device;
}

struct RestoreDevice {
  int device = CurrentDevice();
  ~RestoreDevice() { aclrtSetDevice(device); }
};
struct PinnedRange {
  Span bytes;
  Span registration;
};
struct Mapping {
  Span registration, device_range;
  std::thread::id creator;
};
struct Region {
  Span pages;
  int device;
  bool owned;
  bool allocator_pinned;
};

class HostRegistry {
 public:
  static HostRegistry& Get() {
    static auto* registry = new HostRegistry;
    return *registry;
  }

  void Pin(const void* owner, Span bytes) {
    std::unique_lock<std::mutex> guard(mutex_);
    if (pins_.count(owner)) return;
    // Use the allocator's base for torch_npu's host caching allocator.
    Span registration = Pages(bytes);
    Span block;
    const int device = CurrentDevice();
    if (PinnedAllocation(bytes, &block)) registration = block;
    Ensure(guard, registration, device, false);
    pins_.emplace(owner, PinnedRange{bytes, registration});
  }

  void Unpin(const void* owner) {
    std::unique_lock<std::mutex> guard(mutex_);
    auto it = pins_.find(owner);
    if (it == pins_.end()) return;
    auto area = it->second.registration;
    pins_.erase(it);
    Prune(area);
  }

  bool Pinned(Span bytes) {
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto& pin : pins_)
      if (pin.second.bytes.Contains(bytes)) return true;
    if (DGLMapped(bytes)) return false;
    Span block;
    return PinnedAllocation(bytes, &block) || Lookup(bytes);
  }

  void* Acquire(const void* owner, Span bytes, int device) {
    std::unique_lock<std::mutex> guard(mutex_);
    // CANN allows one device mapping per host range. Acquire all leases for
    // a launch on the same device before a different device can remap them.
    WaitForDevice(guard, device);
    CHECK_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    Span registration = Pages(bytes);
    Span block;
    bool pinned = false;
    for (auto& pin : pins_) {
      if (pin.second.bytes.Contains(bytes)) {
        registration = pin.second.registration;
        pinned = true;
        break;
      }
    }
    CHECK(pinned || !DGLMapped(bytes))
        << "Expected pinned CPU memory for Ascend access.";
    if (!pinned && PinnedAllocation(bytes, &block)) {
      registration = block;
      pinned = true;
    }
    if (!pinned) {
      // Externally owned ACL mappings need no DGL registration.
      CHECK(Lookup(bytes)) << "Expected pinned CPU memory for Ascend access.";
      registration = bytes;
    }
    Ensure(guard, registration, device, true);
    void* result = Lookup(bytes);
    CHECK(result) << "Could not resolve pinned CPU storage on Ascend device "
                  << device;
    leases_.emplace(
        owner, Mapping{
                   registration, Interval(result, bytes.hi - bytes.lo),
                   std::this_thread::get_id()});
    lease_device_ = device;
    return result;
  }

  bool IsMapped(Span device_range, int device) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (device != lease_device_) return false;
    for (const auto& lease : leases_)
      if (lease.second.device_range.Contains(device_range)) return true;
    return false;
  }

  void Release(const void* owner) {
    std::unique_lock<std::mutex> guard(mutex_);
    auto it = leases_.find(owner);
    if (it == leases_.end()) return;
    auto area = it->second.registration;
    leases_.erase(it);
    changed_.notify_all();
    Prune(area);
  }

 private:
  using Guard = std::unique_lock<std::mutex>;
  std::map<const void*, PinnedRange> pins_;
  std::map<const void*, Mapping> leases_;
  std::vector<Region> regions_;
  std::mutex mutex_;
  std::condition_variable changed_;
  int lease_device_ = -1;

  void WaitForDevice(Guard& guard, int device) {
    while (!leases_.empty() && lease_device_ != device) {
      for (const auto& lease : leases_) {
        CHECK(lease.second.creator != std::this_thread::get_id())
            << "Release mapped Ascend views before switching devices on the "
               "same thread.";
      }
      changed_.wait(guard);
    }
  }

  bool DGLMapped(Span s) const {
    for (auto& r : regions_)
      if (r.owned && !r.allocator_pinned && s.Overlaps(r.pages)) return true;
    return false;
  }

  bool InUse(Span s) const {
    for (auto& lease : leases_)
      if (lease.second.registration.Overlaps(s)) return true;
    return false;
  }

  Region Register(Span s, int device) {
    CHECK_EQ(aclrtSetDevice(device), ACL_SUCCESS);
    Span block;
    bool allocator_pinned = PinnedAllocation(s, &block);
    if (Lookup(s)) return {s, device, false, allocator_pinned};
    auto rc = aclrtHostRegisterV2(
        reinterpret_cast<void*>(s.lo), s.hi - s.lo, ACL_HOST_REG_MAPPED);
    CHECK_EQ(rc, ACL_SUCCESS)
        << "Cannot map pinned CPU memory to Ascend device " << device
        << ". An external registration may belong to another device.";
    return {s, device, true, allocator_pinned};
  }

  void Remove(const Region& region) {
    if (region.owned) {
      CHECK_EQ(aclrtSetDevice(region.device), ACL_SUCCESS);
      CHECK_EQ(
          aclrtHostUnregister(reinterpret_cast<void*>(region.pages.lo)),
          ACL_SUCCESS);
    }
  }

  void Replace(Span area, const std::vector<Span>& spans, int device) {
    RestoreDevice restore;
    std::vector<Region> old, added;
    for (const auto& region : regions_)
      if (region.pages.Overlaps(area)) old.push_back(region);
    for (const auto& region : old) Remove(region);
    try {
      for (Span s : spans) added.push_back(Register(s, device));
    } catch (...) {
      for (const auto& r : added) Remove(r);
      for (const auto& r : old)
        if (r.owned) Register(r.pages, r.device);
      throw;
    }
    regions_.erase(
        std::remove_if(
            regions_.begin(), regions_.end(),
            [&](const Region& r) { return r.pages.Overlaps(area); }),
        regions_.end());
    regions_.insert(regions_.end(), added.begin(), added.end());
  }

  void Ensure(Guard& guard, Span request, int device, bool map) {
    for (;;) {
      if (map) WaitForDevice(guard, device);
      Span area = request;
      bool overlaps = false;
      for (auto& r : regions_) {
        if (r.pages.Contains(request) && (!map || r.device == device)) return;
        if (r.pages.Overlaps(request)) {
          overlaps = true;
          area = {std::min(area.lo, r.pages.lo), std::max(area.hi, r.pages.hi)};
        }
      }
      if (overlaps && InUse(area)) {
        for (const auto& lease : leases_) {
          CHECK(
              !lease.second.registration.Overlaps(area) ||
              lease.second.creator != std::this_thread::get_id())
              << "Release mapped Ascend views before expanding their CPU page "
                 "registration.";
        }
        changed_.wait(guard);
        continue;
      }
      Replace(area, {area}, device);
      return;
    }
  }

  // Keep exactly the pages still needed by a pin or an in-flight operation.
  // In particular do not retain a larger malloc allocation after its owner
  // releases it just because a smaller tensor shares a boundary page.
  void Prune(Span removed) {
    auto it = std::find_if(
        regions_.begin(), regions_.end(),
        [&](const Region& r) { return r.pages.Contains(removed); });
    if (it == regions_.end()) return;
    auto area = it->pages;
    if (InUse(area)) return;  // Release of the last lease retries pruning.
    std::vector<Span> spans;
    for (const auto& pin : pins_)
      if (area.Contains(pin.second.registration))
        spans.push_back(pin.second.registration);
    std::sort(
        spans.begin(), spans.end(), [](Span a, Span b) { return a.lo < b.lo; });
    std::vector<Span> merged;
    for (Span s : spans) {
      if (merged.empty() || merged.back().hi <= s.lo)
        merged.push_back(s);
      else
        merged.back().hi = std::max(merged.back().hi, s.hi);
    }
    if (merged.size() == 1 && merged[0].Contains(area)) return;
    Replace(area, merged, it->device);
  }
};

struct Alias {
  NDArray host;
  DLManagedTensor managed{};
  ~Alias() { HostRegistry::Get().Release(this); }
};
}  // namespace

void PinAscendHostStorage(const void* owner, void* host, size_t bytes) {
  if (bytes) HostRegistry::Get().Pin(owner, Interval(host, bytes));
}
void UnpinAscendHostStorage(const void* owner) {
  HostRegistry::Get().Unpin(owner);
}
bool IsAscendHostStoragePinned(void* host, size_t bytes) {
  return bytes && host && HostRegistry::Get().Pinned(Interval(host, bytes));
}

bool IsAscendMappedArray(const NDArray& array) {
  if (!array.defined() || array->ctx.device_type != kDGLAscend ||
      !array.GetSize())
    return false;
  return HostRegistry::Get().IsMapped(
      Interval(
          static_cast<char*>(array->data) + array->byte_offset,
          array.GetSize()),
      array->ctx.device_id);
}

NDArray AscendMappedArray(NDArray host, DGLContext target) {
  if (!host.defined() || host->ctx == target) return host;
  CHECK_EQ(target.device_type, kDGLAscend);
  CHECK_EQ(host->ctx.device_type, kDGLCPU);
  CHECK(host.IsContiguous()) << "Mapped CPU storage must be contiguous";
  auto alias = std::make_unique<Alias>();
  alias->host = host;
  auto& mt = alias->managed;
  mt.manager_ctx = alias.get();
  mt.deleter = [](DLManagedTensor* self) {
    delete static_cast<Alias*>(self->manager_ctx);
  };
  auto& out = mt.dl_tensor;
  const size_t size = host.GetSize();
  if (size) {
    auto* ptr = static_cast<char*>(host->data) + host->byte_offset;
    out.data = HostRegistry::Get().Acquire(
        alias.get(), Interval(ptr, size), target.device_id);
  }
  out.device = {
      static_cast<DLDeviceType>(target.device_type), target.device_id};
  out.dtype = {host->dtype.code, host->dtype.bits, host->dtype.lanes};
  out.ndim = host->ndim;
  out.shape = host->shape;
  out.strides = host->strides;
  auto view = DLPackConvert::FromDLPack(&mt);
  alias.release();
  return view;
}
DGL_REGISTER_GLOBAL("ndarray._CAPI_DGLAscendMappedArray")
    .set_body([](DGLArgs args, DGLRetValue* rv) {
      *rv = AscendMappedArray(args[0], {kDGLAscend, static_cast<int>(args[1])});
    });
}  // namespace runtime
}  // namespace dgl
#endif
