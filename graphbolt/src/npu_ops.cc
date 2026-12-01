#include "./npu_ops.h"

#include <cmath>
#include <limits>

#include "./random.h"

namespace graphbolt {
namespace npu {
using torch::Tensor;

Tensor Expand(const Tensor& ptr, c10::optional<int64_t> size) {
  TORCH_CHECK(ptr.dim() == 1 && ptr.numel() > 0);
  const auto count = size ? *size : ptr[-1].item<int64_t>();
  auto positions = torch::arange(count, ptr.options().dtype(torch::kLong));
  return torch::searchsorted(
      ptr.slice(0, 1).to(torch::kLong), positions, false, true);
}

Tensor EdgeIds(const Tensor& ptr, const Tensor& rows, const Tensor& starts) {
  return torch::arange(rows.numel(), rows.options()) +
         (starts.to(torch::kLong) - ptr.slice(0, 0, -1).to(torch::kLong))
             .index_select(0, rows);
}

static Tensor Prefix(const Tensor& lengths, torch::ScalarType type) {
  return torch::cat(
      {torch::zeros({1}, lengths.options().dtype(type)),
       lengths.cumsum(0, type)});
}

std::tuple<Tensor, std::vector<Tensor>> SliceCSC(
    Tensor ptr, const std::vector<Tensor>& data, Tensor nodes, bool edge_ids,
    c10::optional<int64_t> size) {
  TORCH_CHECK(
      OnNPU(ptr) && ptr.device() == nodes.device(),
      "GraphBolt NPU CSC sampling requires indptr and seeds on the same NPU");
  TORCH_CHECK(ptr.dim() == 1 && nodes.dim() == 1);
  auto columns = nodes.to(torch::kLong);
  auto starts = ptr.index_select(0, columns);
  auto ends = ptr.index_select(0, columns + 1);
  auto out = Prefix(ends.to(torch::kLong) - starts, torch::kLong);
  const auto count = out[-1].item<int64_t>();
  TORCH_CHECK(!size || *size == count, "Incorrect CSC slice output_size");
  TORCH_CHECK(
      ptr.scalar_type() == torch::kLong || count <= INT32_MAX,
      "CSC offset overflow");
  auto rows = Expand(out, count);
  auto eids = EdgeIds(out, rows, starts);
  std::vector<Tensor> result;
  for (const auto& tensor : data) {
    TORCH_CHECK(
        tensor.device() == nodes.device(),
        "CSC fields must be on the same NPU");
    result.push_back(tensor.index_select(0, eids));
  }
  if (edge_ids) result.push_back(eids.to(ptr.scalar_type()));
  return {out.to(ptr.scalar_type()), std::move(result)};
}

namespace {
// GraphBolt CUDA assigns owners with curand_init(999961, 0, node_id).
// Philox generates four words per counter. Use integer tensor operations to
// preserve IDs beyond the floating-point mantissa on Ascend.
Tensor RankAssignment(Tensor ids, int64_t rank, int64_t world) {
  constexpr int64_t mask = UINT32_MAX;
  auto lane = ids.bitwise_and(3);
  auto block = torch::floor_divide(ids.to(torch::kLong), 4);
  auto high = [](Tensor x) {
    return torch::floor_divide(x, int64_t{1} << 32).bitwise_and(UINT32_MAX);
  };
  auto x = block.bitwise_and(mask);
  auto y = high(block);
  auto z = torch::zeros_like(x);
  auto w = torch::zeros_like(x);
  uint32_t key0 = 999961, key1 = 0;
  for (int round = 0; round < 10; ++round) {
    auto first = x * int64_t{0xd2511f53};
    auto second = z * int64_t{0xcd9e8d57};
    x = high(second).bitwise_xor(y).bitwise_xor(static_cast<int64_t>(key0));
    z = high(first).bitwise_xor(w).bitwise_xor(static_cast<int64_t>(key1));
    y = second.bitwise_and(mask);
    w = first.bitwise_and(mask);
    key0 += 0x9e3779b9U;
    key1 += 0xbb67ae85U;
  }
  auto owner = torch::where(
      lane == 0, x, torch::where(lane == 1, y, torch::where(lane == 2, z, w)));
  return (owner.remainder(world) - rank).remainder(world);
}
}  // namespace

std::vector<RankResult> RankSort(
    const std::vector<Tensor>& nodes, int64_t rank, int64_t world) {
  TORCH_CHECK(rank >= 0 && rank < world, "Invalid GraphBolt process rank");
  std::vector<RankResult> result;
  for (const auto& n : nodes) {
    TORCH_CHECK(OnNPU(n));
    auto part = RankAssignment(n, rank, world);
    auto order = torch::argsort(part, true, 0);
    auto offsets = torch::searchsorted(
        part.index_select(0, order), torch::arange(world + 1, part.options()));
    auto host_offsets = torch::empty(
        {world + 1},
        torch::TensorOptions().dtype(torch::kLong).pinned_memory(true));
    host_offsets.copy_(offsets);
    result.emplace_back(
        n.index_select(0, order), torch::argsort(order).to(n.scalar_type()),
        host_offsets);
  }
  return result;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> Compact(
    Tensor src, Tensor dst, Tensor unique_dst, int64_t rank, int64_t world) {
  TORCH_CHECK(rank >= 0 && rank < world);
  TORCH_CHECK(
      src.device() == dst.device() && src.device() == unique_dst.device());
  auto ids = torch::cat({unique_dst, src});
  // A stable sort provides the first occurrence of each ID. Sorting those
  // positions restores the destination prefix and the order of new sources.
  auto order = torch::argsort(ids, true, 0);
  auto sorted = ids.index_select(0, order);
  auto first = torch::ones({ids.numel()}, ids.options().dtype(torch::kBool));
  first.slice(0, 1).copy_(sorted.slice(0, 1) != sorted.slice(0, 0, -1));
  auto at = first.nonzero().flatten();
  auto first_pos = order.index_select(0, at);
  auto by_pos = torch::argsort(first_pos);
  auto unique = sorted.index_select(0, at);
  auto remap = torch::argsort(by_pos).to(src.scalar_type());
  auto ordered = unique.index_select(0, by_pos);
  Tensor offsets;
  if (world > 1) {
    Tensor rank_remap;
    std::tie(ordered, rank_remap, offsets) =
        RankSort({ordered}, rank, world).at(0);
    remap = rank_remap.index_select(0, remap);
  } else {
    offsets = torch::tensor({int64_t{0}, unique.numel()}, torch::kLong);
  }
  auto map = [&](Tensor x, bool check) {
    auto idx = torch::searchsorted(unique, x);
    TORCH_CHECK(
        !check || x.numel() == 0 || unique.index_select(0, idx).equal(x),
        "Destination ID missing from unique destination prefix");
    return remap.index_select(0, idx);
  };
  // Offsets are CPU metadata, as in the CUDA implementation.
  return {ordered, map(src, false), map(dst, true), offsets};
}

namespace {
Tensor Hash(Tensor ids, Tensor key, int64_t draw) {
  // Counter-based SplitMix64. Mask each logical right shift since ATen's
  // signed shift is arithmetic. Generate 23-bit open-interval FP32 uniforms.
  auto x = ids + key +
           static_cast<int64_t>((draw + uint64_t{1}) * 0x9e3779b97f4a7c15ULL);
  auto mix = [](Tensor x, int k) {
    return x.bitwise_xor(
        torch::floor_divide(x, int64_t{1} << k).bitwise_and(UINT64_MAX >> k));
  };
  x = mix(x, 30) * static_cast<int64_t>(0xbf58476d1ce4e5b9ULL);
  x = mix(x, 27) * static_cast<int64_t>(0x94d049bb133111ebULL);
  return mix(x, 31);
}

Tensor Uniform(Tensor ids, Tensor key, int64_t draw) {
  return (Hash(ids, key, draw).bitwise_and(0x7fffff).to(torch::kFloat) + 0.5f) /
         8388608.f;
}

// Return at most 'k' positions for each row in ascending score order.
Tensor Best(Tensor rows, Tensor score, int64_t k, int64_t nrows) {
  auto by_score = torch::argsort(score, true, 0);
  auto grouped = by_score.index_select(
      0, torch::argsort(rows.index_select(0, by_score), true, 0));
  auto r = rows.index_select(0, grouped);
  auto starts = torch::searchsorted(r, torch::arange(nrows, rows.options()));
  auto rank = torch::arange(r.numel(), r.options()) - starts.index_select(0, r);
  return grouped.masked_select(rank < k);
}

// Return candidate offsets within their filtered rows. Pack each row into
// its own power-of-two leaf range, ordered by width so every tree is aligned.
// This uses fewer than 2E leaves for E candidates even on a long-tailed graph.
Tensor WeightedDraws(
    Tensor degree, Tensor row_ptr, Tensor rows, Tensor log_w, Tensor draw_rows,
    Tensor counter, Tensor seed) {
  auto bits = (degree - 1).clamp_min(0);
  for (int shift = 1; shift <= 32; shift *= 2) {
    bits = bits.bitwise_or(torch::floor_divide(bits, int64_t{1} << shift));
  }
  auto width = torch::where(degree > 0, bits + 1, 0);
  auto order = torch::argsort(width, 0, true);
  auto packed_ptr = Prefix(width.index_select(0, order), torch::kLong);
  const int64_t widest = packed_ptr[1].item<int64_t>();
  if (widest == 1) return torch::zeros_like(draw_rows);
  auto start = torch::empty_like(degree);
  start.index_copy_(0, order, packed_ptr.slice(0, 0, -1));
  auto leaf_ids = (start - row_ptr.slice(0, 0, -1)).index_select(0, rows) +
                  torch::arange(rows.numel(), rows.options());
  auto leaves = torch::full(
      {packed_ptr[-1].item<int64_t>()}, -std::numeric_limits<float>::infinity(),
      log_w.options());
  leaves.index_copy_(0, leaf_ids, log_w);

  // Pair adjacent leaves bottom-up. A row of width 2^k uses only the
  // first k levels. Higher pairs may straddle rows but are never consulted
  // by those rows. Log sums avoid both overflow and global-prefix subtraction.
  std::vector<Tensor> levels{leaves};
  for (int64_t span = 2; span < widest; span *= 2) {
    const auto& child = levels.back();
    const auto end = child.numel() / 2 * 2;
    levels.push_back(
        torch::logaddexp(child.slice(0, 0, end, 2), child.slice(0, 1, end, 2)));
  }

  auto origin = start.index_select(0, draw_rows);
  auto position = origin;
  auto draw_width = width.index_select(0, draw_rows);
  for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level) {
    const int64_t half = int64_t{1} << level;
    const auto& child = levels[level];
    // Shorter rows skip this level. Clamp their idle lookups at the tail.
    auto left =
        torch::floor_divide(position, half).clamp_max(child.numel() - 2);
    auto left_mass = child.index_select(0, left);
    auto right_mass = child.index_select(0, left + 1);
    auto right_probability = torch::sigmoid(right_mass - left_mass);
    auto right = (draw_width >= 2 * half) &
                 (Uniform(counter, seed, level) < right_probability);
    position = position + right.to(torch::kLong) * half;
  }
  return position - origin;
}

Tensor Pick(
    Tensor positions, Tensor rows, Tensor source, Tensor weights, Tensor key,
    int64_t fanout, bool replace, bool layer, bool uniform, int64_t nrows,
    double contribution) {
  if (fanout < 0 || !positions.numel()) return positions;
  if (!fanout) return positions.slice(0, 0, 0);
  auto local_rows = rows.index_select(0, positions);
  if (replace && !layer) {
    auto ptr = torch::searchsorted(
        local_rows, torch::arange(nrows + 1, rows.options()));
    auto degree = ptr.diff();
    auto lengths = (degree > 0).to(torch::kLong) * fanout;
    auto selected_rows = Expand(Prefix(lengths, torch::kLong), {});
    auto counter = torch::arange(selected_rows.numel(), rows.options());
    auto draw = uniform ? Hash(counter, key[0], 0)
                              .bitwise_and(INT64_MAX)
                              .remainder(degree.index_select(0, selected_rows))
                        : WeightedDraws(
                              degree, ptr, local_rows,
                              weights.index_select(0, positions), selected_rows,
                              counter, key[0]);
    return positions.index_select(0, ptr.index_select(0, selected_rows) + draw);
  }
  auto ids =
      layer ? source.index_select(0, positions).to(torch::kLong) : positions;
  auto w = weights.index_select(0, positions);
  const auto draws = replace ? fanout : 1;
  Tensor winners, scores;
  for (int64_t j = 0; j < draws; ++j) {
    auto u = Uniform(ids, key[0], j);
    if (layer && key.numel() == 2 && contribution > 0) {
      auto second = Uniform(ids, key[1], j);
      if (contribution == 1)
        u = second;
      else {
        const auto angle = contribution * std::acos(-1.) * .5;
        u = (torch::erf(
                 torch::erfinv(2 * u - 1) * std::cos(angle) +
                 torch::erfinv(2 * second - 1) * std::sin(angle)) +
             1) *
            .5;
      }
    }
    u = torch::clamp(u, 0.5 / 8388608., 1. - 0.5 / 8388608.);
    auto score = torch::log(layer ? u : -torch::log(u)) - w;
    auto pool = j ? torch::cat({winners, positions}) : positions;
    auto priority = j ? torch::cat({scores, score}) : score;
    auto best = Best(rows.index_select(0, pool), priority, fanout, nrows);
    winners = pool.index_select(0, best);
    scores = priority.index_select(0, best);
  }
  return winners;
}
}  // namespace

c10::intrusive_ptr<sampling::FusedSampledSubgraph> Sample(
    Tensor ptr, Tensor indices, OptionalTensor seeds,
    const std::vector<int64_t>& fanouts, bool replace, bool layer,
    OptionalTensor types, OptionalTensor weights, OptionalTensor random_seed,
    double contribution, OptionalTensor timestamps, OptionalTensor window,
    OptionalTensor node_time, OptionalTensor edge_time) {
  TORCH_CHECK(!fanouts.empty() && (fanouts.size() == 1 || types.has_value()));
  TORCH_CHECK(ptr.device() == indices.device() && OnNPU(ptr));
  for (const auto& t :
       {seeds, types, weights, timestamps, window, node_time, edge_time})
    TORCH_CHECK(
        !t || t->device() == ptr.device(),
        "GraphBolt sampling tensors must be on the same NPU");
  auto nodes =
      seeds ? *seeds : torch::arange(ptr.numel() - 1, indices.options());
  auto [out, data] = SliceCSC(ptr, {indices}, nodes, true, {});
  auto source = data[0];
  auto eids = data[1];
  auto rows = Expand(out, source.numel());
  auto options = ptr.options().dtype(torch::kLong);
  auto key =
      random_seed
          ? random_seed->to(options).reshape({-1})
          : torch::full(
                {1},
                RandomEngine::ThreadLocal()->RandInt<int64_t>(0, INT64_MAX),
                options);
  TORCH_CHECK(key.numel() == 1 || key.numel() == 2);
  auto w = torch::zeros({rows.numel()}, options.dtype(torch::kFloat));
  auto valid = torch::ones_like(w, torch::kBool);
  if (weights) {
    auto values = weights->index_select(0, eids);
    if (values.scalar_type() == torch::kDouble) {
      // Keep the full exponent range even on NPUs without FP64 arithmetic.
      auto bits = values.contiguous().view(torch::kLong);
      auto exponent =
          torch::floor_divide(bits, int64_t{1} << 52).bitwise_and(2047);
      auto fraction =
          bits.bitwise_and((int64_t{1} << 52) - 1).to(torch::kFloat) *
          (1.f / (int64_t{1} << 52));
      valid = (bits > 0) & (exponent != 2047);
      w = torch::log(torch::where(exponent == 0, fraction, 1 + fraction)) +
          (exponent.clamp_min(1).to(torch::kFloat) - 1023) * std::log(2.);
    } else {
      auto values32 = values.to(torch::kFloat);
      valid = values32 > 0;
      w = torch::log(values32);
    }
  }
  if (timestamps) {
    auto hi = timestamps->index_select(0, rows);
    auto lo = window ? hi - window->index_select(0, rows) : Tensor();
    for (auto entry :
         {std::make_pair(node_time, source), std::make_pair(edge_time, eids)}) {
      if (!entry.first) continue;
      auto t = entry.first->index_select(0, entry.second);
      valid = valid & (t < hi);
      if (window) valid = valid & (t > lo);
    }
  }
  auto etypes = types ? types->index_select(0, eids) : Tensor();
  std::vector<Tensor> selected;
  for (int64_t i = 0; i < static_cast<int64_t>(fanouts.size()); ++i) {
    TORCH_CHECK(fanouts[i] >= -1);
    auto mask = fanouts.size() == 1 ? valid : valid & (etypes == i);
    selected.push_back(Pick(
        mask.nonzero().flatten(), rows, source, w, key, fanouts[i], replace,
        layer, !weights || weights->scalar_type() == torch::kBool,
        nodes.numel(), contribution));
  }
  auto sorted = std::get<0>(torch::cat(selected).sort());
  auto selected_rows = rows.index_select(0, sorted);
  auto boundaries = torch::searchsorted(
      selected_rows, torch::arange(nodes.numel() + 1, options));
  TORCH_CHECK(
      ptr.scalar_type() == torch::kLong || sorted.numel() <= INT32_MAX,
      "CSC offset overflow");
  return c10::make_intrusive<sampling::FusedSampledSubgraph>(
      boundaries.to(ptr.scalar_type()), source.index_select(0, sorted),
      eids.index_select(0, sorted), nodes, torch::nullopt,
      types ? OptionalTensor(etypes.index_select(0, sorted)) : torch::nullopt);
}
}  // namespace npu
}  // namespace graphbolt
