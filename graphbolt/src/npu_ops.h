#ifndef GRAPHBOLT_SRC_NPU_OPS_H_
#define GRAPHBOLT_SRC_NPU_OPS_H_

#include <c10/core/StreamGuard.h>
#include <graphbolt/async.h>
#include <graphbolt/fused_sampled_subgraph.h>

namespace graphbolt {
namespace npu {

inline bool OnNPU(const torch::Tensor& t) {
  return t.device().type() == c10::DeviceType::PrivateUse1 &&
         c10::get_privateuse1_backend() == "npu";
}

template <typename F>
inline auto Async(const torch::Tensor& t, F work) {
  c10::impl::VirtualGuardImpl impl(t.device().type());
  auto stream = impl.getStream(t.device());
  return graphbolt::async([stream, work = std::move(work)] {
    c10::StreamGuard guard(stream);
    try {
      auto result = work();
      stream.synchronize();
      return result;
    } catch (...) {
      stream.synchronize();
      throw;
    }
  });
}

torch::Tensor Expand(const torch::Tensor& ptr, c10::optional<int64_t> size);
torch::Tensor EdgeIds(
    const torch::Tensor& ptr, const torch::Tensor& rows,
    const torch::Tensor& starts);
std::tuple<torch::Tensor, std::vector<torch::Tensor>> SliceCSC(
    torch::Tensor ptr, const std::vector<torch::Tensor>& data,
    torch::Tensor nodes, bool edge_ids, c10::optional<int64_t> size);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> Compact(
    torch::Tensor src, torch::Tensor dst, torch::Tensor unique_dst,
    int64_t rank, int64_t world);
using RankResult = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>;
std::vector<RankResult> RankSort(
    const std::vector<torch::Tensor>& nodes, int64_t rank, int64_t world);
using OptionalTensor = c10::optional<torch::Tensor>;
c10::intrusive_ptr<sampling::FusedSampledSubgraph> Sample(
    torch::Tensor ptr, torch::Tensor indices, OptionalTensor seeds,
    const std::vector<int64_t>& fanouts, bool replace, bool layer,
    OptionalTensor types, OptionalTensor weights, OptionalTensor random_seed,
    double contribution, OptionalTensor timestamps = {},
    OptionalTensor window = {}, OptionalTensor node_time = {},
    OptionalTensor edge_time = {});
}  // namespace npu
}  // namespace graphbolt
#endif
