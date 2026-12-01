#ifndef DGL_ARRAY_ASCEND_CSR_ROW_WISE_TOPK_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_ROW_WISE_TOPK_TILING_H_

#include <cstdint>

namespace dgl {
namespace aten {
namespace ascend {

// Counts and per-block offsets occupy separate 32-byte DMA slots.
constexpr uint32_t kTopkBlockWords = 4;
constexpr uint32_t kTopkLocalEntries = 1024;
enum class TopkWeight : uint32_t { Int32, Int64, Float32, Float64 };

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
