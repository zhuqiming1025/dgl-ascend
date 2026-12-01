#ifndef DGL_ARRAY_ASCEND_BINARY_ELEWISE_TILING_H_
#define DGL_ARRAY_ASCEND_BINARY_ELEWISE_TILING_H_

#include <cstdint>

namespace dgl {
namespace aten {
namespace ascend {

enum class BinaryOp : uint32_t { Add, Sub, Mul, Div, Mod, LT, GT, LE, GE, EQ, NE };
enum class BinaryOperands : uint32_t { Arrays, ScalarLeft, ScalarRight };
constexpr uint32_t kBinaryTile = 1024;

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif  // DGL_ARRAY_ASCEND_BINARY_ELEWISE_TILING_H_
