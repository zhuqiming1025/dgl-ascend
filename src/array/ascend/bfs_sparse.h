#ifndef DGL_ARRAY_ASCEND_BFS_SPARSE_H_
#define DGL_ARRAY_ASCEND_BFS_SPARSE_H_
#include <dgl/array.h>

namespace dgl {
namespace aten {
namespace impl {

inline bool UseSparseBFS(int64_t rows, int64_t edges, int64_t seeds) {
  return rows > INT32_MAX || edges > INT32_MAX || seeds > INT32_MAX ||
         (rows >= 65536 && edges <= rows / 16);
}

Frontiers SparseBFS(const CSRMatrix& csr, IdArray source, bool edges);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif
