#ifndef DGL_ARRAY_ASCEND_PINNED_GRAPH_H_
#define DGL_ARRAY_ASCEND_PINNED_GRAPH_H_

#include <dgl/array.h>

#include "../../runtime/ascend/host_memory.h"

namespace dgl {
namespace aten {
namespace ascend {
inline bool HostQuery(NDArray storage, IdArray query) {
  return storage->ctx.device_type == kDGLCPU &&
         query->ctx.device_type == kDGLAscend;
}

inline CSRMatrix MappedCSR(CSRMatrix m, DGLContext ctx) {
  if (m.indptr->ctx == ctx) return m;
  m.indptr = runtime::AscendMappedArray(m.indptr, ctx);
  m.indices = runtime::AscendMappedArray(m.indices, ctx);
  if (CSRHasData(m)) m.data = runtime::AscendMappedArray(m.data, ctx);
  m.is_pinned = false;
  return m;
}

inline COOMatrix MappedCOO(COOMatrix m, DGLContext ctx) {
  if (m.row->ctx == ctx) return m;
  m.row = runtime::AscendMappedArray(m.row, ctx);
  m.col = runtime::AscendMappedArray(m.col, ctx);
  if (COOHasData(m)) m.data = runtime::AscendMappedArray(m.data, ctx);
  m.is_pinned = false;
  return m;
}
}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
