#ifndef DGL_ARRAY_ASCEND_GRAPH_FORMAT_H_
#define DGL_ARRAY_ASCEND_GRAPH_FORMAT_H_

#include <dgl/array.h>
#include <dgl/base_heterograph.h>

namespace dgl {
namespace aten {
namespace ascend {

// Resolve each relation independently. A graph may expose only outgoing CSR
// or COO even when an operator groups edges by destination.
inline CSRMatrix IncomingCSR(
    const HeteroGraphPtr& graph, dgl_type_t etype, DGLContext ctx) {
  const auto format = graph->SelectFormat(etype, CSC_CODE);
  if (format == SparseFormat::kCSC) return graph->GetCSCMatrix(etype);
  if (format == SparseFormat::kCSR)
    return CSRTranspose(graph->GetCSRMatrix(etype).CopyTo(ctx));
  return COOToCSR(COOTranspose(graph->GetCOOMatrix(etype).CopyTo(ctx)));
}

}  // namespace ascend
}  // namespace aten
}  // namespace dgl
#endif
