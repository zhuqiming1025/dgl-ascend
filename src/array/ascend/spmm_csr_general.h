#ifndef DGL_ARRAY_ASCEND_SPMM_CSR_GENERAL_H_
#define DGL_ARRAY_ASCEND_SPMM_CSR_GENERAL_H_

#include "../kernel_decl.h"

namespace dgl {
namespace aten {

void SpMMCsrGeneral(
    const std::string& op, const std::string& reduce, const BcastOff& bcast,
    const CSRMatrix& csr, NDArray lhs, NDArray rhs, NDArray out,
    const std::vector<NDArray>& args, bool initialize = true,
    dgl_type_t src_type = 0, dgl_type_t edge_type = 0);

void SDDMMCooGeneral(
    const std::string& op, const BcastOff& bcast, const COOMatrix& coo,
    NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target);

void SDDMMCsrGeneral(
    const std::string& op, const BcastOff& bcast, const CSRMatrix& csr,
    NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target);

}  // namespace aten
}  // namespace dgl
#endif  // DGL_ARRAY_ASCEND_SPMM_CSR_GENERAL_H_
