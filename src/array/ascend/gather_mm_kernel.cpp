#include "gather_mm_cube_processor.h"

// Cube kernels for GatherMM and GatherMMScatter.

// ===== Kernel1: GatherMM / GatherMMScatter (B 3D) =====
// AIC: per-group Cube GEMM (A gather @ B slice) -> C_ws (group-sorted, contiguous).
// AIV: returns early (scatter is a separate kernel launch).
extern "C" __global__ __aicore__ void gather_mm_k1(
    GM_ADDR aData,
    GM_ADDR bData,
    GM_ADDR cWsData,
    GM_ADDR seglenData,
    GM_ADDR groupOffsetsData,
    GM_ADDR idxAPermData,
    GM_ADDR idxBGroupData,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint32_t numGroups,
    uint32_t nTile,
    uint32_t kTile)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIV {
        return;
    }

    if ASCEND_IS_AIC {
        GatherMmK1CubeProcessor proc;
        proc.Init(aData, bData, cWsData, seglenData, groupOffsetsData,
                  idxAPermData, idxBGroupData,
                  m, k, n, numGroups, nTile, kTile, &pipe);
        proc.Process();
    }
}

// ===== Kernel2: GatherMMScatter (B 2D, outer product) =====
// AIC: per-group Cube GEMM (A^T @ B) -> C[idxCGroup] direct write (unique writer, non-atomic).
// AIV: returns early.
extern "C" __global__ __aicore__ void gather_mm_k2(
    GM_ADDR aData,
    GM_ADDR bData,
    GM_ADDR cData,
    GM_ADDR seglenData,
    GM_ADDR groupOffsetsData,
    GM_ADDR idxAPermData,
    GM_ADDR idxBPermData,
    GM_ADDR idxCGroupData,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint32_t numGroups,
    uint32_t nTile)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIV {
        return;
    }

    if ASCEND_IS_AIC {
        GatherMmK2CubeProcessor proc;
        proc.Init(aData, bData, cData, seglenData, groupOffsetsData,
                  idxAPermData, idxBPermData, idxCGroupData,
                  m, k, n, numGroups, nTile, &pipe);
        proc.Process();
    }
}
