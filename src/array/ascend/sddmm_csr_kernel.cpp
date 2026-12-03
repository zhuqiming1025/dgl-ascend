#include "kernel_operator.h"

#define DGL_SDDMM_CSR_DEVICE
#include "sddmm_csr.h"
#undef DGL_SDDMM_CSR_DEVICE

template <typename IdType, uint32_t InputLhsTarget, uint32_t InputRhsTarget, bool UseBroadcast, bool HasEdgeMap>
class SDDMMCsrKernel {
    // InputLhs/InputRhs 对应原始输入；内部 lhs/rhs 将源节点操作数优先放到 lhs 槽。
    // 例如 v+u 内部按 u+v 执行，特征、target 和 offset 必须一起交换。
    static constexpr bool SwapInputsHs = InputRhsTarget == 0 && InputLhsTarget != 0;
    static constexpr uint32_t LhsTarget = SwapInputsHs ? InputRhsTarget : InputLhsTarget;
    static constexpr uint32_t RhsTarget = SwapInputsHs ? InputLhsTarget : InputRhsTarget;
    static constexpr bool HasSourceOperand = LhsTarget == 0;
    static constexpr bool BothOperandsUseSource = LhsTarget == 0 && RhsTarget == 0;
    static constexpr bool HasDestinationOperand = InputLhsTarget == 2 || InputRhsTarget == 2;
    static constexpr uint32_t MaxSourceRowsPerTile = CacheSourceRows;
    static constexpr uint32_t BufferCount = BufferNum;
    static constexpr uint32_t IndptrCacheEntryCount = CacheIndptr;

    struct InputFeatureTileInfo {
        uint64_t begin;       // 一条输入行内的起始元素下标。
        uint32_t count;       // 该 tile 引用的输入区间长度，含区间内的空隙。
        uint32_t rowStride;   // UB 中相邻输入行的间距，单位为元素。
        bool isIdentity;      // 当前特征块可直接连续搬运。
    };

public:
    __aicore__ inline void Run(AscendC::TPipe &pipe, GM_ADDR indptr, GM_ADDR indices, GM_ADDR inputLhs, GM_ADDR inputRhs, GM_ADDR edgeMap, GM_ADDR inputLhsOffset, GM_ADDR inputRhsOffset, GM_ADDR out, const SDDMMCsrTilingData &tiling)
    {
        numRows_ = tiling.numRows;
        edgeBegin_ = tiling.numEdges * AscendC::GetBlockIdx() / tiling.blockNum;
        edgeEnd_ = tiling.numEdges * (AscendC::GetBlockIdx() + 1) / tiling.blockNum;
        if (edgeBegin_ >= edgeEnd_ || tiling.numEdges == 0) return;

        operation_ = static_cast<SDDMMCsrOp>(tiling.operation);
        reduceSize_ = tiling.reduceSize;
        tileEdges_ = tiling.tileEdges;
        tileFeatureSize_ = tiling.featureTileSize;
        outFeatureSize_ = tiling.outFeatureSize;
        lhsFeatureSize_ = SwapInputsHs ? tiling.rhsFeatureSize : tiling.lhsFeatureSize;
        rhsFeatureSize_ = SwapInputsHs ? tiling.lhsFeatureSize : tiling.rhsFeatureSize;
        indexCacheEdges_ = tiling.indexCacheEdges;
        gatherFeatureCapacity_ = tiling.gatherFeatureSize;  // Gather 临时缓冲区单行可以容纳的特征元素
        lhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(SwapInputsHs ? inputRhs : inputLhs));
        rhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(SwapInputsHs ? inputLhs : inputRhs));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
        outGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const bool hasLhsOffset = SwapInputsHs ? tiling.hasRhsOffset : tiling.hasLhsOffset;
        const bool hasRhsOffset = SwapInputsHs ? tiling.hasLhsOffset : tiling.hasRhsOffset;

        lhsTileElements_ = (HasSourceOperand ? MaxSourceRowsPerTile : tileEdges_) * tileFeatureSize_;
        rhsTileElements_ = (tileEdges_ + (BothOperandsUseSource ? MaxSourceRowsPerTile : 0)) * tileFeatureSize_;
        pipe.InitBuffer(lhsBuf_, BufferCount * lhsTileElements_ * sizeof(float) + 32);
        pipe.InitBuffer(rhsBuf_, BufferCount * rhsTileElements_ * sizeof(float));
        lhsLocal_ = lhsBuf_.Get<float>();
        rhsLocal_ = rhsBuf_.Get<float>();
        if constexpr (HasSourceOperand) {
            indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(indptr));
            pipe.InitBuffer(indptrBuf_, IndptrCacheEntryCount * sizeof(IdType));
            indptrLocal_ = indptrBuf_.Get<IdType>();
        }
        if constexpr (HasDestinationOperand) {
            indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(indices));
            pipe.InitBuffer(indicesBuf_, Align32(indexCacheEdges_ * sizeof(IdType)));
            indicesLocal_ = indicesBuf_.Get<IdType>();
        }
        if constexpr (HasEdgeMap) {
            edgeMapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(edgeMap));
            pipe.InitBuffer(edgeMapBuf_, Align32(indexCacheEdges_ * sizeof(IdType)));
            edgeMapLocal_ = edgeMapBuf_.Get<IdType>();
        }
        if constexpr (UseBroadcast) {
            const uint32_t tempRowCount = HasSourceOperand && MaxSourceRowsPerTile > tileEdges_ ? MaxSourceRowsPerTile : tileEdges_;
            pipe.InitBuffer(broadcastTempBuf_, tempRowCount * AlignedFeature(gatherFeatureCapacity_) * sizeof(float));
            if (hasLhsOffset) lhsOffsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(SwapInputsHs ? inputRhsOffset : inputLhsOffset));
            pipe.InitBuffer(lhsOffsetBuf_, tileFeatureSize_ * sizeof(int64_t));
            if (hasRhsOffset) rhsOffsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(SwapInputsHs ? inputLhsOffset : inputRhsOffset));
            pipe.InitBuffer(rhsOffsetBuf_, tileFeatureSize_ * sizeof(int64_t));
        }

        if (IsDot()) {
            dotOutElementsPerTile_ = tileEdges_ * AlignedFeature((tileFeatureSize_ - 1) / reduceSize_ + 2);
            pipe.InitBuffer(dotOutBuf_, BufferCount * dotOutElementsPerTile_ * sizeof(float));
            const uint64_t elementsPerBlock = BlockBytes / sizeof(float);
            const uint64_t partialCount = (tileFeatureSize_ + elementsPerBlock - 1) / elementsPerBlock;
            const uint64_t partialBytes = partialCount * sizeof(float);
            const uint32_t tempRowBytes = (partialBytes + BlockBytes - 1) / BlockBytes * BlockBytes;
            pipe.InitBuffer(dotTempBuf_, tileEdges_ * tempRowBytes);
        }

        InitEvents(pipe);

        // 查找起始边对应的源节点行号
        uint64_t initialSourceRow = 0;
        if constexpr (HasSourceOperand) {
            uint64_t low = 0, high = numRows_;
            while (low < high) {
                const uint64_t mid = (low + high + 1) / 2;
                if (static_cast<uint64_t>(indptrGm_.GetValue(mid)) <= edgeBegin_) low = mid;
                else high = mid - 1;
            }
            initialSourceRow = low;
        }

        // 首先对特征进行划分
        for (uint64_t featureIndex = 0; featureIndex < outFeatureSize_; featureIndex += tileFeatureSize_) {
            featureBegin_ = static_cast<uint32_t>(featureIndex);
            // 对特征划分后一行有 featureCount_ 个元素
            featureCount_ = outFeatureSize_ - featureBegin_ < tileFeatureSize_ ? outFeatureSize_ - featureBegin_ : tileFeatureSize_;
            // 特征块在本 Tile 中的跨度，单位为元素
            localFeatureStride_ = featureCount_ == tileFeatureSize_ ? tileFeatureSize_ : tiling.tailFeatureStride;
            if (IsDot()) PrepareDotTile();
            const auto lhsReadInfo = PrepareFeatureReadInfo(hasLhsOffset, lhsFeatureSize_, lhsOffsetsGm_, lhsOffsetBuf_);
            const auto rhsReadInfo = PrepareFeatureReadInfo(hasRhsOffset, rhsFeatureSize_, rhsOffsetsGm_, rhsOffsetBuf_);
            // 无广播的源节点路径中，每个特征块只设置一次向量 mask，尾块也按实际宽度设置。
            if constexpr (HasSourceOperand && !UseBroadcast) {
                AscendC::SetMaskNorm();
                AscendC::SetVectorMask<float>(static_cast<int32_t>(featureCount_ < 64 ? featureCount_ : 64));
            }
            for (uint32_t bufferIndex = 0; bufferIndex < BufferCount; ++bufferIndex) SetForBuffer(bufferIndex);
            uint64_t sourceRow = initialSourceRow;
            uint32_t tileIndex = 0;
            // 对边进行遍历
            for (uint64_t csrEdge = edgeBegin_; csrEdge < edgeEnd_; ++tileIndex) {
                CopyIndices(csrEdge);
                // tileEdgeCount 不能超过当前核处理的边界
                uint32_t tileEdgeCount = static_cast<uint32_t>(Min(edgeEnd_ - csrEdge, tileEdges_));  
                // tileEdgeCount 不能超过搬运边的边界
                if constexpr (HasDestinationOperand || HasEdgeMap) tileEdgeCount = static_cast<uint32_t>(Min(tileEdgeCount, edgeCacheEnd_ - csrEdge));  
                uint64_t tileSourceRowBegin = sourceRow;
                uint32_t sourceRowCount = 0;
                // 统计每个源节点要计算多少条边
                uint32_t sourceSegmentEnds[MaxSourceRowsPerTile];
                if constexpr (HasSourceOperand) {
                    // 获得 indptr[u+1]
                    while (GetSourceRowEdgeEnd(tileSourceRowBegin) <= csrEdge) ++tileSourceRowBegin;
                    const uint64_t tileSourceRowEnd = Min(numRows_ - 1, tileSourceRowBegin + MaxSourceRowsPerTile - 1);
                    tileEdgeCount = static_cast<uint32_t>(Min(tileEdgeCount, GetSourceRowEdgeEnd(tileSourceRowEnd) - csrEdge));
                    uint64_t rowEnd;
                    do {
                        rowEnd = GetSourceRowEdgeEnd(tileSourceRowBegin + sourceRowCount);
                        sourceSegmentEnds[sourceRowCount++] = static_cast<uint32_t>(Min(rowEnd, csrEdge + tileEdgeCount) - csrEdge);
                    } while (rowEnd < csrEdge + tileEdgeCount);
                    sourceRow = tileSourceRowBegin + sourceRowCount - 1 + (rowEnd == csrEdge + tileEdgeCount ? 1 : 0);
                }
                const uint32_t bufferSlot = tileIndex % BufferCount;
                WaitForBuffer(bufferSlot);
                auto lhsTile = lhsLocal_[bufferSlot * lhsTileElements_];
                auto rhsTile = rhsLocal_[bufferSlot * rhsTileElements_];
                const uint32_t outputLocalOffset = BothOperandsUseSource ? MaxSourceRowsPerTile * localFeatureStride_ : 0;
                if (!IsCopy()) CopyOperand<LhsTarget>(lhsTile, lhsGm_, lhsFeatureSize_, lhsOffsetBuf_, lhsReadInfo, csrEdge, tileEdgeCount, tileSourceRowBegin, sourceRowCount);
                CopyOperand<RhsTarget>(rhsTile, rhsGm_, rhsFeatureSize_, rhsOffsetBuf_, rhsReadInfo, csrEdge, tileEdgeCount, tileSourceRowBegin, sourceRowCount);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[bufferSlot]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[bufferSlot]);
                if constexpr (UseBroadcast) {
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarToVectorInputsEvent_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarToVectorInputsEvent_);
                }
                // 输出会直接放在 rhsTile 里面
                auto outTile = rhsTile[outputLocalOffset];
                if constexpr (HasSourceOperand) {
                    uint32_t segmentBegin = 0;
                    // 依次对每个源节点进行计算
                    for (uint32_t sourceRowIndex = 0; sourceRowIndex < sourceRowCount; ++sourceRowIndex) {
                        const uint32_t segmentEnd = sourceSegmentEnds[sourceRowIndex];
                        if (segmentEnd != segmentBegin) {
                            auto lhsSegment = lhsTile[sourceRowIndex * localFeatureStride_];
                            auto rhsSegment = rhsTile[BothOperandsUseSource ? sourceRowIndex * localFeatureStride_ : segmentBegin * localFeatureStride_];
                            ComputeTile(outTile[segmentBegin * localFeatureStride_], lhsSegment, rhsSegment, segmentEnd - segmentBegin);
                        }
                        segmentBegin = segmentEnd;
                    }
                } else {
                    ComputeTile(outTile, lhsTile, rhsTile, tileEdgeCount);
                }
                auto resultTile = outTile;
                if (IsDot()) {
                    resultTile = dotOutBuf_.Get<float>()[bufferSlot * dotOutElementsPerTile_];
                    ReduceDot(resultTile, outTile, csrEdge, tileEdgeCount);
                }
                if (IsDot() && (dotReduction_ == DotReduction::Scalar || firstDotOffset_ != 0)) {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[bufferSlot]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[bufferSlot]);
                }
                if (IsDot()) CopyOutDot(resultTile, csrEdge, tileEdgeCount);
                else CopyOut(resultTile, csrEdge, tileEdgeCount);
                SetForBuffer(bufferSlot);
                csrEdge += tileEdgeCount;
            }
            for (uint32_t bufferIndex = 0; bufferIndex < BufferCount; ++bufferIndex)
                WaitForBuffer(bufferIndex);
            if (IsDot() && featureIndex + tileFeatureSize_ < outFeatureSize_) {
                // A reduction spanning two feature tiles reads its previous partial.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(dotMte3ToScalarEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(dotMte3ToScalarEvent_);
            }
            if constexpr (!UseBroadcast) {
                if (featureIndex + tileFeatureSize_ < outFeatureSize_) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarFeatureDrainEvent_);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarFeatureDrainEvent_);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        ReleaseEvents(pipe);
    }

private:
    __aicore__ inline uint32_t Align32(uint32_t byteCount) const { return (byteCount + 31U) & ~31U; }
    __aicore__ inline uint32_t AlignedFeature(uint32_t featureCount) const {
        return Align32(featureCount * sizeof(float)) / sizeof(float);
    }
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const { return lhs < rhs ? lhs : rhs; }
    __aicore__ inline void InitEvents(AscendC::TPipe &pipe) {
        if (IsDot()) {
            dotMte3ToScalarEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE3_S>());
            dotMte2ToScalarEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
            dotVectorToScalarEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());
            dotScalarToMte3Event_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_MTE3>());
        }
        for (uint32_t slot = 0; slot < BufferCount; ++slot) {
            mte2ToVectorEvents_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
            vectorToMte3Events_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE3>());
            mte3ToScalarEvents_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE3_S>());
        }
        if constexpr (HasSourceOperand || HasDestinationOperand || HasEdgeMap) {
            mte2ToScalarMetadataEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
        }
        if constexpr (UseBroadcast) {
            mte2ToScalarOffsetsEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
            scalarToVectorOffsetsEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_V>());
            scalarToVectorInputsEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_V>());
            mte2ToVectorBroadcastEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
            vectorToMte2BroadcastEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
        }
        if constexpr (!UseBroadcast) {
            mte2ToScalarFeatureDrainEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
        }
    }
    __aicore__ inline void ReleaseEvents(AscendC::TPipe &pipe) {
        if (IsDot()) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(dotMte3ToScalarEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(dotMte2ToScalarEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
        }
        for (uint32_t slot = 0; slot < BufferCount; ++slot) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[slot]);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[slot]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
        }
        if constexpr (HasSourceOperand || HasDestinationOperand || HasEdgeMap) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
        }
        if constexpr (UseBroadcast) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::S_V>(scalarToVectorInputsEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
        }
        if constexpr (!UseBroadcast) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(mte2ToScalarFeatureDrainEvent_);
        }
    }
    __aicore__ inline void WaitForBuffer(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
    }
    // MTE3 写回完成后允许该槽被后续输入搬运覆盖，与 WaitForBuffer 配对。
    __aicore__ inline void SetForBuffer(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
    }
    __aicore__ inline void CopyIndices(uint64_t csrEdge) {
        if constexpr (HasDestinationOperand || HasEdgeMap) {
            if (csrEdge < indicesCacheBegin_ || csrEdge >= edgeCacheEnd_) {
                indicesCacheBegin_ = csrEdge;
                edgeCacheEnd_ = Min(edgeEnd_, csrEdge + indexCacheEdges_);
                const AscendC::DataCopyExtParams copyParams = {1, static_cast<uint32_t>((edgeCacheEnd_ - csrEdge) * sizeof(IdType)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<IdType> padParams = {false, 0, 0, 0};
                if constexpr (HasDestinationOperand) AscendC::DataCopyPad(indicesLocal_, indicesGm_[csrEdge], copyParams, padParams);
                if constexpr (HasEdgeMap) AscendC::DataCopyPad(edgeMapLocal_, edgeMapGm_[csrEdge], copyParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
            }
        }
    }
    // 对于源节点行 u 的边范围，返回 indptr[u+1]
    __aicore__ inline uint64_t GetSourceRowEdgeEnd(uint64_t sourceRow) {
        const uint64_t indptrIndex = sourceRow + 1;
        if (indptrIndex < indptrCacheBegin_ || indptrIndex >= indptrCacheEnd_) {
            indptrCacheBegin_ = indptrIndex / IndptrCacheEntryCount * IndptrCacheEntryCount;
            indptrCacheEnd_ = Min(numRows_ + 1, indptrCacheBegin_ + IndptrCacheEntryCount);
            const AscendC::DataCopyExtParams copyParams = {1, static_cast<uint32_t>((indptrCacheEnd_ - indptrCacheBegin_) * sizeof(IdType)), 0, 0, 0};
            AscendC::DataCopyPad(indptrLocal_, indptrGm_[indptrCacheBegin_], copyParams, AscendC::DataCopyPadExtParams<IdType>{false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
        }
        return static_cast<uint64_t>(indptrLocal_.GetValue(indptrIndex - indptrCacheBegin_));
    }
    template <uint32_t Target>
    // 返回特征向量所对应的行号
    __aicore__ inline uint64_t GetFeatureRow(uint64_t csrEdge, uint32_t rowIndex, uint64_t tileSourceRowBegin) {
        if constexpr (Target == 0) {
            return tileSourceRowBegin + rowIndex;
        } else if constexpr (Target == 1) {
            if constexpr (HasEdgeMap) {
                return static_cast<uint64_t>(edgeMapLocal_.GetValue(csrEdge - indicesCacheBegin_ + rowIndex));
            } else {
                return csrEdge + rowIndex;
            }
        } else {
            return static_cast<uint64_t>(indicesLocal_.GetValue(csrEdge - indicesCacheBegin_ + rowIndex));
        }
    }
    __aicore__ inline void CopyFeatureRow(const AscendC::LocalTensor<float> &localData,
                                 const AscendC::GlobalTensor<float> &globalData, uint64_t globalElementOffset, uint32_t featureCount, uint32_t localRowStride) {
        const uint32_t paddingElements = localRowStride - featureCount;
        AscendC::DataCopyPad(localData, globalData[globalElementOffset], AscendC::DataCopyExtParams{1, featureCount * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<float>{paddingElements != 0, 0, static_cast<uint8_t>(paddingElements), 0});
    }
    // 将所选实体行的连续特征区间搬入 UB。
    template <uint32_t Target>
    __aicore__ inline void CopyInputRows(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint32_t inputFeatureSize, uint64_t start, uint32_t featureCount, uint32_t localRowStride, uint64_t csrEdge, uint32_t rowCount, uint64_t tileSourceRowBegin) {
        if constexpr (Target == 0 || (Target == 1 && !HasEdgeMap)) {
            const uint64_t row = Target == 0 ? tileSourceRowBegin : csrEdge;
            const uint32_t rowBytes = featureCount * sizeof(float);
            const uint32_t rowGapBytes = (inputFeatureSize - featureCount) * sizeof(float);
            const uint8_t rightPadding = static_cast<uint8_t>(localRowStride - featureCount);
            const bool contiguousRows = rowGapBytes == 0 && rightPadding == 0;
            const uint16_t blockCount = contiguousRows ? 1 : static_cast<uint16_t>(rowCount);
            const uint32_t blockBytes = contiguousRows ? rowCount * rowBytes : rowBytes;
            AscendC::DataCopyPad(localData, globalData[row * inputFeatureSize + start], AscendC::DataCopyExtParams{blockCount, blockBytes, rowGapBytes, 0, 0}, AscendC::DataCopyPadExtParams<float>{rightPadding != 0, 0, rightPadding, 0});
            return;
        }
        uint32_t rowIndex = 0;
        for (; rowIndex + 4 <= rowCount; rowIndex += 4) {
            const uint64_t row0 = GetFeatureRow<Target>(csrEdge, rowIndex, tileSourceRowBegin);
            CopyFeatureRow(localData[rowIndex * localRowStride], globalData, row0 * inputFeatureSize + start, featureCount, localRowStride);
            const uint64_t row1 = GetFeatureRow<Target>(csrEdge, rowIndex + 1, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 1) * localRowStride], globalData, row1 * inputFeatureSize + start, featureCount, localRowStride);
            const uint64_t row2 = GetFeatureRow<Target>(csrEdge, rowIndex + 2, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 2) * localRowStride], globalData, row2 * inputFeatureSize + start, featureCount, localRowStride);
            const uint64_t row3 = GetFeatureRow<Target>(csrEdge, rowIndex + 3, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 3) * localRowStride], globalData, row3 * inputFeatureSize + start, featureCount, localRowStride);
        }
        for (; rowIndex < rowCount; ++rowIndex) {
            const uint64_t row = GetFeatureRow<Target>(csrEdge, rowIndex, tileSourceRowBegin);
            CopyFeatureRow(localData[rowIndex * localRowStride], globalData, row * inputFeatureSize + start, featureCount, localRowStride);
        }
    }

    // 普通算子的 offset 按元素给出；dot 按规约组给出，需要在 UB 中展开。
    __aicore__ inline void CopyOffsets(const AscendC::GlobalTensor<int64_t> &offsets, const AscendC::LocalTensor<int64_t> &elements) {
        uint32_t begin = featureBegin_;
        uint32_t count = featureCount_;
        uint32_t firstInGroup = 0;
        if (reduceSize_ > 1) {
            begin = featureBegin_ / reduceSize_;
            firstInGroup = featureBegin_ % reduceSize_;
            count = (static_cast<uint64_t>(firstInGroup) + featureCount_ - 1) / reduceSize_ + 1;
        }
        AscendC::DataCopyPad(elements, offsets[begin], AscendC::DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0}, AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);

        if (reduceSize_ == 1) return;
        // 将组 offset 转换为元素 offset
        for (uint32_t i = featureCount_; i > 0; --i) {
            const uint64_t pos = static_cast<uint64_t>(firstInGroup) + i - 1;
            const int64_t group = elements.GetValue(pos / reduceSize_);
            elements.SetValue(i - 1, group * reduceSize_ + pos % reduceSize_);
        }
    }

    __aicore__ inline InputFeatureTileInfo PrepareFeatureReadInfo(bool hasOffset, uint32_t inputFeatureSize, const AscendC::GlobalTensor<int64_t> &offsets, AscendC::TBuf<AscendC::TPosition::VECCALC> &offsetBuf) {
        const InputFeatureTileInfo info{featureBegin_, featureCount_, localFeatureStride_, true};
        if constexpr (!UseBroadcast) return info;
        if (!hasOffset && inputFeatureSize == outFeatureSize_) return info;

        auto elements = offsetBuf.Get<int64_t>();
        if (hasOffset) {
            CopyOffsets(offsets, elements);
        } else {
            for (uint32_t i = 0; i < featureCount_; ++i) elements.SetValue(i, 0);
        }
        int64_t offsetMin = elements.GetValue(0);
        int64_t offsetMax = offsetMin;
        bool isIdentity = inputFeatureSize == outFeatureSize_ && offsetMin == featureBegin_;
        for (uint32_t i = 1; i < featureCount_; ++i) {
            const int64_t index = elements.GetValue(i);
            if (index < offsetMin) offsetMin = index;
            if (index > offsetMax) offsetMax = index;
            if (index != static_cast<int64_t>(featureBegin_) + i) isIdentity = false;
        }
        if (isIdentity) return info;
        InputFeatureTileInfo slice{static_cast<uint64_t>(offsetMin), static_cast<uint32_t>(offsetMax - offsetMin + 1), 0, false};
        // 放不下时保留原始元素下标，CopyOperand 会按下标直接从 GM 取值。
        if (slice.count > gatherFeatureCapacity_) return slice;

        slice.rowStride = AlignedFeature(slice.count);
        // Gather 以搬入 UB 的区间起点为基址。正序写回 32 位字节偏移。
        auto byteOffsets = offsetBuf.Get<uint32_t>();
        for (uint32_t i = 0; i < featureCount_; ++i) {
            byteOffsets.SetValue(i, static_cast<uint32_t>((elements.GetValue(i) - offsetMin) * sizeof(float)));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);
        return slice;
    }

    template <uint32_t Target>
    __aicore__ inline void CopyOperand(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint32_t inputFeatureSize, AscendC::TBuf<AscendC::TPosition::VECCALC> &offsetBuf, const InputFeatureTileInfo &slice, uint64_t csrEdge, uint32_t edgeCount, uint64_t tileSourceRowBegin, uint32_t sourceRowCount) {
        const uint32_t rowCount = Target == 0 ? sourceRowCount : edgeCount;
        if constexpr (UseBroadcast) {
            // 广播时搬运操作数
            if (!slice.isIdentity) {
                if (slice.count > gatherFeatureCapacity_) {
                    auto offsets = offsetBuf.Get<int64_t>();
                    // 该 Tile 所涉及的源特征值跨度比较大，超出临时广播可以容纳的元素数量，需要结合 GetValue 和 SetValue 来赋值
                    for (uint32_t i = 0; i < rowCount; ++i) {
                        const uint64_t row = GetFeatureRow<Target>(csrEdge, i, tileSourceRowBegin);
                        for (uint32_t featureIndex = 0; featureIndex < featureCount_; ++featureIndex) 
                            localData.SetValue(i * localFeatureStride_ + featureIndex, globalData.GetValue(row * inputFeatureSize + static_cast<uint64_t>(offsets.GetValue(featureIndex))));
                    }
                    // 将补齐元素置零
                    for (uint32_t i = 0; i < rowCount; ++i)
                        for (uint32_t featureIndex = featureCount_; featureIndex < localFeatureStride_; ++featureIndex) localData.SetValue(i * localFeatureStride_ + featureIndex, 0);
                    return;
                }
                auto temp = broadcastTempBuf_.Get<float>();
                CopyInputRows<Target>(temp, globalData, inputFeatureSize, slice.begin, slice.count, slice.rowStride, csrEdge, rowCount, tileSourceRowBegin);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
                if (featureCount_ != localFeatureStride_) {
                    AscendC::Duplicate(localData, 0.0F, rowCount * localFeatureStride_);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                auto byteOffsets = offsetBuf.Get<uint32_t>();
                for (uint32_t i = 0; i < rowCount; ++i) {
                    AscendC::Gather(localData[i * localFeatureStride_], temp[i * slice.rowStride], byteOffsets, 0, featureCount_);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
                return;
            }
        }
        CopyInputRows<Target>(localData, globalData, inputFeatureSize, slice.begin, slice.count, slice.rowStride, csrEdge, rowCount, tileSourceRowBegin);
    }

    __aicore__ inline bool IsCopy() const {
        return operation_ == SDDMMCsrOp::CopyLhs || operation_ == SDDMMCsrOp::CopyRhs;
    }
    __aicore__ inline bool IsDot() const {
        return operation_ == SDDMMCsrOp::Dot;
    }
    __aicore__ inline void ComputeVector(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t count) {
        const auto left = SwapInputsHs ? rhs : lhs;
        const auto right = SwapInputsHs ? lhs : rhs;
        switch (operation_) {
            case SDDMMCsrOp::Sub: AscendC::Sub(out, left, right, count); break;
            case SDDMMCsrOp::Mul:
            case SDDMMCsrOp::Dot: AscendC::Mul(out, left, right, count); break;
            case SDDMMCsrOp::Div: AscendC::Div(out, left, right, count); break;
            default: AscendC::Add(out, left, right, count); break;
        }
    }
    __aicore__ inline void ComputeVector(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t mask, uint8_t repeats, AscendC::BinaryRepeatParams params) {
        const auto left = SwapInputsHs ? rhs : lhs;
        const auto right = SwapInputsHs ? lhs : rhs;
        if constexpr (SwapInputsHs) {
            const uint8_t saved = params.src0RepStride;
            params.src0RepStride = params.src1RepStride;
            params.src1RepStride = saved;
        }
        switch (operation_) {
            case SDDMMCsrOp::Sub: AscendC::Sub<float, false>(out, left, right, mask, repeats, params); break;
            case SDDMMCsrOp::Mul:
            case SDDMMCsrOp::Dot: AscendC::Mul<float, false>(out, left, right, mask, repeats, params); break;
            case SDDMMCsrOp::Div: AscendC::Div<float, false>(out, left, right, mask, repeats, params); break;
            default: AscendC::Add<float, false>(out, left, right, mask, repeats, params); break;
        }
    }
    __aicore__ inline void ComputeTile(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t edgeCount) {
        if (IsCopy()) {
            if constexpr (BothOperandsUseSource) {
                for (uint32_t i = 0; i < edgeCount; ++i) {
                    AscendC::DataCopy(out[i * localFeatureStride_], rhs, localFeatureStride_);
                }
            }
            return;
        }
        if constexpr (!HasSourceOperand) {
            ComputeVector(out, lhs, rhs, edgeCount * localFeatureStride_);
            return;
        }
        // 有源节点时，需要设置 repeat
        if (localFeatureStride_ / 8 < 256) {
            const uint8_t strideBlocks = static_cast<uint8_t>(localFeatureStride_ / 8);
            const AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, strideBlocks, 0, static_cast<uint8_t>(BothOperandsUseSource ? 0 : strideBlocks)};
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<float>(static_cast<int32_t>(featureCount_ < 64 ? featureCount_ : 64));
            const uint32_t fullVectorFeatures = featureCount_ / 64 * 64;
            for (uint32_t featureIndex = 0; featureIndex < fullVectorFeatures; featureIndex += 64) {
                ComputeVector(out[featureIndex], lhs[featureIndex], rhs[featureIndex], 64, static_cast<uint8_t>(edgeCount), repeatParams);
            }
            const uint32_t tailFeatures = featureCount_ - fullVectorFeatures;
            if (tailFeatures != 0) {
                if (fullVectorFeatures != 0) AscendC::SetVectorMask<float>(static_cast<int32_t>(tailFeatures));
                ComputeVector(out[fullVectorFeatures], lhs[fullVectorFeatures], rhs[fullVectorFeatures], tailFeatures, static_cast<uint8_t>(edgeCount), repeatParams);
                if (fullVectorFeatures != 0) AscendC::SetVectorMask<float>(64);
            }
            return;
        }
        for (uint32_t i = 0; i < edgeCount; ++i) {
            ComputeVector(out[i * localFeatureStride_], lhs, rhs[BothOperandsUseSource ? 0 : i * localFeatureStride_], featureCount_);
        }
    }
    __aicore__ inline uint64_t GetOutputEdge(uint64_t csrEdge, uint32_t row) const {
        if constexpr (HasEdgeMap) return static_cast<uint64_t>(edgeMapLocal_.GetValue(csrEdge - indicesCacheBegin_ + row));
        return csrEdge + row;
    }
    static constexpr uint32_t FloatsPerBlock = BlockBytes / sizeof(float);
    static constexpr uint32_t FloatsPerRepeat = 64;
    enum class DotReduction { Scalar, Strided, Packed };

    __aicore__ inline void PrepareDotTile() {
        firstDotOffset_ = featureBegin_ % reduceSize_;
        dotFeatureCount_ = (firstDotOffset_ + featureCount_ - 1) / reduceSize_ + 1;
        dotFeatureStride_ = AlignedFeature(dotFeatureCount_);
        // 向量路径的行起点须按块对齐，repeat 步长以块为单位、占 8 位。
        if (reduceSize_ % FloatsPerBlock != 0 || localFeatureStride_ / FloatsPerBlock > 255 || dotFeatureStride_ / FloatsPerBlock > 255) {
            dotReduction_ = DotReduction::Scalar;
        } else if (!HasEdgeMap && featureCount_ == outFeatureSize_) {
            // 完整行可按 CSR 顺序连续写回，一次归约相邻边中的多个组。
            dotReduction_ = DotReduction::Packed;
            dotFeatureStride_ = dotFeatureCount_;
        } else {
            dotReduction_ = DotReduction::Strided;
        }
    }

    // 同时归约多行。group 是该和在输出行中的列号，输入从当前组的第一个乘积开始。
    template <bool Packed>
    __aicore__ inline void ReduceDotVectors(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &products,
            uint32_t group, uint32_t count, uint32_t rows, uint32_t inputStrideBlocks, uint32_t outputStride) {
        AscendC::WholeReduceSum<float, true>(out[group], products, Min(count, FloatsPerRepeat), rows, outputStride, 1, inputStrideBlocks);
        auto temp = dotTempBuf_.Get<float>();
        const uint32_t lane = group % FloatsPerBlock;
        for (uint32_t offset = FloatsPerRepeat; offset < count; offset += FloatsPerRepeat) {
            const uint32_t chunk = static_cast<uint32_t>(Min(count - offset, FloatsPerRepeat));
            AscendC::WholeReduceSum<float, true>(temp[lane], products[offset], chunk, rows,
                Packed ? 1 : FloatsPerBlock, 1, inputStrideBlocks);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (Packed) {
                AscendC::Add(out, out, temp, rows);
                if (offset + FloatsPerRepeat >= count) return;
            } else {
                // Add 需要块对齐的起点，只累加每行中属于当前组的一个元素。
                uint64_t mask[2] = {1ULL << lane, 0};
                const uint8_t stride = static_cast<uint8_t>(outputStride / FloatsPerBlock);
                auto block = out[group - lane];
                AscendC::Add<float, true>(block, block, temp, mask, rows, AscendC::BinaryRepeatParams{1, 1, 1, stride, stride, 1});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void MergePreviousDotTile(const AscendC::LocalTensor<float> &out, uint64_t csrEdge, uint32_t edgeCount) {
        if (dotReduction_ == DotReduction::Strided) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
        }
        const uint32_t outputWidth = outFeatureSize_ / reduceSize_;
        const uint32_t group = featureBegin_ / reduceSize_;
        // 通过 MTE2 读上一块写回的部分和，避免读到标量缓存中的旧值。
        auto previous = dotTempBuf_.Get<float>();
        for (uint32_t row = 0; row < edgeCount; ++row) {
            CopyFeatureRow(previous[row * FloatsPerBlock], outGm_, GetOutputEdge(csrEdge, row) * outputWidth + group, 1, FloatsPerBlock);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(dotMte2ToScalarEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(dotMte2ToScalarEvent_);
        for (uint32_t row = 0; row < edgeCount; ++row) {
            const uint32_t index = row * dotFeatureStride_;
            out.SetValue(index, previous.GetValue(row * FloatsPerBlock) + out.GetValue(index));
        }
    }

    __aicore__ inline void ReduceDot(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &products, uint64_t csrEdge, uint32_t edgeCount) {
        if (dotReduction_ == DotReduction::Scalar) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (dotReduction_ == DotReduction::Packed) {
            uint32_t remaining = edgeCount * dotFeatureCount_;
            // 一次最多 255 个 repeat，取 8 的倍数使下一批 Add 的起点对齐。
            constexpr uint32_t batchSize = 255 / FloatsPerBlock * FloatsPerBlock;
            uint32_t begin = 0;
            while (remaining > 255) {
                ReduceDotVectors<true>(out[begin], products[begin * reduceSize_], 0, reduceSize_, batchSize, reduceSize_ / FloatsPerBlock, 1);
                AscendC::PipeBarrier<PIPE_V>();
                remaining -= batchSize;
                begin += batchSize;
            }
            ReduceDotVectors<true>(out[begin], products[begin * reduceSize_], 0, reduceSize_, remaining, reduceSize_ / FloatsPerBlock, 1);
            return;
        }
        uint32_t inputOffset = 0;
        uint32_t groupSize = reduceSize_ - firstDotOffset_;
        for (uint32_t group = 0; group < dotFeatureCount_; ++group) {
            const uint32_t count = static_cast<uint32_t>(Min(featureCount_ - inputOffset, groupSize));
            if (dotReduction_ == DotReduction::Strided) {
                ReduceDotVectors<false>(out, products[inputOffset], group, count, edgeCount, localFeatureStride_ / FloatsPerBlock, dotFeatureStride_);
            } else {
                for (uint32_t row = 0; row < edgeCount; ++row) {
                    const uint32_t begin = row * localFeatureStride_ + inputOffset;
                    float sum = 0;
                    for (uint32_t k = 0; k < count; ++k) sum += products.GetValue(begin + k);
                    out.SetValue(row * dotFeatureStride_ + group, sum);
                }
            }
            inputOffset += count;
            groupSize = reduceSize_;
        }

        if (firstDotOffset_ != 0) MergePreviousDotTile(out, csrEdge, edgeCount);
    }
    __aicore__ inline void CopyOutDot(const AscendC::LocalTensor<float> &data, uint64_t csrEdge, uint32_t edgeCount) {
        const uint32_t outputWidth = outFeatureSize_ / reduceSize_;
        const uint32_t outputBegin = featureBegin_ / reduceSize_;
        if constexpr (!HasEdgeMap) {
            if (outputBegin == 0 && dotFeatureCount_ == outputWidth && dotFeatureStride_ == outputWidth) {
                AscendC::DataCopyPad(outGm_[csrEdge * outputWidth], data,
                    AscendC::DataCopyExtParams{1, edgeCount * outputWidth * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
                return;
            }
            const uint32_t rowGapBytes = (outputWidth - dotFeatureCount_) * sizeof(float);
            AscendC::DataCopyPad(outGm_[csrEdge * outputWidth + outputBegin], data,
                AscendC::DataCopyExtParams{static_cast<uint16_t>(edgeCount), dotFeatureCount_ * static_cast<uint32_t>(sizeof(float)), 0, rowGapBytes, 0});
        } else {
            for (uint32_t row = 0; row < edgeCount; ++row)
                AscendC::DataCopyPad(outGm_[GetOutputEdge(csrEdge, row) * outputWidth + outputBegin], data[row * dotFeatureStride_],
                    AscendC::DataCopyExtParams{1, dotFeatureCount_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }
    __aicore__ inline void CopyOut(const AscendC::LocalTensor<float> &data, uint64_t csrEdge, uint32_t edgeCount) {
        if constexpr (!HasEdgeMap) {
            if (featureBegin_ == 0 && featureCount_ == outFeatureSize_ && featureCount_ == localFeatureStride_) {
                AscendC::DataCopyPad(outGm_[csrEdge * outFeatureSize_], data, AscendC::DataCopyExtParams{1, edgeCount * featureCount_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
                return;
            }
            const uint64_t rowGapBytes = (static_cast<uint64_t>(outFeatureSize_) - featureCount_) * sizeof(float);
            AscendC::DataCopyPad(outGm_[csrEdge * outFeatureSize_ + featureBegin_], data, AscendC::DataCopyExtParams{static_cast<uint16_t>(edgeCount), featureCount_ * static_cast<uint32_t>(sizeof(float)), 0, static_cast<uint32_t>(rowGapBytes), 0});
            return;
        }
        for (uint32_t i = 0; i < edgeCount; ++i) {
            uint64_t outputEdge = csrEdge + i;
            if constexpr (HasEdgeMap) outputEdge = static_cast<uint64_t>(edgeMapLocal_.GetValue(csrEdge - indicesCacheBegin_ + i));
            AscendC::DataCopyPad(outGm_[outputEdge * outFeatureSize_ + featureBegin_], data[i * localFeatureStride_], AscendC::DataCopyExtParams{1, featureCount_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }

    AscendC::GlobalTensor<float> lhsGm_, rhsGm_, outGm_;
    AscendC::GlobalTensor<IdType> indptrGm_, indicesGm_, edgeMapGm_;
    AscendC::GlobalTensor<int64_t> lhsOffsetsGm_, rhsOffsetsGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lhsBuf_, rhsBuf_, indptrBuf_, indicesBuf_, edgeMapBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> broadcastTempBuf_, lhsOffsetBuf_, rhsOffsetBuf_;
    AscendC::LocalTensor<float> lhsLocal_, rhsLocal_;
    AscendC::LocalTensor<IdType> indptrLocal_, indicesLocal_, edgeMapLocal_;
    uint64_t numRows_, edgeBegin_, edgeEnd_;
    uint64_t indicesCacheBegin_ = 0, edgeCacheEnd_ = 0;  // 一次性无法将边所有 indice Copy 进去，每次只能 Copy 一部分
    uint64_t indptrCacheBegin_ = 0, indptrCacheEnd_ = 0;  // 一次性无法将边所有 indptr Copy 进去，每次只能 Copy 一部分
    uint32_t tileEdges_;           // 单个计算 tile 的最大边数。
    uint32_t outFeatureSize_;      // 每条边的逐元素计算长度，dot 归约后除以 reduceSize_。
    uint32_t tileFeatureSize_;     // CPU 按 32B 对齐的特征 tile 容量。
    uint32_t featureBegin_;        // 当前特征块在完整输出行中的起始下标。
    uint32_t featureCount_;        // 当前特征块的实际特征数。
    uint32_t localFeatureStride_;  // 当前特征块在 UB 中每行对齐后的元素数。
    uint32_t lhsFeatureSize_, rhsFeatureSize_;
    uint32_t lhsTileElements_, rhsTileElements_;  // 每个双缓冲槽占用的元素数。
    uint32_t indexCacheEdges_;         // 一次缓存 indices/edge_map 的最大边数。
    uint32_t gatherFeatureCapacity_;   // 广播 temp 每行的最大输入特征数。
    int32_t mte2ToVectorEvents_[BufferCount];
    int32_t vectorToMte3Events_[BufferCount];
    int32_t mte3ToScalarEvents_[BufferCount];
    int32_t mte2ToScalarMetadataEvent_;
    int32_t mte2ToScalarOffsetsEvent_, scalarToVectorOffsetsEvent_;
    int32_t scalarToVectorInputsEvent_;
    int32_t mte2ToVectorBroadcastEvent_, vectorToMte2BroadcastEvent_;
    int32_t mte2ToScalarFeatureDrainEvent_;
    SDDMMCsrOp operation_;
    uint32_t reduceSize_, dotOutElementsPerTile_, dotFeatureCount_, dotFeatureStride_;
    uint32_t firstDotOffset_;
    DotReduction dotReduction_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dotOutBuf_, dotTempBuf_;
    int32_t dotVectorToScalarEvent_, dotScalarToMte3Event_, dotMte3ToScalarEvent_, dotMte2ToScalarEvent_;
};

#define SDDMMCSR_ENTRY(Name, IdType, LhsTarget, RhsTarget, UseBroadcast, HasEdgeMap) \
  extern "C" __global__ __aicore__ void Name( \
      GM_ADDR indptr, GM_ADDR indices, GM_ADDR lhs, GM_ADDR rhs, \
      GM_ADDR edgeMap, GM_ADDR lhsOffset, GM_ADDR rhsOffset, GM_ADDR out, \
      GM_ADDR tiling) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    SDDMMCsrTilingData tilingData; \
    AscendC::GlobalTensor<uint32_t> tilingGm; \
    tilingGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling)); \
    auto* words = reinterpret_cast<uint32_t*>(&tilingData); \
    for (uint32_t i = 0; i < sizeof(tilingData) / sizeof(uint32_t); ++i) \
      words[i] = tilingGm.GetValue(i); \
    AscendC::TPipe pipe; \
    SDDMMCsrKernel<IdType, LhsTarget, RhsTarget, UseBroadcast, HasEdgeMap> kernel; \
    kernel.Run(pipe, indptr, indices, lhs, rhs, edgeMap, lhsOffset, rhsOffset, out, tilingData); \
  }

#define SDDMMCSR_F32_ENTRIES(Key, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_ENTRY(sddmm_csr_f32_i32_##Key, int32_t, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_ENTRY(sddmm_csr_f32_i64_##Key, int64_t, Lhs, Rhs, Bcast, Map)
SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_ENTRIES)

#undef SDDMMCSR_F32_ENTRIES
#undef SDDMMCSR_ENTRY
