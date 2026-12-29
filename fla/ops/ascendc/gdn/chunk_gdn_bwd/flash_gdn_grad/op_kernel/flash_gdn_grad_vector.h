/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef FLASH_GDN_GRAD_VECTOR_H
#define FLASH_GDN_GRAD_VECTOR_H

#include "flash_gdn_grad_vf.h"

namespace GdnBwd32 {

using namespace AscendC;

template <bool DisableRecomp, bool IsMode2, bool UseQkL2, GvaMode Gva, typename GT, typename BetaT>
class FlashGdnGradVector {
public:
    static constexpr bool kGIsFp32 = IsSameType<GT, float>::value;
    static constexpr bool kBetaIsFp32 = IsSameType<BetaT, float>::value;
    static constexpr bool kFixedG1 = (Gva == GvaMode::kG1);
    static constexpr bool kFixedG2 = (Gva == GvaMode::kG2);
    static constexpr bool kFixedMultiG = (Gva == GvaMode::kMultiG);
    static constexpr bool kKnownGe2 = (kFixedG2 || kFixedMultiG);

    __aicore__ inline void Init(
        const FlashGdnGradTilingData &tiling,
        GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR gGm, GM_ADDR betaGm,
        GM_ADDR doGm, GM_ADDR dhtGm, GM_ADDR akkGm, GM_ADDR aqkGm,
        GM_ADDR initStateGm, GM_ADDR chunkStatesGm, GM_ADDR vNewCacheGm,
        GM_ADDR qgCacheGm, GM_ADDR kgCacheGm, GM_ADDR gCumsumCacheGm,
        GM_ADDR qRstdCacheGm, GM_ADDR kRstdCacheGm, GM_ADDR betaSigCacheGm,
        GM_ADDR aLogGm, GM_ADDR dtBiasGm, GM_ADDR seqMetaGm,
        GM_ADDR dqGm, GM_ADDR dkGm, GM_ADDR dvGm, GM_ADDR dh0Gm,
        GM_ADDR dgGm, GM_ADDR dbetaGm, GM_ADDR dALogGm, GM_ADDR dDtBiasGm,
        GM_ADDR workspaceGm)
    {
        (void)aqkGm;
        (void)qgCacheGm;
        (void)kgCacheGm;
        t_ = tiling;
        sub_ = static_cast<uint32_t>(GetSubBlockIdx());
        coreId_ = static_cast<uint32_t>(GetBlockIdx()) / 2U;

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qGm));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kGm));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vGm));
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(gGm));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT *>(betaGm));
        doGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(doGm));
        dhtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dhtGm));
        akkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(akkGm));

        vGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        doGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        akkGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        if constexpr (!DisableRecomp) {
            if (t_.hasInitialState != 0U && initStateGm != nullptr) {
                initStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initStateGm));
            }
            (void)chunkStatesGm;
            (void)vNewCacheGm;
            (void)gCumsumCacheGm;
            (void)qRstdCacheGm;
            (void)kRstdCacheGm;
            (void)betaSigCacheGm;
        } else {
            (void)initStateGm;
            chunkStatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(chunkStatesGm));
            vNewCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vNewCacheGm));
            gCumsumCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gCumsumCacheGm));
            qRstdCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qRstdCacheGm));
            kRstdCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kRstdCacheGm));
            betaSigCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaSigCacheGm));
            chunkStatesGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            vNewCacheGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (t_.hasALog != 0U && aLogGm != nullptr) {
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLogGm));
            dALogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dALogGm));
        }
        if (t_.hasDtBias != 0U && dtBiasGm != nullptr) {
            dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBiasGm));
            dDtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dDtBiasGm));
        }
        if (t_.hasSeqMeta != 0U && seqMetaGm != nullptr) {
            seqMetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(seqMetaGm));
        }

        dqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dqGm));
        dkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dkGm));
        dvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dvGm));
        dh0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dh0Gm));
        dGGm_.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(dgGm));
        dBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT *>(dbetaGm));

        auto *wsBase = reinterpret_cast<__gm__ uint8_t *>(workspaceGm);
        if constexpr (!DisableRecomp) {
            hWinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offHWin));
            vNewWinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offVnewWin));
            hCkptGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offHCkpt));
            scalarWinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsBase + t_.offScalarWin));
        }
        dqDkAccGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(wsBase + t_.offDhWin) +
            static_cast<uint64_t>(coreId_) * static_cast<uint64_t>(t_.wSeg) * 8192ULL);
        const uint64_t coreExchBase = static_cast<uint64_t>(coreId_) * kL2ExchCoreFloats;
        l2ExchGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsBase + t_.offWWin) + coreExchBase);
        l2SharedQGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offWWin) +
            (coreExchBase + kL2SharedQBaseFloats) * 2ULL);
        l2SharedQRstdGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(wsBase + t_.offWWin) + coreExchBase + kL2SharedQRstdFloats);
        l2SharedKGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offWWin) +
            (coreExchBase + kL2SharedKBaseFloats) * 2ULL);
        l2SharedKRstdGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(wsBase + t_.offWWin) + coreExchBase + kL2SharedKRstdFloats);
        {
            const uint64_t stageFloatBase =
                coreExchBase + kL2StageBaseFloats + static_cast<uint64_t>(sub_) * kL2StageSubFloats;
            l2StageBfGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offWWin) + stageFloatBase * 2ULL);
            l2StageRstdGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ float *>(wsBase + t_.offWWin) + stageFloatBase + 4096ULL);
        }
        dhCarryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsBase + t_.offDhCarry));
        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            paramReduceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsBase + t_.offParamReduce));
        }
    }

    __aicore__ inline void Process()
    {
        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            InitMyParamReduceSlot();
        }
        if (t_.T == 0U) {
            // Even when T == 0, still copy dht -> dh0 for all sequences & zero dA_log / ddt_bias!
            for (uint32_t s = 0U; s < t_.numSeqs; ++s) {
                for (uint32_t hv = coreId_ * 2U + sub_; hv < t_.HV; hv += t_.coreNum * 2U) {
                    HandleSingleEmptyHeadDh0(s, hv);
                }
            }
            if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
                FinalizeParamReduce();
            }
            return;
        }

        if constexpr (IsMode2) {
            ProcessSegParallel();
        } else if constexpr (kFixedG1) {
            ProcessPerCoreG1();
        } else if constexpr (kKnownGe2) {
            ProcessPerCoreMultiG();
        } else {
            if (t_.G >= 2U) {
                ProcessPerCoreMultiG();
            } else {
                ProcessPerCoreG1();
            }
        }

        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            FinalizeParamReduce();
        }
    }

private:
    __aicore__ inline LocalTensor<bfloat16_t> L1(uint32_t off) const
    {
        return buf_.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(off);
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> Ub(uint32_t off) const
    {
        return buf_.GetBuffer<BufferType::ASCEND_UB, T>(off);
    }

    template <typename T>
    __aicore__ inline __ubuf__ T *UbPtr(uint32_t off) const
    {
        return reinterpret_cast<__ubuf__ T *>(Ub<T>(off).GetPhyAddr());
    }

    __aicore__ inline void SyncMte2ToV() const    { SetFlag<HardEvent::MTE2_V>(0);    WaitFlag<HardEvent::MTE2_V>(0); }
    __aicore__ inline void SyncVToMte3() const    { SetFlag<HardEvent::V_MTE3>(0);    WaitFlag<HardEvent::V_MTE3>(0); }
    __aicore__ inline void SyncMte3ToV() const    { SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0); }
    __aicore__ inline void SyncVToMte2() const    { SetFlag<HardEvent::V_MTE2>(0);    WaitFlag<HardEvent::V_MTE2>(0); }
    __aicore__ inline void SyncMte3ToMte2() const { SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0); }

    __aicore__ inline void SyncAllCrossAicAiv() const
    {
        SyncMte3ToV();
        AscendC::SyncAll<false>();
        AivSignalAic<PIPE_MTE3>(kFlagV2C_3);
        AivWaitAic<PIPE_V>(kFlagC2V_3);
    }

    __aicore__ inline void LocalCoreBarrier() const
    {
        SyncMte3ToV();
        AivSignalAic<PIPE_MTE3>(kFlagV2C_3);
        AivWaitAic<PIPE_V>(kFlagC2V_3);
    }

    __aicore__ inline float ReadALog(uint32_t hv) const
    {
        return (t_.hasALog != 0U) ? aLogGm_.GetValue(hv) : 0.0f;
    }

    __aicore__ inline float ReadDtBias(uint32_t hv) const
    {
        return (t_.hasDtBias != 0U) ? dtBiasGm_.GetValue(hv) : 0.0f;
    }

    // =========================================================================
    // Deterministic Per-Subblock (dA_log, ddt_bias) Accumulation & Final Reduction
    // =========================================================================
    __aicore__ inline uint64_t MyParamReduceOff(uint32_t hv) const
    {
        return (static_cast<uint64_t>(coreId_ * 2U + sub_) * t_.HV + hv) * 2ULL;
    }

    __aicore__ inline void InitMyParamReduceSlot() const
    {
        const uint64_t base = static_cast<uint64_t>(coreId_ * 2U + sub_) * t_.HV * 2ULL;
        const uint32_t count = t_.HV * 2U;
        const uint32_t aligned = ((count + 127U) / 128U) * 128U;
        ZeroFp32VF(UbPtr<float>(kUbBC_Shared32), aligned);
        SyncVToMte3();
        DataCopyExtParams ext{1U, static_cast<uint32_t>(count * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(paramReduceGm_[base], Ub<float>(kUbBC_Shared32), ext);
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    __aicore__ inline void AccumParamReduceToGm(uint32_t hv, uint32_t ubAccOff) const
    {
        const uint64_t off = MyParamReduceOff(hv);
        const uint32_t tmpOff = kUbBC_Pad0;
        SyncVToMte2();
        SyncMte3ToMte2();
        DataCopyExtParams extIn{1U, 2U * sizeof(float), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(Ub<float>(tmpOff), paramReduceGm_[off], extIn, pad);
        SyncMte2ToV();
        AddFp32PairVF(UbPtr<float>(tmpOff), UbPtr<float>(ubAccOff));
        SyncVToMte3();
        DataCopyExtParams extOut{1U, 2U * sizeof(float), 0U, 0U, 0U};
        DataCopyPad(paramReduceGm_[off], Ub<float>(tmpOff), extOut);
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    __aicore__ inline void FinalizeParamReduce() const
    {
        SyncMte3ToV();
        AscendC::SyncAll<false>();
        if (coreId_ != 0U || sub_ != 0U) {
            return;
        }
        const uint32_t totalSlots = t_.coreNum * 2U;
        const uint32_t hv = t_.HV;
        const uint32_t aligned2Hv = ((hv * 2U + 127U) / 128U) * 128U;
        const uint32_t outAOff    = 0U;       // up to 8 KiB (2048 heads)
        const uint32_t outBOff    = 8192U;    // up to 8 KiB
        const uint32_t sumBufOff  = 16384U;   // up to 16 KiB (interleaved [hv, 2])
        const uint32_t slotBufOff = 32768U;   // up to 16 KiB
        ZeroFp32VF(UbPtr<float>(sumBufOff), aligned2Hv);
        ZeroFp32VF(UbPtr<float>(slotBufOff), aligned2Hv);
        PipeBarrier<PIPE_V>();

        DataCopyExtParams extIn{1U, static_cast<uint32_t>(hv * 2U * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        for (uint32_t slot = 0U; slot < totalSlots; ++slot) {
            SyncVToMte2();
            DataCopyPad(Ub<float>(slotBufOff), paramReduceGm_[static_cast<uint64_t>(slot) * hv * 2ULL], extIn, pad);
            SyncMte2ToV();
            AddFp32InplaceVF(UbPtr<float>(sumBufOff), UbPtr<float>(slotBufOff), aligned2Hv);
            PipeBarrier<PIPE_V>();
        }
        SplitInterleavedPairVF(UbPtr<float>(outAOff), UbPtr<float>(outBOff), UbPtr<float>(sumBufOff), hv);
        SyncVToMte3();
        DataCopyExtParams extOut{1U, static_cast<uint32_t>(hv * sizeof(float)), 0U, 0U, 0U};
        if (t_.hasALog != 0U) {
            DataCopyPad(dALogGm_[0], Ub<float>(outAOff), extOut);
        }
        if (t_.hasDtBias != 0U) {
            DataCopyPad(dDtBiasGm_[0], Ub<float>(outBOff), extOut);
        }
        SyncMte3ToV();
    }

    // =========================================================================
    // Unified Data Movement Helpers (BNSD / BSND / TND + FP32 States)
    // =========================================================================
    __aicore__ inline void LoadVec128Full(uint32_t ubOff, GlobalTensor<bfloat16_t> gm,
                                          uint32_t batchIdx, uint32_t headIdx, uint32_t numHeads,
                                          uint32_t t0, uint32_t clen) const
    {
        if (clen < kBt) {
            ZeroBf16VF(UbPtr<bfloat16_t>(ubOff), kBt * kDim);
            SyncVToMte2();
        }
        if (t_.seqMajor != 0U) {
            const uint64_t gmOff = ((static_cast<uint64_t>(batchIdx) * t_.T + t0) * numHeads + headIdx) * kDim;
            DataCopyExtParams ext{static_cast<uint16_t>(clen),
                                  static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                  static_cast<uint32_t>((numHeads - 1U) * kDim * sizeof(bfloat16_t)), 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t{}};
            DataCopyPad(Ub<bfloat16_t>(ubOff), gm[gmOff], ext, pad);
        } else {
            const uint64_t gmOff = ((static_cast<uint64_t>(batchIdx) * numHeads + headIdx) * t_.T + t0) * kDim;
            DataCopy(Ub<bfloat16_t>(ubOff), gm[gmOff], clen * kDim);
        }
    }

    __aicore__ inline void StoreVec128Full(GlobalTensor<bfloat16_t> gm, uint32_t ubOff,
                                           uint32_t batchIdx, uint32_t headIdx, uint32_t numHeads,
                                           uint32_t t0, uint32_t clen) const
    {
        if (t_.seqMajor != 0U) {
            const uint64_t gmOff = ((static_cast<uint64_t>(batchIdx) * t_.T + t0) * numHeads + headIdx) * kDim;
            DataCopyExtParams ext{static_cast<uint16_t>(clen),
                                  static_cast<uint32_t>(kDim * sizeof(bfloat16_t)),
                                  0U, static_cast<uint32_t>((numHeads - 1U) * kDim * sizeof(bfloat16_t)), 0U};
            DataCopyPad(gm[gmOff], Ub<bfloat16_t>(ubOff), ext);
        } else {
            const uint64_t gmOff = ((static_cast<uint64_t>(batchIdx) * numHeads + headIdx) * t_.T + t0) * kDim;
            DataCopy(gm[gmOff], Ub<bfloat16_t>(ubOff), clen * kDim);
        }
    }

    __aicore__ inline void LoadVecSliceFull(uint32_t ubOff, GlobalTensor<bfloat16_t> gm,
                                            uint32_t batchIdx, uint32_t headIdx, uint32_t numHeads,
                                            uint32_t t0, uint32_t clen, uint32_t vOff, uint32_t vCols) const
    {
        if (vCols == kDim) {
            LoadVec128Full(ubOff, gm, batchIdx, headIdx, numHeads, t0, clen);
            return;
        }
        if (clen < kBt) {
            ZeroBf16VF(UbPtr<bfloat16_t>(ubOff), kBt * vCols);
            SyncVToMte2();
        }
        const uint64_t gmOff = (t_.seqMajor != 0U)
            ? (((static_cast<uint64_t>(batchIdx) * t_.T + t0) * numHeads + headIdx) * kDim + vOff)
            : (((static_cast<uint64_t>(batchIdx) * numHeads + headIdx) * t_.T + t0) * kDim + vOff);
        const uint32_t rowStride = (t_.seqMajor != 0U) ? (numHeads * kDim) : kDim;
        DataCopyExtParams ext{static_cast<uint16_t>(clen),
                              static_cast<uint32_t>(vCols * sizeof(bfloat16_t)),
                              static_cast<uint32_t>((rowStride - vCols) * sizeof(bfloat16_t)), 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t{}};
        DataCopyPad(Ub<bfloat16_t>(ubOff), gm[gmOff], ext, pad);
    }

    template <typename ScalarT>
    __aicore__ inline void IssueLoadScalar32(uint32_t padOff, GlobalTensor<ScalarT> gm,
                                             uint32_t batchIdx, uint32_t hv, uint32_t t0, uint32_t clen) const
    {
        if (t_.seqMajor != 0U) {
            const uint64_t baseIdx = (static_cast<uint64_t>(batchIdx) * t_.T + t0) * t_.HV + hv;
            DataCopyExtParams ext{static_cast<uint16_t>(clen), static_cast<uint32_t>(sizeof(ScalarT)),
                                  static_cast<uint32_t>((t_.HV - 1U) * sizeof(ScalarT)), 0U, 0U};
            DataCopyPadExtParams<ScalarT> pad{false, 0, 0, ScalarT{}};
            DataCopyPad(Ub<ScalarT>(padOff), gm[baseIdx], ext, pad);
        } else {
            const uint64_t baseIdx = (static_cast<uint64_t>(batchIdx) * t_.HV + hv) * t_.T + t0;
            DataCopyExtParams ext{1U, static_cast<uint32_t>(clen * sizeof(ScalarT)), 0U, 0U, 0U};
            DataCopyPadExtParams<ScalarT> pad{false, 0, 0, ScalarT{}};
            DataCopyPad(Ub<ScalarT>(padOff), gm[baseIdx], ext, pad);
        }
    }

    template <typename ScalarT>
    __aicore__ inline void ConvertScalar32(uint32_t dstFpOff, uint32_t padOff, uint32_t clen) const
    {
        constexpr bool kIsFp32 = IsSameType<ScalarT, float>::value;
        if (t_.seqMajor != 0U) {
            if constexpr (kIsFp32) {
                CompactBsnFp32VF(UbPtr<float>(dstFpOff), UbPtr<float>(padOff), clen, 1.0f);
            } else {
                CompactBsnBf16VF(UbPtr<float>(dstFpOff), UbPtr<bfloat16_t>(padOff), clen, 1.0f);
            }
        } else {
            ConvertContigScalarToFp32VF(UbPtr<float>(dstFpOff), UbPtr<uint8_t>(padOff), clen, kIsFp32);
        }
    }

    template <typename ScalarT>
    __aicore__ inline void StoreScalar32Async(GlobalTensor<ScalarT> gm, uint32_t srcFpOff, uint32_t padOff,
                                              uint32_t batchIdx, uint32_t hv, uint32_t t0, uint32_t clen) const
    {
        constexpr bool kIsFp32 = IsSameType<ScalarT, float>::value;
        if (t_.seqMajor != 0U) {
            const uint64_t baseIdx = (static_cast<uint64_t>(batchIdx) * t_.T + t0) * t_.HV + hv;
            if constexpr (kIsFp32) {
                SpreadBsnFp32VF(UbPtr<float>(padOff), UbPtr<float>(srcFpOff), clen);
            } else {
                SpreadBsnBf16VF(UbPtr<bfloat16_t>(padOff), UbPtr<float>(srcFpOff), clen);
            }
            SyncVToMte3();
            DataCopyExtParams ext{static_cast<uint16_t>(clen), static_cast<uint32_t>(sizeof(ScalarT)),
                                  0U, static_cast<uint32_t>((t_.HV - 1U) * sizeof(ScalarT)), 0U};
            DataCopyPad(gm[baseIdx], Ub<ScalarT>(padOff), ext);
        } else {
            const uint64_t baseIdx = (static_cast<uint64_t>(batchIdx) * t_.HV + hv) * t_.T + t0;
            ConvertFp32ToContigScalarVF(UbPtr<uint8_t>(padOff), UbPtr<float>(srcFpOff), clen, kIsFp32);
            SyncVToMte3();
            DataCopyExtParams ext{1U, static_cast<uint32_t>(clen * sizeof(ScalarT)), 0U, 0U, 0U};
            DataCopyPad(gm[baseIdx], Ub<ScalarT>(padOff), ext);
        }
    }

    // Bit-exact FP32 [128, vCols] ND -> Even/Odd FP32 StateF + Tight NZ BF16 StateB (supports V-split!)
    __aicore__ inline void LoadPublicStateFp32(GlobalTensor<float> gm, uint32_t seqId, uint32_t hv,
                                               uint32_t stateFOff, uint32_t stateBOff, uint32_t tmp64KOff,
                                               uint32_t vOff = 0U, uint32_t vCols = kDim) const
    {
        SyncVToMte2();
        SyncMte3ToMte2();
        const uint64_t headBase = (static_cast<uint64_t>(seqId) * t_.HV + hv) * 128ULL * 128ULL;
        const uint32_t fcStart = vOff / 16U;
        const uint32_t fcCnt = vCols / 16U;
        for (uint32_t fc = 0U; fc < fcCnt; ++fc) {
            DataCopy(Ub<float>(tmp64KOff + fc * 8192U), gm[headBase + (fcStart + fc) * 16ULL],
                     DataCopyParams(128U, 2U, 14U, 0U));
        }
        SyncMte2ToV();
        Fp32TightNzToStateFBFV8VF(UbPtr<float>(stateFOff), UbPtr<bfloat16_t>(stateBOff), UbPtr<float>(tmp64KOff),
                                  128U * vCols);
        PipeBarrier<PIPE_V>();
    }

    // Bit-exact Even/Odd FP32 StateF (64 KiB) -> Public FP32 [128, 128] ND dh0Gm_
    __aicore__ inline void StorePublicDh0Fp32(uint32_t seqId, uint32_t hv,
                                              uint32_t stateFOff, uint32_t tmp64KOff) const
    {
        const uint64_t headBase = (static_cast<uint64_t>(seqId) * t_.HV + hv) * 128ULL * 128ULL;
        PipeBarrier<PIPE_V>();
        StateFToFp32TightNzV8VF(UbPtr<float>(tmp64KOff), UbPtr<float>(stateFOff));
        SyncVToMte3();
        for (uint32_t fc = 0U; fc < 8U; ++fc) {
            DataCopy(dh0Gm_[headBase + fc * 16ULL], Ub<float>(tmp64KOff + fc * 8192U), DataCopyParams(128U, 2U, 0U, 14U));
        }
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    __aicore__ inline void HandleSingleEmptyHeadDh0(uint32_t seqId, uint32_t hv) const
    {
        const uint64_t base = (static_cast<uint64_t>(seqId) * t_.HV + hv) * 128ULL * 128ULL;
        SyncVToMte2();
        SyncMte3ToMte2();
        DataCopy(Ub<float>(kUbBC_StateF), dhtGm_[base], 128U * 128U);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopy(dh0Gm_[base], Ub<float>(kUbBC_StateF), 128U * 128U);
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    // Zero gradient outputs in [si.len, t_.T) for BSND/BNSD with seqused < T
    __aicore__ inline void ZeroPaddingTail(const SeqInfo &si, uint32_t hv) const
    {
        if (t_.hasPaddingTail == 0U || si.len >= t_.T) {
            return;
        }
        const uint32_t hk = hv / t_.G;
        const bool ownQk = ((hv % t_.G) == 0U);
        ZeroBf16VF(UbPtr<bfloat16_t>(kUbBC_Work0), kBt * kDim);
        ZeroFp32VF(UbPtr<float>(kUbBC_Pad0), 256U);
        PipeBarrier<PIPE_V>();
        for (uint32_t t0 = si.len; t0 < t_.T; t0 += kBt) {
            const uint32_t cnt = (t0 + kBt <= t_.T) ? kBt : (t_.T - t0);
            SyncVToMte3();
            StoreVec128Full(dvGm_, kUbBC_Work0, si.batchIdx, hv, t_.HV, t0, cnt);
            if (ownQk) {
                StoreVec128Full(dqGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, cnt);
                StoreVec128Full(dkGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, cnt);
            }
            StoreScalar32Async<GT>(dGGm_, kUbBC_Pad0, kUbBC_Pad1, si.batchIdx, hv, t0, cnt);
            SyncMte3ToV();
            StoreScalar32Async<BetaT>(dBetaGm_, kUbBC_Pad0, kUbBC_Pad1, si.batchIdx, hv, t0, cnt);
            SyncMte3ToV();
        }
        SyncMte3ToMte2();
    }

    // =========================================================================
    // Engine 1: Phase A Vector (only compiled when !DisableRecomp, supports V-split!)
    //   V17: G>=2 pairs share PrepK via sub=0; k_rstd is stored in scalarWinGm_[+256]
    //        (288 floats/slot) so FusedBC Recomp skips L2Norm(K) completely;
    //        inWin==false skips gateDeriv/betaDeriv; nextClen==kBt eliminates SyncMte3ToV!
    // =========================================================================
    __aicore__ inline void PrefetchPhaseAMte2(uint32_t slotBase, const SeqInfo &si,
                                              uint32_t hk, uint32_t hv, uint32_t c, uint32_t clen,
                                              bool ownK, uint32_t vOff = 0U, uint32_t vCols = kDim) const
    {
        const uint32_t t0 = si.bos + c * kBt;
        const uint64_t cacheRow = CalcCacheRow(si, hv, c, t_.HV);
        IssueLoadScalar32<GT>(slotBase + 1024U, gGm_, si.batchIdx, hv, t0, clen);
        IssueLoadScalar32<BetaT>(slotBase + 2048U, betaGm_, si.batchIdx, hv, t0, clen);
        DataCopy(Ub<float>(slotBase + 4096U), akkGm_[cacheRow * 1024ULL], 1024U);
        if constexpr (UseQkL2) {
            if (ownK) {
                LoadVec128Full(slotBase + 8192U, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
            }
        } else {
            if (clen < kBt) {
                LoadVec128Full(slotBase + 8192U, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
            }
        }
        if (clen < kBt) {
            LoadVecSliceFull(slotBase + 16384U, vGm_, si.batchIdx, hv, t_.HV, t0, clen, vOff, vCols);
        }
    }

    __aicore__ inline void ComputePhaseAPrep(uint32_t slotBase, uint32_t clen, float aLogVal, float dtBiasVal,
                                             bool needFullScalars, bool doL2NormK, uint32_t kNzDst) const
    {
        ConvertScalar32<GT>(slotBase + 0U, slotBase + 1024U, clen);
        ConvertScalar32<BetaT>(slotBase + 128U, slotBase + 2048U, clen);
        PipeBarrier<PIPE_V>();
        if (needFullScalars) {
            ComputeFlashGateScalarsVF(
                UbPtr<float>(slotBase + 0U), UbPtr<float>(slotBase + 128U),
                UbPtr<float>(slotBase + 256U), UbPtr<float>(slotBase + 384U),
                UbPtr<float>(slotBase + 512U), UbPtr<float>(slotBase + 640U),
                UbPtr<float>(slotBase + 768U), UbPtr<float>(slotBase + 896U),
                aLogVal, dtBiasVal, t_.useGateInKernel != 0U, t_.useBetaSigmoid != 0U,
                t_.allowNegEigval != 0U, clen);
        } else {
            ComputeFlashGateScalarsLiteVF(
                UbPtr<float>(slotBase + 0U), UbPtr<float>(slotBase + 128U),
                UbPtr<float>(slotBase + 256U), UbPtr<float>(slotBase + 384U),
                UbPtr<float>(slotBase + 512U),
                aLogVal, dtBiasVal, t_.useGateInKernel != 0U, t_.useBetaSigmoid != 0U,
                t_.allowNegEigval != 0U, clen);
        }
        CastFp32Mat32ToBf16VF(UbPtr<bfloat16_t>(kUbAB_Mat0), UbPtr<float>(slotBase + 4096U), clen);
        PipeBarrier<PIPE_V>();
        PrepAbgAbetaFullVF(UbPtr<bfloat16_t>(kUbAB_Mat0), UbPtr<float>(slotBase + 384U),
                           UbPtr<float>(slotBase + 128U),
                           UbPtr<bfloat16_t>(slotBase + 4096U), UbPtr<bfloat16_t>(slotBase + 6144U),
                           clen, -1.0f);
        if constexpr (UseQkL2) {
            if (doL2NormK) {
                L2NormRows128FastVF<false, true>(UbPtr<bfloat16_t>(slotBase + 8192U), UbPtr<bfloat16_t>(slotBase + 8192U),
                                                 UbPtr<float>(slotBase + 1024U), UbPtr<bfloat16_t>(kNzDst), clen);
            }
        } else {
            (void)doL2NormK;
            (void)kNzDst;
        }
    }

    __aicore__ inline void RunPhaseAVec(uint32_t seqId, const SeqInfo &si,
                                        uint32_t hv, uint32_t winHeadIdx,
                                        uint32_t cStart, uint32_t cEnd,
                                        bool saveCkpt, uint32_t ckptStride, uint32_t firstSegLen,
                                        uint32_t winStart, uint32_t winEnd,
                                        bool loadFromCkpt, uint32_t ckptSlot,
                                        uint32_t ckptHeadIdx = 0xFFFFFFFFU,
                                        uint32_t vSlice = 0U, uint32_t vCols = kDim,
                                        bool hasPair = false)
    {
        if (cStart >= cEnd) {
            return;
        }
        const uint32_t ckptHead = (ckptHeadIdx == 0xFFFFFFFFU) ? winHeadIdx : ckptHeadIdx;
        const uint32_t sb = sub_ * kL1AB_Stride;
        const uint32_t hk = hv / t_.G;
        const uint32_t vOff = vSlice * vCols;
        const uint32_t stateElems = 128U * vCols;
        const uint64_t sliceOff = static_cast<uint64_t>(vSlice) * static_cast<uint64_t>(stateElems);
        const float aLogVal = ReadALog(hv);
        const float dtBiasVal = ReadDtBias(hv);
        const bool effHasPair = kFixedG1 ? false : (kFixedG2 ? true : hasPair);
        const bool ownK = (!effHasPair || sub_ == 0U);
        const bool doL2NormK = (UseQkL2 && ownK);
        constexpr uint32_t kSlotStride = 32 * 1024;  // 2 x 32K inside kUbAB_Fix1 (64 KiB)
        bool pendingStateMte3 = false;

        if (loadFromCkpt) {
            SyncVToMte2();
            SyncMte3ToMte2();
            const uint64_t ckptBase =
                (static_cast<uint64_t>(ckptHead) * t_.maxCkptPerHead + ckptSlot) * 128ULL * 128ULL;
            DataCopy(Ub<bfloat16_t>(kUbAB_StateB), hCkptGm_[ckptBase], 128U * 128U);
            SyncMte2ToV();
            CastBf16ToEvenOddFp32V8VF(UbPtr<float>(kUbAB_StateF), UbPtr<bfloat16_t>(kUbAB_StateB), 128U * 128U);
            PipeBarrier<PIPE_V>();
        } else if (t_.hasInitialState != 0U) {
            LoadPublicStateFp32(initStateGm_, seqId, hv, kUbAB_StateF, kUbAB_StateB, kUbAB_Fix0, vOff, vCols);
        } else {
            ZeroFp32VF(UbPtr<float>(kUbAB_StateF), stateElems);
            ZeroBf16VF(UbPtr<bfloat16_t>(kUbAB_StateB), stateElems);
            PipeBarrier<PIPE_V>();
        }

        // Prologue: stage cStart into Prep[0] -> V2C_2 + State H_nz -> V2C_0
        {
            const uint32_t t0 = si.bos + cStart * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            const bool inWin = (cStart >= winStart && cStart < winEnd);
            const uint32_t localC = inWin ? (cStart - winStart) : 0U;
            const uint32_t prep0 = sb + kL1AB_PrepBase;
            const uint32_t kNzDst0 = (clen == kBt) ? (kUbAB_Fix1 + 16384U) : kUbAB_Buf1;
            SyncVToMte2();
            SyncMte3ToMte2();
            PrefetchPhaseAMte2(kUbAB_Fix1, si, hk, hv, cStart, clen, ownK, vOff, vCols);
            SyncMte2ToV();
            ComputePhaseAPrep(kUbAB_Fix1, clen, aLogVal, dtBiasVal, inWin, doL2NormK, kNzDst0);
            SyncVToMte3();
            CopyNdToL1(L1(prep0 + kL1AB_PrepMat0), Ub<bfloat16_t>(kUbAB_Fix1 + 4096U), kBt, kBt);
            CopyNdToL1(L1(prep0 + kL1AB_PrepMat1), Ub<bfloat16_t>(kUbAB_Fix1 + 6144U), kBt, kBt);
            if constexpr (UseQkL2) {
                if (doL2NormK) {
                    CopyPaddedNz32ToL1(L1(prep0 + kL1AB_PrepK), Ub<bfloat16_t>(kNzDst0));
                }
            } else {
                if (clen < kBt) {
                    CopyNdToL1(L1(sb + kL1AB_TailK), Ub<bfloat16_t>(kUbAB_Fix1 + 8192U), kBt, kDim);
                }
            }
            if (clen < kBt) {
                CopyNdToL1(L1(sb + kL1AB_TailV), Ub<bfloat16_t>(kUbAB_Fix1 + 16384U), kBt, vCols);
            }
            if (inWin) {
                const uint64_t scalarSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + localC) * 288ULL;
                DataCopy(scalarWinGm_[scalarSlot], Ub<float>(kUbAB_Fix1), doL2NormK ? 288U : 256U);
            }
            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);

            // R11 Bubble-2 Fix: Upload State->L1 & signal V2C_0 FIRST, then hide 32 KiB hCkpt/hWin GM writes behind R1+R2!
            CopyNzToL1(L1(sb + kL1AB_State), Ub<bfloat16_t>(kUbAB_StateB), kDim, vCols);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
            if (saveCkpt && cStart >= firstSegLen && ((cStart - firstSegLen) % t_.wSeg == 0U)) {
                const uint32_t segIdx = 1U + (cStart - firstSegLen) / t_.wSeg;
                if (segIdx % ckptStride == 0U) {
                    const uint32_t slot = segIdx / ckptStride;
                    if (slot < t_.maxCkptPerHead) {
                        const uint64_t ckptBase =
                            (static_cast<uint64_t>(ckptHead) * t_.maxCkptPerHead + slot) * 128ULL * 128ULL;
                        DataCopy(hCkptGm_[ckptBase + sliceOff], Ub<bfloat16_t>(kUbAB_StateB), stateElems);
                        pendingStateMte3 = true;
                    }
                }
            }
            if (inWin) {
                const uint64_t stateSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + localC) * 128ULL * 128ULL;
                DataCopy(hWinGm_[stateSlot], Ub<bfloat16_t>(kUbAB_StateB), 128U * 128U);
                pendingStateMte3 = true;
            }
            if (pendingStateMte3) {
                SetFlag<HardEvent::MTE3_V>(1);
            }
        }

        for (uint32_t c = cStart; c < cEnd; ++c) {
            const uint32_t cur = (c - cStart) & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t sCur = kUbAB_Fix1 + cur * kSlotStride;
            const uint32_t sNxt = kUbAB_Fix1 + nxt * kSlotStride;
            const uint32_t t0 = si.bos + c * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            const bool hasNext = (c + 1U < cEnd);
            const bool inWin = (c >= winStart && c < winEnd);
            const uint32_t localC = inWin ? (c - winStart) : 0U;

            uint32_t nextClen = kBt;
            if (hasNext) {
                const uint32_t nextT0 = si.bos + (c + 1U) * kBt;
                nextClen = (nextT0 + kBt <= si.eos) ? kBt : (si.eos - nextT0);
                SyncVToMte2();
                if (nextClen < kBt) {
                    SyncMte3ToMte2();
                }
                PrefetchPhaseAMte2(sNxt, si, hk, hv, c + 1U, nextClen, ownK, vOff, vCols);
            }

            AivWaitAic<PIPE_V>(kFlagC2V_0);
            if (hasNext) {
                if (vCols == kDim) {
                    ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbAB_Buf0), UbPtr<float>(sCur + 512U),
                                               UbPtr<bfloat16_t>(kUbAB_Buf1), 1.0f, clen);
                } else {
                    ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbAB_Buf0), UbPtr<float>(sCur + 512U),
                                                   UbPtr<bfloat16_t>(kUbAB_Buf1), 1.0f, clen, vCols);
                }
                SyncVToMte3();
                CopyPaddedNz32ColsToL1(L1(sb + kL1AB_Du), Ub<bfloat16_t>(kUbAB_Buf1), vCols);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_1);
            } else {
                SyncVToMte3();
                if (inWin) {
                    const uint64_t vecSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + localC) * kBt * kDim;
                    DataCopy(vNewWinGm_[vecSlot], Ub<bfloat16_t>(kUbAB_Buf0), kBt * kDim);
                }
            }
            if (hasNext) {
                const uint32_t nextC = c + 1U;
                const bool nextInWin = (nextC >= winStart && nextC < winEnd);
                const uint32_t nextLocalC = nextInWin ? (nextC - winStart) : 0U;
                const uint32_t prepNxt = sb + kL1AB_PrepBase + nxt * kL1AB_PrepStride;
                const uint32_t kNzDstNxt = (nextClen == kBt) ? (sNxt + 16384U) : kUbAB_Buf1;
                SyncMte2ToV();
                if (doL2NormK && nextClen < kBt) {
                    SyncMte3ToV();
                }
                ComputePhaseAPrep(sNxt, nextClen, aLogVal, dtBiasVal, nextInWin, doL2NormK, kNzDstNxt);
                SyncVToMte3();
                CopyNdToL1(L1(prepNxt + kL1AB_PrepMat0), Ub<bfloat16_t>(sNxt + 4096U), kBt, kBt);
                CopyNdToL1(L1(prepNxt + kL1AB_PrepMat1), Ub<bfloat16_t>(sNxt + 6144U), kBt, kBt);
                if constexpr (UseQkL2) {
                    if (doL2NormK) {
                        CopyPaddedNz32ToL1(L1(prepNxt + kL1AB_PrepK), Ub<bfloat16_t>(kNzDstNxt));
                    }
                } else {
                    if (nextClen < kBt) {
                        CopyNdToL1(L1(sb + kL1AB_TailK), Ub<bfloat16_t>(sNxt + 8192U), kBt, kDim);
                    }
                }
                if (nextClen < kBt) {
                    CopyNdToL1(L1(sb + kL1AB_TailV), Ub<bfloat16_t>(sNxt + 16384U), kBt, vCols);
                }
                if (nextInWin) {
                    const uint64_t scalarSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + nextLocalC) * 288ULL;
                    DataCopy(scalarWinGm_[scalarSlot], Ub<float>(sNxt), doL2NormK ? 288U : 256U);
                }
                AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                // R11 Bubble-2 Fix: defer 8 KiB vNewWinGm_ after V2C_2 (kUbAB_Buf0 untouched until next V2C_0!)
                if (inWin) {
                    const uint64_t vecSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + localC) * kBt * kDim;
                    DataCopy(vNewWinGm_[vecSlot], Ub<bfloat16_t>(kUbAB_Buf0), kBt * kDim);
                }

                AivWaitAic<PIPE_V>(kFlagC2V_1);
                if (pendingStateMte3) {
                    WaitFlag<HardEvent::MTE3_V>(1);
                    pendingStateMte3 = false;
                }
                UpdateStateBf16DeltaV8VF(UbPtr<float>(kUbAB_StateF), UbPtr<bfloat16_t>(kUbAB_StateB),
                                         UbPtr<bfloat16_t>(kUbAB_Fix0), UbPtr<float>(sCur + 256U), clen, stateElems);
                SyncVToMte3();
                CopyNzToL1(L1(sb + kL1AB_State), Ub<bfloat16_t>(kUbAB_StateB), kDim, vCols);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
                if (saveCkpt && nextC >= firstSegLen && ((nextC - firstSegLen) % t_.wSeg == 0U)) {
                    const uint32_t segIdx = 1U + (nextC - firstSegLen) / t_.wSeg;
                    if (segIdx % ckptStride == 0U) {
                        const uint32_t slot = segIdx / ckptStride;
                        if (slot < t_.maxCkptPerHead) {
                            const uint64_t ckptBase =
                                (static_cast<uint64_t>(ckptHead) * t_.maxCkptPerHead + slot) * 128ULL * 128ULL;
                            DataCopy(hCkptGm_[ckptBase + sliceOff], Ub<bfloat16_t>(kUbAB_StateB), stateElems);
                            pendingStateMte3 = true;
                        }
                    }
                }
                if (nextInWin) {
                    const uint64_t stateSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + nextLocalC) * 128ULL * 128ULL;
                    DataCopy(hWinGm_[stateSlot], Ub<bfloat16_t>(kUbAB_StateB), 128U * 128U);
                    pendingStateMte3 = true;
                }
                if (pendingStateMte3) {
                    SetFlag<HardEvent::MTE3_V>(1);
                }
            }
        }
        if (pendingStateMte3) {
            WaitFlag<HardEvent::MTE3_V>(1);
        }
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    // =========================================================================
    // Helper: Prepare scalars for Fused(B+C) in zero-recompute path
    // =========================================================================
    __aicore__ inline void LoadCachedScalarsIntoSlot(uint32_t scDst, const SeqInfo &si, uint32_t hv, uint32_t c,
                                                     uint32_t clen, float aLogVal, float dtBiasVal) const
    {
        const uint32_t t0 = si.bos + c * kBt;
        const uint64_t cacheRow = CalcCacheRow(si, hv, c, t_.HV);
        DataCopy(Ub<float>(scDst + 0U), gCumsumCacheGm_[cacheRow * 32ULL], 32U);
        DataCopy(Ub<float>(scDst + 128U), betaSigCacheGm_[cacheRow * 32ULL], 32U);
        if (t_.useGateInKernel != 0U) {
            IssueLoadScalar32<GT>(kUbBC_Pad0, gGm_, si.batchIdx, hv, t0, clen);
        }
        SyncMte2ToV();
        if (t_.useGateInKernel != 0U) {
            SyncMte3ToV();
            ConvertScalar32<GT>(kUbBC_Pad1, kUbBC_Pad0, clen);
            PipeBarrier<PIPE_V>();
        }
        ComputeCachedScalarsVF(
            UbPtr<float>(scDst + 0U), UbPtr<float>(scDst + 128U), UbPtr<float>(kUbBC_Pad1),
            UbPtr<float>(scDst + 256U), UbPtr<float>(scDst + 384U), UbPtr<float>(scDst + 512U),
            UbPtr<float>(scDst + 640U), UbPtr<float>(scDst + 768U), UbPtr<float>(scDst + 896U),
            aLogVal, dtBiasVal, t_.useGateInKernel != 0U, t_.useBetaSigmoid != 0U,
            t_.allowNegEigval != 0U, clen);
    }

    // =========================================================================
    // Engine 2: Fused Phase (B + C) Vector (Recompute & No-Recompute unified!)
    // =========================================================================
    template <bool MultiG = true>
    __aicore__ inline void RunFusedBCVec(uint32_t seqId, const SeqInfo &si,
                                         uint32_t hv, uint32_t winHeadIdx, uint32_t carryHeadIdx,
                                         uint32_t segStart, uint32_t segChunks,
                                         bool isLastSeg, bool isFirstSeg,
                                         bool hasPair, bool isFirstGp, bool isLastGp,
                                         bool saveDhCarry = true)
    {
        if (segChunks == 0U) {
            return;
        }
        const uint32_t sb = sub_ * kL1BC_Stride;
        const uint32_t hk = hv / t_.G;
        const bool effHasPair = kFixedG1 ? false : (kFixedG2 ? true : hasPair);
        const bool effIsFirstGp = (kFixedG1 || kFixedG2) ? true : isFirstGp;
        const bool effIsLastGp = (kFixedG1 || kFixedG2) ? true : isLastGp;
        const bool effDirectSingle = kFixedG1 ? true : (kFixedG2 ? false : (!hasPair && isFirstGp && isLastGp));
        const bool needOwnQ = (!effHasPair || sub_ == 0U);
        const uint32_t kRstdWinHead = (effHasPair && sub_ == 1U) ? (winHeadIdx ^ 1U) : winHeadIdx;
        const float aLogVal = ReadALog(hv);
        const float dtBiasVal = ReadDtBias(hv);

        constexpr uint32_t relDbv       = kUbBC_Scalars + 1024U;
        constexpr uint32_t relDg0       = kUbBC_Scalars + 1152U;
        constexpr uint32_t relDbeta     = kUbBC_Scalars + 1280U;
        constexpr uint32_t relDgAda     = kUbBC_Scalars + 1408U;
        constexpr uint32_t relDgFinal   = kUbBC_Scalars + 1664U;
        constexpr uint32_t relStateTerm = kUbBC_Scalars + 1920U;
        constexpr uint32_t relQRstd     = kUbBC_Scalars + 2048U;
        constexpr uint32_t relKRstd     = kUbBC_Scalars + 2176U;
        constexpr uint32_t relParamAcc  = kUbBC_Scalars + 2304U;
        constexpr uint32_t relDummyRstd = kUbBC_Scalars + 2432U;

        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            ZeroFp32SmallVF(UbPtr<float>(relParamAcc), 8U);
            PipeBarrier<PIPE_V>();
        }

        const uint64_t carryBase = static_cast<uint64_t>(carryHeadIdx) * 128ULL * 128ULL;
        if (isLastSeg) {
            LoadPublicStateFp32(dhtGm_, seqId, hv, kUbBC_StateF, kUbBC_StateB, kUbBC_Fp32Tmp64K);
        } else {
            SyncVToMte2();
            SyncMte3ToMte2();
            DataCopy(Ub<float>(kUbBC_StateF), dhCarryGm_[carryBase], 128U * 128U);
            SyncMte2ToV();
            CastEvenOddFp32ToBf16V8VF(UbPtr<bfloat16_t>(kUbBC_StateB), UbPtr<float>(kUbBC_StateF), 128U * 128U);
            PipeBarrier<PIPE_V>();
        }

        // ---- Prologue: stage step=0 Prep1 into Prep[0] -> V2C_2 + dH_nz -> V2C_0 ----
        {
            const uint32_t lc0 = segChunks - 1U;
            const uint32_t c0 = segStart + lc0;
            const uint32_t t0 = si.bos + c0 * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            const uint64_t cacheRow0 = CalcCacheRow(si, hv, c0, t_.HV);
            const uint32_t prep0 = sb + kL1BC_PrepBase;

            SyncVToMte2();
            SyncMte3ToMte2();
            if constexpr (DisableRecomp) {
                LoadCachedScalarsIntoSlot(kUbBC_Scalars, si, hv, c0, clen, aLogVal, dtBiasVal);
                SyncVToMte2();
                DataCopy(Ub<float>(kUbBC_Kq), akkGm_[cacheRow0 * 1024ULL], 1024U);
                LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
                LoadVec128Full(kUbBC_K, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
                LoadVec128Full(kUbBC_Work0, doGm_, si.batchIdx, hv, t_.HV, t0, clen);
                DataCopy(Ub<float>(kUbBC_DkBase), vNewCacheGm_[cacheRow0 * 4096ULL], 4096U);
                if constexpr (UseQkL2) {
                    DataCopy(Ub<float>(relQRstd), qRstdCacheGm_[cacheRow0 * 32ULL], 32U);
                    DataCopy(Ub<float>(relKRstd), kRstdCacheGm_[cacheRow0 * 32ULL], 32U);
                }
                SyncMte2ToV();
                CastFp32Rows128ToBf16VF(UbPtr<float>(kUbBC_DkBase), UbPtr<bfloat16_t>(kUbBC_Work1),
                                        UbPtr<bfloat16_t>(kUbBC_NxtNz1), clen, true);
                PipeBarrier<PIPE_V>();
                // Pre-compute v_dec for step=0 into NxtNz0 (TmpNz0/TmpNz1/NxtNz0/NxtNz1 are 4 strictly disjoint NZ slots!)
                ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(kUbBC_Scalars + 512U),
                                           UbPtr<bfloat16_t>(kUbBC_NxtNz0), 1.0f, clen);
                if constexpr (UseQkL2) {
                    if (needOwnQ) {
                        ScaleBf16Rows128ToNdAndNzVF<true>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd),
                                                          UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_TmpNz0),
                                                          clen);
                    } else {
                        ScaleBf16Rows128ToNdAndNzVF<false>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd),
                                                           UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_TmpNz0),
                                                           clen);
                    }
                    ScaleBf16Rows128ToNdAndNzVF<true>(UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                                                      UbPtr<bfloat16_t>(kUbBC_K), UbPtr<bfloat16_t>(kUbBC_TmpNz1),
                                                      clen);
                    SyncVToMte3();
                    CopyPaddedNz32ToL1(L1(VnewL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ToL1(L1(VdecL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    if (needOwnQ) {
                        CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_TmpNz0));
                    }
                    CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepK), Ub<bfloat16_t>(kUbBC_TmpNz1));
                    if (clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    }
                } else {
                    SyncVToMte3();
                    CopyPaddedNz32ToL1(L1(VnewL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ToL1(L1(VdecL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    if (clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Q),  Ub<bfloat16_t>(kUbBC_Q),     kBt, kDim);
                        CopyNdToL1(L1(sb + kL1BC_K),  Ub<bfloat16_t>(kUbBC_K),     kBt, kDim);
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    }
                }
            } else {
                const uint64_t scalarSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + lc0) * 288ULL;
                const uint64_t kRstdSlot = (static_cast<uint64_t>(kRstdWinHead) * t_.wSeg + lc0) * 288ULL + 256ULL;
                const uint64_t vecSlot0 = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + lc0) * kBt * kDim;
                DataCopy(Ub<float>(kUbBC_Scalars), scalarWinGm_[scalarSlot], 256U);
                if constexpr (UseQkL2) {
                    DataCopy(Ub<float>(relKRstd), scalarWinGm_[kRstdSlot], 32U);
                }
                DataCopy(Ub<float>(kUbBC_Kq), akkGm_[cacheRow0 * 1024ULL], 1024U);
                DataCopy(Ub<bfloat16_t>(kUbBC_Work1), vNewWinGm_[vecSlot0], kBt * kDim);
                LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
                LoadVec128Full(kUbBC_K, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
                LoadVec128Full(kUbBC_Work0, doGm_, si.batchIdx, hv, t_.HV, t0, clen);
                SyncMte2ToV();
                PackVnewAndScaleVdecToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(kUbBC_Scalars + 512U),
                                                 UbPtr<bfloat16_t>(kUbBC_NxtNz1), UbPtr<bfloat16_t>(kUbBC_NxtNz0), clen);
                if constexpr (UseQkL2) {
                    if (needOwnQ) {
                        L2NormRows128FastVF<true, true>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_Q),
                                                        UbPtr<float>(relQRstd), UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    } else {
                        L2NormRows128FastVF<true, false>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_Q),
                                                         UbPtr<float>(relQRstd), UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    }
                    ScaleBf16Rows128ToNdAndNzVF<true>(UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                                                      UbPtr<bfloat16_t>(kUbBC_K), UbPtr<bfloat16_t>(kUbBC_TmpNz1), clen);
                    SyncVToMte3();
                    CopyPaddedNz32ToL1(L1(VnewL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ToL1(L1(VdecL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    if (needOwnQ) {
                        CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_TmpNz0));
                    }
                    CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepK), Ub<bfloat16_t>(kUbBC_TmpNz1));
                    if (clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    }
                } else {
                    SyncVToMte3();
                    CopyPaddedNz32ToL1(L1(VnewL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ToL1(L1(VdecL1Off(sb, 0U, true)), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    if (clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Q),  Ub<bfloat16_t>(kUbBC_Q),     kBt, kDim);
                        CopyNdToL1(L1(sb + kL1BC_K),  Ub<bfloat16_t>(kUbBC_K),     kBt, kDim);
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    }
                }
            }
            CastFp32Mat32ToBf16VF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(kUbBC_Kq), clen);
            PipeBarrier<PIPE_V>();
            PrepAbgFullVF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(kUbBC_Scalars + 384U),
                          UbPtr<bfloat16_t>(kUbBC_MatB0), clen, -1.0f);
            SyncMte3ToV();
            PrepFusedBCPrep1NzV9VF(
                UbPtr<bfloat16_t>(kUbBC_K), UbPtr<bfloat16_t>(kUbBC_Work0),
                UbPtr<float>(kUbBC_Scalars + 512U), UbPtr<float>(kUbBC_Scalars + 256U),
                UbPtr<bfloat16_t>(kUbBC_TmpNz0), UbPtr<bfloat16_t>(kUbBC_TmpNz1),
                t_.scale, clen);
            SyncVToMte3();
            CopyNdToL1(L1(prep0 + kL1BC_PrepA),   Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
            CopyNdToL1(L1(prep0 + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
            CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_TmpNz0));
            CopyPaddedNz32ToL1(L1(prep0 + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_TmpNz1));
            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
            CopyNzToL1(L1(sb + kL1BC_Dh), Ub<bfloat16_t>(kUbBC_StateB), kDim, kDim);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
        }

        for (uint32_t step = 0U; step < segChunks; ++step) {
            const uint32_t cur = step & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t curSc = (cur == 0U) ? kUbBC_Scalars : kUbBC_NextSc;
            const uint32_t nxtSc = (cur == 0U) ? kUbBC_NextSc  : kUbBC_Scalars;
            const uint32_t relG         = curSc + 0U;
            const uint32_t relBeta      = curSc + 128U;
            const uint32_t relGexp      = curSc + 256U;
            const uint32_t relBg        = curSc + 384U;
            const uint32_t relDecay     = curSc + 512U;
            const uint32_t relGateStep  = curSc + 640U;
            const uint32_t relGateDeriv = curSc + 768U;
            const uint32_t relBetaDeriv = curSc + 896U;

            const uint32_t localCU = segChunks - 1U - step;
            const uint32_t c = segStart + localCU;
            const uint32_t t0 = si.bos + c * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            const bool hasNext = (step + 1U < segChunks);
            const uint64_t cacheRow = CalcCacheRow(si, hv, c, t_.HV);
            const uint64_t stateSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + localCU) * 128ULL * 128ULL;
            const uint32_t exchBase = cur * 8192U;
            const uint64_t accBase = static_cast<uint64_t>(localCU) * 8192ULL;

            const uint32_t qSlotCur = effHasPair ? cur : sub_;
            const uint32_t qSlotNxt = effHasPair ? nxt : sub_;

            // ---- Stage 1A: Full-Duplex Async MTE2 (overlapped with prev-step dq/dk/dg/dbeta HBM Store & AIC R1!) ----
            SyncVToMte2();
            if (step == 0U) {
                SyncMte3ToMte2();
                if constexpr (!DisableRecomp) {
                    DataCopy(Ub<bfloat16_t>(kUbBC_Shared32), hWinGm_[stateSlot], 128U * 128U);
                }
                LoadVec128Full(kUbBC_V, vGm_, si.batchIdx, hv, t_.HV, t0, clen);
                if constexpr (DisableRecomp) {
                    const uint64_t csBase = cacheRow * 16384ULL;
                    DataCopy(Ub<float>(kUbBC_DkBase), chunkStatesGm_[csBase], 8192U);
                    DataCopy(Ub<float>(kUbBC_Shared32), chunkStatesGm_[csBase + 8192ULL], 8192U);
                }
            } else {
                // step > 0 (clen == kBt): prev-step tail MTE3 only reads Work0/Work1/Pad0/Pad1 (and Shared32 if !effIsLastGp).
                // Issue V, Q_hat, K_hat, rstd, and H/chunk_states BEFORE SyncMte3ToMte2 for full-duplex MTE2 || MTE3!
                LoadVec128Full(kUbBC_V, vGm_, si.batchIdx, hv, t_.HV, t0, kBt);
                if constexpr (UseQkL2) {
                    DataCopy(Ub<bfloat16_t>(kUbBC_Q), l2SharedQGm_[qSlotCur * 4096U], 4096U);
                    DataCopy(Ub<bfloat16_t>(kUbBC_K), l2SharedKGm_[qSlotCur * 4096U], 4096U);
                    if (effIsLastGp) {
                        if (!effHasPair || sub_ == 0U) {
                            DataCopy(Ub<float>(relQRstd), l2SharedQRstdGm_[qSlotCur * 32U], 32U);
                        }
                        if (!effHasPair || sub_ == 1U) {
                            DataCopy(Ub<float>(relKRstd), l2SharedKRstdGm_[qSlotCur * 32U], 32U);
                        }
                    }
                } else {
                    LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, kBt);
                    LoadVec128Full(kUbBC_K, kGm_, si.batchIdx, hk, t_.HK, t0, kBt);
                }
                const uint64_t csBase = cacheRow * 16384ULL;
                if constexpr (DisableRecomp) {
                    DataCopy(Ub<float>(kUbBC_DkBase), chunkStatesGm_[csBase], 8192U);
                    if (effIsLastGp) {
                        DataCopy(Ub<float>(kUbBC_Shared32), chunkStatesGm_[csBase + 8192ULL], 8192U);
                    } else {
                        SyncMte3ToMte2();
                        DataCopy(Ub<float>(kUbBC_Shared32), chunkStatesGm_[csBase + 8192ULL], 8192U);
                    }
                } else {
                    if (effIsLastGp) {
                        DataCopy(Ub<bfloat16_t>(kUbBC_Shared32), hWinGm_[stateSlot], 128U * 128U);
                    } else {
                        SyncMte3ToMte2();
                        DataCopy(Ub<bfloat16_t>(kUbBC_Shared32), hWinGm_[stateSlot], 128U * 128U);
                    }
                }
            }
            SetFlag<HardEvent::MTE2_V>(0);

            // ---- Stage 1B: Wait R1 -> immediate P_local (V2C_1) -> Fused Cast(H)+StateTerm + early NextPrep MTE2 + H MTE3 || Prep2! ----
            AivWaitAic<PIPE_V>(kFlagC2V_0);
            ComputePLocalFullVF(UbPtr<float>(kUbBC_Kq), UbPtr<float>(relG),
                                UbPtr<bfloat16_t>(kUbBC_MatB0), t_.scale, clen);
            SyncVToMte3();
            CopyNdToL1(L1(sb + kL1BC_Plocal), Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
            if (hasNext) {
                SetFlag<HardEvent::MTE3_V>(1);  // Track Plocal (MatB0) completion for NextPrep
            }
            AivSignalAic<PIPE_MTE3>(kFlagV2C_1);

            WaitFlag<HardEvent::MTE2_V>(0);
            if constexpr (DisableRecomp) {
                // FUSED Cast(H) + StateTerm in 1 pass (ZERO 32 KiB H_nz re-read + ZERO bank conflict!)
                CastFp32TwoHalvesToTightNzAndStateTermVF(
                    UbPtr<bfloat16_t>(kUbBC_Shared32), UbPtr<float>(kUbBC_DkBase),
                    UbPtr<bfloat16_t>(kUbBC_StateB), UbPtr<float>(relGexp), UbPtr<float>(relStateTerm), clen);
                PipeBarrier<PIPE_V>();
            }

            constexpr uint32_t kNextQRstdUb = kUbBC_Pad1 + 256U;
            constexpr uint32_t kNextKRstdUb = kUbBC_Pad1 + 512U;
            if (hasNext) {
                const uint32_t nextLc = localCU - 1U;
                const uint32_t nextC = segStart + nextLc;
                const uint32_t nextT0 = si.bos + nextC * kBt;
                const uint64_t nextCacheRow = CalcCacheRow(si, hv, nextC, t_.HV);
                // Issue scalar + Akk prefetch BEFORE H 32K MTE3 so SyncMte3ToMte2 (releasing Pad0/Pad1) waits 0 cycles!
                SyncVToMte2();
                if constexpr (DisableRecomp) {
                    if (step > 0U && effIsLastGp) {
                        SyncMte3ToMte2();  // Prev-step tail MTE3 + Plocal 2K already finished during R1 + Cast(H)!
                    }
                    DataCopy(Ub<float>(nxtSc + 0U), gCumsumCacheGm_[nextCacheRow * 32ULL], 32U);
                    DataCopy(Ub<float>(nxtSc + 128U), betaSigCacheGm_[nextCacheRow * 32ULL], 32U);
                    if (t_.useGateInKernel != 0U) {
                        IssueLoadScalar32<GT>(kUbBC_Pad0, gGm_, si.batchIdx, hv, nextT0, kBt);
                    }
                    if constexpr (UseQkL2) {
                        if (needOwnQ) {
                            DataCopy(Ub<float>(kNextQRstdUb), qRstdCacheGm_[nextCacheRow * 32ULL], 32U);
                        }
                        DataCopy(Ub<float>(kNextKRstdUb), kRstdCacheGm_[nextCacheRow * 32ULL], 32U);
                    }
                    DataCopy(Ub<float>(kUbBC_Kq), akkGm_[nextCacheRow * 1024ULL], 1024U);
                } else {
                    if (step > 0U && effIsLastGp) {
                        SyncMte3ToMte2();  // Prev-step tail MTE3 + Plocal 2K already finished during R1!
                    }
                    const uint64_t nextScalarSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + nextLc) * 288ULL;
                    DataCopy(Ub<float>(nxtSc), scalarWinGm_[nextScalarSlot], 256U);
                    if constexpr (UseQkL2) {
                        const uint64_t nextKRstdSlot =
                            (static_cast<uint64_t>(kRstdWinHead) * t_.wSeg + nextLc) * 288ULL + 256ULL;
                        DataCopy(Ub<float>(kNextKRstdUb), scalarWinGm_[nextKRstdSlot], 32U);
                    }
                    DataCopy(Ub<float>(kUbBC_Kq), akkGm_[nextCacheRow * 1024ULL], 1024U);
                }
                SetFlag<HardEvent::MTE2_V>(0);
            }

            // Overlap 32 KiB H_nz UB->L1 upload with Prep2 (and StateTerm in Recomp)!
            SyncVToMte3();
            CopyNzToL1(L1(sb + kL1BC_H), Ub<bfloat16_t>(kUbBC_Shared32), kDim, kDim);

            if constexpr (!DisableRecomp) {
                StateTerm4WayV8VF(UbPtr<bfloat16_t>(kUbBC_Shared32), UbPtr<bfloat16_t>(kUbBC_StateB),
                                  UbPtr<float>(relGexp), UbPtr<float>(relStateTerm), clen);
            }
            // 3-matrix Prep2 ONLY for BOTH Recomp & NoRecomp (v_dec is pre-uploaded in ping-pong L1 Vdec[cur]!)
            PrepFusedBCPrep2NoVdecV9VF(
                UbPtr<bfloat16_t>(kUbBC_V), UbPtr<bfloat16_t>(kUbBC_K),
                UbPtr<float>(relBeta), UbPtr<float>(relBg),
                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                UbPtr<bfloat16_t>(kUbBC_TmpNz3), clen);
            SyncVToMte3();
            CopyPaddedNz32ToL1(L1(sb + kL1BC_Vb),   Ub<bfloat16_t>(kUbBC_Work0));
            CopyPaddedNz32ToL1(L1(sb + kL1BC_Kbg),  Ub<bfloat16_t>(kUbBC_Work1));
            CopyPaddedNz32ToL1(L1(sb + kL1BC_Kb),   Ub<bfloat16_t>(kUbBC_TmpNz3));
            AivSignalAic<PIPE_MTE3>(kFlagV2C_3);

            // ---- Cross-Chunk Overlap NextPrep (ZERO entry SyncMte3ToV stall! Overlaps Prep2 MTE3 + AIC R2-B!) ----
            if (hasNext) {
                const uint32_t nextLc = localCU - 1U;
                const uint32_t nextC = segStart + nextLc;
                const uint32_t nextT0 = si.bos + nextC * kBt;
                const uint64_t nextCacheRow = CalcCacheRow(si, hv, nextC, t_.HV);
                const uint32_t prepNxt = sb + kL1BC_PrepBase + nxt * kL1BC_PrepStride;

                // IMPORTANT: NEVER touch kUbBC_DkBase during NextPrep!
                // AIC R3-pre writes dk_base into kUbBC_DkBase immediately after R2-B without waiting for V2C_0!
                WaitFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE3_V>(1);  // Plocal 2K already done -> 0 stall
                CastFp32Mat32ToBf16VF(UbPtr<bfloat16_t>(kUbBC_MatB0), UbPtr<float>(kUbBC_Kq), kBt);
                if constexpr (UseQkL2) {
                    if (needOwnQ) {
                        // Kq is immediately free & kUbBC_NxtQ does not overlap Prep2 (TmpNz2/3, Work0/1) -> launch qGm_ NOW!
                        SyncVToMte2();
                        LoadVec128Full(kUbBC_NxtQ, qGm_, si.batchIdx, hk, t_.HK, nextT0, kBt);
                    }
                }
                if constexpr (DisableRecomp) {
                    if (t_.useGateInKernel != 0U) {
                        ConvertScalar32<GT>(kUbBC_Pad1, kUbBC_Pad0, kBt);
                        PipeBarrier<PIPE_V>();
                    }
                    ComputeCachedScalarsVF(
                        UbPtr<float>(nxtSc + 0U), UbPtr<float>(nxtSc + 128U), UbPtr<float>(kUbBC_Pad1),
                        UbPtr<float>(nxtSc + 256U), UbPtr<float>(nxtSc + 384U), UbPtr<float>(nxtSc + 512U),
                        UbPtr<float>(nxtSc + 640U), UbPtr<float>(nxtSc + 768U), UbPtr<float>(nxtSc + 896U),
                        aLogVal, dtBiasVal, t_.useGateInKernel != 0U, t_.useBetaSigmoid != 0U,
                        t_.allowNegEigval != 0U, kBt);
                    // Prep2 24K MTE3 has overlapped with Cast(Akk)+Scalars; now drain & launch v_new+k+do (32K MTE2)!
                    SyncVToMte2();
                    SyncMte3ToMte2();
                    DataCopy(Ub<float>(kUbBC_DqHv), vNewCacheGm_[nextCacheRow * 4096ULL], 4096U);
                    LoadVec128Full(kUbBC_Work0, kGm_, si.batchIdx, hk, t_.HK, nextT0, kBt);
                    LoadVec128Full(kUbBC_Work1, doGm_, si.batchIdx, hv, t_.HV, nextT0, kBt);
                    SetFlag<HardEvent::MTE2_V>(0);

                    // Hide PrepAbg PIPE_V + PrepA/PrepAbg MTE3 behind v_new+k+do 32K MTE2!
                    PipeBarrier<PIPE_V>();
                    PrepAbgFullVF(UbPtr<bfloat16_t>(kUbBC_MatB0), UbPtr<float>(nxtSc + 384U),
                                  UbPtr<bfloat16_t>(kUbBC_MatB1), kBt, -1.0f);
                    SyncVToMte3();
                    CopyNdToL1(L1(prepNxt + kL1BC_PrepA),   Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
                    CopyNdToL1(L1(prepNxt + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    SetFlag<HardEvent::MTE3_V>(2);  // Track MatB0/MatB1 release for Stage 2A!

                    const uint32_t vnewNxtL1 = VnewL1Off(sb, nxt, true);
                    const uint32_t vdecNxtL1 = VdecL1Off(sb, nxt, true);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    if constexpr (UseQkL2) {
                        if (effHasPair && sub_ == 0U) {
                            // ZERO l2StageBfGm_ write! Directly emit Vnew[nxt] & Vdec[nxt] into L1!
                            CastFp32Rows128ToBf16VF(UbPtr<float>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DqHv),
                                                    UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt, true);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SyncMte3ToV();
                            PipeBarrier<PIPE_V>();
                            // Fuse Vdec (into NxtNz1) & Q_hat (into NxtQ + NxtNz0); barrier protects DqHv==NxtNz0!
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                            PipeBarrier<PIPE_V>();
                            ScaleBf16Rows128ToNdAndNzVF<true>(UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<float>(kNextQRstdUb),
                                                              UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                                              kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            // R11 Bubble-4 Fix: fine-grained MTE3_V(1) overlaps l2SharedQGm_ with ScaleKrawAndDo!
                            SetFlag<HardEvent::MTE3_V>(1);
                            DataCopy(l2SharedQGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_NxtQ), 4096U);
                            DataCopy(l2SharedQRstdGm_[qSlotNxt * 32U], Ub<float>(kNextQRstdUb), 32U);
                            WaitFlag<HardEvent::MTE3_V>(1);
                            ScaleKrawAndDoToPrep1NzVF(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                                UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U), UbPtr<float>(nxtSc + 256U),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                                t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz1));
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        } else if (effHasPair) {
                            // Symmetric split sub=1: 3 NZ slots (NxtNz0/1/2) -> ZERO full SyncMte3ToV stalls!
                            CastFp32Rows128ToBf16VF(UbPtr<float>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DqHv),
                                                    UbPtr<bfloat16_t>(kUbBC_NxtNz2), kBt, true);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz2));
                            SetFlag<HardEvent::MTE3_V>(3);  // Track NxtNz2 (Vnew) release
                            // Overlap Vdec (into NxtNz1) 100% with Vnew 8.25K MTE3!
                            PipeBarrier<PIPE_V>();
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SetFlag<HardEvent::MTE3_V>(1);  // Track NxtNz1 (Vdec) release
                            // Wait only Vnew (already done -> 0 stall!), overlap K+Kdec (NxtNz0/2) with Vdec MTE3!
                            WaitFlag<HardEvent::MTE3_V>(3);
                            PipeBarrier<PIPE_V>();
                            ScaleKAndKdecToNdNzVF<true>(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U),
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz2), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz2));
                            DataCopy(l2SharedKGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_Work0), 4096U);
                            DataCopy(l2SharedKRstdGm_[qSlotNxt * 32U], Ub<float>(kNextKRstdUb), 32U);
                            // Wait only Vdec (already done -> 0 stall!), overlap do_g (NxtNz1) with PrepK+l2SharedK MTE3!
                            WaitFlag<HardEvent::MTE3_V>(1);
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(nxtSc + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        } else {
                            // Unpaired head (G==1 or odd G tail): ZERO l2StageBfGm_, fuse Vdec+Q then K+Kdec+dO!
                            CastFp32Rows128ToBf16VF(UbPtr<float>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DqHv),
                                                    UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt, true);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SyncMte3ToV();
                            PipeBarrier<PIPE_V>();
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                            PipeBarrier<PIPE_V>();
                            ScaleBf16Rows128ToNdAndNzVF<true>(UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<float>(kNextQRstdUb),
                                                              UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                                              kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            DataCopy(l2SharedQGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_NxtQ), 4096U);
                            DataCopy(l2SharedQRstdGm_[qSlotNxt * 32U], Ub<float>(kNextQRstdUb), 32U);
                            SyncMte3ToV();
                            // NxtQ is now free -> use NxtNz2 for do_g -> ZERO intermediate SyncMte3ToV!
                            ScaleKAndKdecToNdNzVF<true>(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U),
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt);
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(nxtSc + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz2), t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz2));
                            DataCopy(l2SharedKGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_Work0), 4096U);
                            DataCopy(l2SharedKRstdGm_[qSlotNxt * 32U], Ub<float>(kNextKRstdUb), 32U);
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        }
                    } else {
                        CastFp32Rows128ToBf16VF(UbPtr<float>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DqHv),
                                                UbPtr<bfloat16_t>(kUbBC_NxtNz2), kBt, true);
                        SyncVToMte3();
                        CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz2));
                        PipeBarrier<PIPE_V>();
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                   UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                        SyncVToMte3();
                        CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                        SyncMte3ToV();
                        PipeBarrier<PIPE_V>();
                        PrepFusedBCPrep1NzV9VF(
                            UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                            UbPtr<float>(nxtSc + 512U), UbPtr<float>(nxtSc + 256U),
                            UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                            t_.scale, kBt);
                        SyncVToMte3();
                        CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                        CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz1));
                        AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                    }
                } else {
                    // V17 Recomp path: unified ping-pong Vnew/Vdec + cached k_rstd from Phase A + symmetric Q/K split!
                    const uint64_t nextVecSlot = (static_cast<uint64_t>(winHeadIdx) * t_.wSeg + nextLc) * kBt * kDim;
                    const uint32_t vnewNxtL1 = VnewL1Off(sb, nxt, true);
                    const uint32_t vdecNxtL1 = VdecL1Off(sb, nxt, true);

                    PipeBarrier<PIPE_V>();
                    PrepAbgFullVF(UbPtr<bfloat16_t>(kUbBC_MatB0), UbPtr<float>(nxtSc + 384U),
                                  UbPtr<bfloat16_t>(kUbBC_MatB1), kBt, -1.0f);
                    SyncVToMte2();
                    SyncMte3ToMte2();
                    DataCopy(Ub<bfloat16_t>(kUbBC_DqHv), vNewWinGm_[nextVecSlot], kBt * kDim);
                    LoadVec128Full(kUbBC_Work0, kGm_, si.batchIdx, hk, t_.HK, nextT0, kBt);
                    LoadVec128Full(kUbBC_Work1, doGm_, si.batchIdx, hv, t_.HV, nextT0, kBt);
                    SetFlag<HardEvent::MTE2_V>(0);

                    SyncVToMte3();
                    CopyNdToL1(L1(prepNxt + kL1BC_PrepA),   Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
                    CopyNdToL1(L1(prepNxt + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    SetFlag<HardEvent::MTE3_V>(2);

                    WaitFlag<HardEvent::MTE2_V>(0);
                    if constexpr (UseQkL2) {
                        if (effHasPair && sub_ == 0U) {
                            Nd32x128ToPaddedNzBf16VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SyncMte3ToV();
                            PipeBarrier<PIPE_V>();
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                            PipeBarrier<PIPE_V>();
                            L2NormRows128FastVF<true, true>(UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<bfloat16_t>(kUbBC_NxtQ),
                                                            UbPtr<float>(kNextQRstdUb), UbPtr<bfloat16_t>(kUbBC_NxtNz0), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            // R11 Bubble-4 Fix: fine-grained MTE3_V(1) overlaps l2SharedQGm_ with ScaleKrawAndDo!
                            SetFlag<HardEvent::MTE3_V>(1);
                            DataCopy(l2SharedQGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_NxtQ), 4096U);
                            DataCopy(l2SharedQRstdGm_[qSlotNxt * 32U], Ub<float>(kNextQRstdUb), 32U);
                            WaitFlag<HardEvent::MTE3_V>(1);
                            ScaleKrawAndDoToPrep1NzVF(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                                UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U), UbPtr<float>(nxtSc + 256U),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                                t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz1));
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        } else if (effHasPair) {
                            PackVnewAndScaleVdecToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                             UbPtr<bfloat16_t>(kUbBC_NxtNz2), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                                                             kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz2));
                            SetFlag<HardEvent::MTE3_V>(3);
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SetFlag<HardEvent::MTE3_V>(1);
                            WaitFlag<HardEvent::MTE3_V>(3);
                            PipeBarrier<PIPE_V>();
                            ScaleKAndKdecToNdNzVF<true>(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U),
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz2), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz2));
                            DataCopy(l2SharedKGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_Work0), 4096U);
                            DataCopy(l2SharedKRstdGm_[qSlotNxt * 32U], Ub<float>(kNextKRstdUb), 32U);
                            WaitFlag<HardEvent::MTE3_V>(1);
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(nxtSc + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        } else {
                            Nd32x128ToPaddedNzBf16VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            SyncMte3ToV();
                            PipeBarrier<PIPE_V>();
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), 1.0f, kBt);
                            PipeBarrier<PIPE_V>();
                            L2NormRows128FastVF<true, true>(UbPtr<bfloat16_t>(kUbBC_NxtQ), UbPtr<bfloat16_t>(kUbBC_NxtQ),
                                                            UbPtr<float>(kNextQRstdUb), UbPtr<bfloat16_t>(kUbBC_NxtNz0), kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepQ), Ub<bfloat16_t>(kUbBC_NxtNz0));
                            DataCopy(l2SharedQGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_NxtQ), 4096U);
                            DataCopy(l2SharedQRstdGm_[qSlotNxt * 32U], Ub<float>(kNextQRstdUb), 32U);
                            SyncMte3ToV();
                            ScaleKAndKdecToNdNzVF<true>(
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kNextKRstdUb), UbPtr<float>(nxtSc + 512U),
                                UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                UbPtr<bfloat16_t>(kUbBC_NxtNz1), kBt);
                            ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(nxtSc + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz2), t_.scale, kBt);
                            SyncVToMte3();
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                            CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz2));
                            DataCopy(l2SharedKGm_[qSlotNxt * 4096U], Ub<bfloat16_t>(kUbBC_Work0), 4096U);
                            DataCopy(l2SharedKRstdGm_[qSlotNxt * 32U], Ub<float>(kNextKRstdUb), 32U);
                            AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                        }
                    } else {
                        PackVnewAndScaleVdecToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<float>(nxtSc + 512U),
                                                         UbPtr<bfloat16_t>(kUbBC_NxtNz2), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                                                         kBt);
                        SyncVToMte3();
                        CopyPaddedNz32ToL1(L1(vnewNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz2));
                        CopyPaddedNz32ToL1(L1(vdecNxtL1), Ub<bfloat16_t>(kUbBC_NxtNz1));
                        SyncMte3ToV();
                        PipeBarrier<PIPE_V>();
                        PrepFusedBCPrep1NzV9VF(
                            UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                            UbPtr<float>(nxtSc + 512U), UbPtr<float>(nxtSc + 256U),
                            UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                            t_.scale, kBt);
                        SyncVToMte3();
                        CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                        CopyPaddedNz32ToL1(L1(prepNxt + kL1BC_PrepDog),  Ub<bfloat16_t>(kUbBC_NxtNz1));
                        AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                    }
                }
            }

            // ---- Stage 2A + StateUpdate + Stage 2B (ZERO stall on NextPrep tail MTE3!) ----
            AivWaitAic<PIPE_V>(kFlagC2V_1);
            if (hasNext) {
                WaitFlag<HardEvent::MTE3_V>(2);  // PrepA/PrepAbg 4K already done -> 0 stall!
            }
            ComputeDa0AndDsFullVF(UbPtr<float>(kUbBC_Mat0), UbPtr<float>(kUbBC_Mat1),
                                  UbPtr<float>(kUbBC_Ds0), UbPtr<float>(relG),
                                  UbPtr<bfloat16_t>(kUbBC_MatB0), UbPtr<bfloat16_t>(kUbBC_MatB1),
                                  t_.scale, clen);
            SyncVToMte3();
            CopyNdToL1(L1(sb + kL1BC_Da0), Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
            CopyNdToL1(L1(sb + kL1BC_Ds),  Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_0);

            // Overlap UpdateState (touches only StateF/StateB/Shared32) with NextPrep tail MTE3!
            UpdateStateBf16DeltaV8VF(UbPtr<float>(kUbBC_StateF), UbPtr<bfloat16_t>(kUbBC_StateB),
                                     UbPtr<bfloat16_t>(kUbBC_Shared32), UbPtr<float>(relGexp), clen);
            if (hasNext) {
                SyncMte3ToV();  // Ensure Work0 is released from NextPrep l2SharedK/l2StageBf before FinalizeDv!
            }
            FinalizeDvAndDbDg0Bf16V8VF(UbPtr<bfloat16_t>(kUbBC_Dvb), UbPtr<bfloat16_t>(kUbBC_Dkbg0),
                                       UbPtr<bfloat16_t>(kUbBC_V), UbPtr<bfloat16_t>(kUbBC_K),
                                       UbPtr<float>(relBeta), UbPtr<float>(relGexp), UbPtr<float>(relBg),
                                       UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(relDbv), UbPtr<float>(relDg0), clen);
            SyncVToMte3();
            StoreVec128Full(dvGm_, kUbBC_Work0, si.batchIdx, hv, t_.HV, t0, clen);

            // ---- Stage 3A + Stage 3B (+ in-kernel gate chain rule & dA_log/ddt_bias accum) ----
            AivWaitAic<PIPE_V>(kFlagC2V_2);
            ComputeDaAndAdaFullVF(UbPtr<float>(kUbBC_Mat0), UbPtr<float>(kUbBC_A2),
                                  UbPtr<float>(relG), UbPtr<float>(relBeta),
                                  UbPtr<bfloat16_t>(kUbBC_MatB0), UbPtr<float>(relDgAda), clen);
            SyncVToMte3();
            CopyNdToL1(L1(sb + kL1BC_Da0), Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_1);

            if (effDirectSingle) {
                SyncMte3ToV();
            }
            if constexpr (kFixedG1) {
                Stage3BFusedBCV9VF<true, UseQkL2>(
                    UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DkBase), UbPtr<bfloat16_t>(kUbBC_DkIntra),
                    UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relQRstd),
                    UbPtr<float>(relDg0), UbPtr<float>(relDgAda), UbPtr<float>(relStateTerm),
                    UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Shared32 + 16384U),
                    UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(relDgFinal), clen);
            } else if constexpr (kFixedG2) {
                Stage3BFusedBCV9VF<false, UseQkL2>(
                    UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DkBase), UbPtr<bfloat16_t>(kUbBC_DkIntra),
                    UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relQRstd),
                    UbPtr<float>(relDg0), UbPtr<float>(relDgAda), UbPtr<float>(relStateTerm),
                    UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Shared32 + 16384U),
                    UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(relDgFinal), clen);
            } else {
                if (effDirectSingle) {
                    Stage3BFusedBCV9VF<true, UseQkL2>(
                        UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DkBase), UbPtr<bfloat16_t>(kUbBC_DkIntra),
                        UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relQRstd),
                        UbPtr<float>(relDg0), UbPtr<float>(relDgAda), UbPtr<float>(relStateTerm),
                        UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Shared32 + 16384U),
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(relDgFinal), clen);
                } else {
                    Stage3BFusedBCV9VF<false, UseQkL2>(
                        UbPtr<bfloat16_t>(kUbBC_DqHv), UbPtr<bfloat16_t>(kUbBC_DkBase), UbPtr<bfloat16_t>(kUbBC_DkIntra),
                        UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relQRstd),
                        UbPtr<float>(relDg0), UbPtr<float>(relDgAda), UbPtr<float>(relStateTerm),
                        UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Shared32 + 16384U),
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(relDgFinal), clen);
                }
            }
            if (t_.useGateInKernel != 0U) {
                PipeBarrier<PIPE_V>();
                ApplyGateGradAndAccumVF(
                    UbPtr<float>(relDgFinal), UbPtr<float>(relGateStep), UbPtr<float>(relGateDeriv),
                    UbPtr<float>(relParamAcc), clen, t_.hasALog != 0U, t_.hasDtBias != 0U);
            }
            if (effHasPair && sub_ == 1U) {
                SyncVToMte3();
                DataCopy(l2ExchGm_[exchBase + 4096U], Ub<float>(kUbBC_Shared32), 4096U);
            }

            // ---- Stage 3C + Unblocked Next dH Upload + Fast L2 Pair Sync + Deferred HBM Writes ----
            AivWaitAic<PIPE_V>(kFlagC2V_3);
            if (hasNext) {
                SyncVToMte3();
                CopyNzToL1(L1(sb + kL1BC_Dh), Ub<bfloat16_t>(kUbBC_StateB), kDim, kDim);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
            }
            if constexpr (kFixedG1) {
                Stage3CSingleFlashV12VF<true, UseQkL2>(
                    UbPtr<bfloat16_t>(kUbBC_Dkbg0), UbPtr<bfloat16_t>(kUbBC_Dvb), UbPtr<bfloat16_t>(kUbBC_Dkbt),
                    UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                    UbPtr<float>(relBeta), UbPtr<float>(relBg), UbPtr<float>(relBetaDeriv), UbPtr<float>(relDbv),
                    UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<bfloat16_t>(kUbBC_Work1),
                    UbPtr<float>(relDbeta), clen);
            } else if constexpr (kFixedG2) {
                Stage3CSingleFlashV12VF<false, UseQkL2>(
                    UbPtr<bfloat16_t>(kUbBC_Dkbg0), UbPtr<bfloat16_t>(kUbBC_Dvb), UbPtr<bfloat16_t>(kUbBC_Dkbt),
                    UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                    UbPtr<float>(relBeta), UbPtr<float>(relBg), UbPtr<float>(relBetaDeriv), UbPtr<float>(relDbv),
                    UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<bfloat16_t>(kUbBC_Work1),
                    UbPtr<float>(relDbeta), clen);
            } else {
                if (effDirectSingle) {
                    Stage3CSingleFlashV12VF<true, UseQkL2>(
                        UbPtr<bfloat16_t>(kUbBC_Dkbg0), UbPtr<bfloat16_t>(kUbBC_Dvb), UbPtr<bfloat16_t>(kUbBC_Dkbt),
                        UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                        UbPtr<float>(relBeta), UbPtr<float>(relBg), UbPtr<float>(relBetaDeriv), UbPtr<float>(relDbv),
                        UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<bfloat16_t>(kUbBC_Work1),
                        UbPtr<float>(relDbeta), clen);
                } else {
                    Stage3CSingleFlashV12VF<false, UseQkL2>(
                        UbPtr<bfloat16_t>(kUbBC_Dkbg0), UbPtr<bfloat16_t>(kUbBC_Dvb), UbPtr<bfloat16_t>(kUbBC_Dkbt),
                        UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                        UbPtr<float>(relBeta), UbPtr<float>(relBg), UbPtr<float>(relBetaDeriv), UbPtr<float>(relDbv),
                        UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<bfloat16_t>(kUbBC_Work1),
                        UbPtr<float>(relDbeta), clen);
                }
            }

            if (effDirectSingle) {
                SyncVToMte3();
                StoreVec128Full(dqGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, clen);
                StoreVec128Full(dkGm_, kUbBC_Work1, si.batchIdx, hk, t_.HK, t0, clen);
                PipeBarrier<PIPE_V>();
                StoreScalar32Async<GT>(dGGm_, relDgFinal, kUbBC_Pad0, si.batchIdx, hv, t0, clen);
                StoreScalar32Async<BetaT>(dBetaGm_, relDbeta, kUbBC_Pad1, si.batchIdx, hv, t0, clen);
            } else if (effHasPair) {
                if (sub_ == 0U) {
                    SyncVToMte3();
                    DataCopy(l2ExchGm_[exchBase + 0U], Ub<float>(kUbBC_Shared32 + 16384U), 4096U);
                }
                AivSyncPairAfterMte3(kFlagPairExch);
                SyncVToMte2();
                if (sub_ == 0U) {
                    DataCopy(Ub<float>(kUbBC_Dvb), l2ExchGm_[exchBase + 4096U], 4096U);
                    if constexpr (MultiG) {
                        if (!effIsFirstGp) {
                            DataCopy(Ub<float>(kUbBC_DkBase), dqDkAccGm_[accBase + 0ULL], 4096U);
                        }
                    }
                    SyncMte2ToV();
                    if constexpr (!MultiG) {
                        SyncMte3ToV();
                        ReducePairAndL2NormV9VF<UseQkL2>(
                            UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb),
                            UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd),
                            UbPtr<bfloat16_t>(kUbBC_Work0), clen);
                        SyncVToMte3();
                        StoreVec128Full(dqGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, clen);
                    } else if (effIsLastGp) {
                        SyncMte3ToV();
                        if (effIsFirstGp) {
                            ReducePairAndL2NormV9VF<UseQkL2>(
                                UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb),
                                UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd),
                                UbPtr<bfloat16_t>(kUbBC_Work0), clen);
                        } else {
                            AccumPairFinalizeV11VF<UseQkL2>(
                                UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb), UbPtr<float>(kUbBC_DkBase),
                                UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd),
                                UbPtr<bfloat16_t>(kUbBC_Work0), clen);
                        }
                        SyncVToMte3();
                        StoreVec128Full(dqGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, clen);
                    } else {
                        if (effIsFirstGp) {
                            ReducePairStoreAccV11VF(UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb), clen);
                        } else {
                            AccumPairStoreAccV11VF(UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb),
                                                   UbPtr<float>(kUbBC_DkBase), clen);
                        }
                        SyncVToMte3();
                        DataCopy(dqDkAccGm_[accBase + 0ULL], Ub<float>(kUbBC_Shared32), 4096U);
                    }
                } else {
                    DataCopy(Ub<float>(kUbBC_Dvb), l2ExchGm_[exchBase + 0U], 4096U);
                    if constexpr (MultiG) {
                        if (!effIsFirstGp) {
                            DataCopy(Ub<float>(kUbBC_DkBase), dqDkAccGm_[accBase + 4096ULL], 4096U);
                        }
                    }
                    SyncMte2ToV();
                    if constexpr (!MultiG) {
                        SyncMte3ToV();
                        ReducePairAndL2NormV9VF<UseQkL2>(
                            UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_Dvb),
                            UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                            UbPtr<bfloat16_t>(kUbBC_Work1), clen);
                        SyncVToMte3();
                        StoreVec128Full(dkGm_, kUbBC_Work1, si.batchIdx, hk, t_.HK, t0, clen);
                    } else if (effIsLastGp) {
                        SyncMte3ToV();
                        if (effIsFirstGp) {
                            ReducePairAndL2NormV9VF<UseQkL2>(
                                UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_Dvb),
                                UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                                UbPtr<bfloat16_t>(kUbBC_Work1), clen);
                        } else {
                            AccumPairFinalizeV11VF<UseQkL2>(
                                UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_Dvb), UbPtr<float>(kUbBC_DkBase),
                                UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd),
                                UbPtr<bfloat16_t>(kUbBC_Work1), clen);
                        }
                        SyncVToMte3();
                        StoreVec128Full(dkGm_, kUbBC_Work1, si.batchIdx, hk, t_.HK, t0, clen);
                    } else {
                        if (effIsFirstGp) {
                            ReducePairStoreAccV11VF(UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_Dvb), clen);
                        } else {
                            AccumPairStoreAccV11VF(UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_Dvb),
                                                   UbPtr<float>(kUbBC_DkBase), clen);
                        }
                        SyncVToMte3();
                        DataCopy(dqDkAccGm_[accBase + 4096ULL], Ub<float>(kUbBC_Shared32 + 16384U), 4096U);
                    }
                }
                PipeBarrier<PIPE_V>();
                StoreScalar32Async<GT>(dGGm_, relDgFinal, kUbBC_Pad0, si.batchIdx, hv, t0, clen);
                StoreScalar32Async<BetaT>(dBetaGm_, relDbeta, kUbBC_Pad1, si.batchIdx, hv, t0, clen);
            } else {
                if constexpr (MultiG) {
                    SyncVToMte2();
                    DataCopy(Ub<float>(kUbBC_Dvb),    dqDkAccGm_[accBase + 0ULL],    4096U);
                    DataCopy(Ub<float>(kUbBC_DkBase), dqDkAccGm_[accBase + 4096ULL], 4096U);
                    SyncMte2ToV();
                    SyncMte3ToV();
                    AccumSingleFinalizeV11VF<UseQkL2>(
                        UbPtr<float>(kUbBC_Shared32), UbPtr<float>(kUbBC_Dvb),
                        UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(relQRstd), UbPtr<bfloat16_t>(kUbBC_Work0), clen);
                    AccumSingleFinalizeV11VF<UseQkL2>(
                        UbPtr<float>(kUbBC_Shared32 + 16384U), UbPtr<float>(kUbBC_DkBase),
                        UbPtr<bfloat16_t>(kUbBC_K), UbPtr<float>(relKRstd), UbPtr<bfloat16_t>(kUbBC_Work1), clen);
                    SyncVToMte3();
                    StoreVec128Full(dqGm_, kUbBC_Work0, si.batchIdx, hk, t_.HK, t0, clen);
                    StoreVec128Full(dkGm_, kUbBC_Work1, si.batchIdx, hk, t_.HK, t0, clen);
                    PipeBarrier<PIPE_V>();
                    StoreScalar32Async<GT>(dGGm_, relDgFinal, kUbBC_Pad0, si.batchIdx, hv, t0, clen);
                    StoreScalar32Async<BetaT>(dBetaGm_, relDbeta, kUbBC_Pad1, si.batchIdx, hv, t0, clen);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        SyncMte3ToV();
        SyncMte3ToMte2();

        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            AccumParamReduceToGm(hv, relParamAcc);
        }

        if (isFirstSeg) {
            StorePublicDh0Fp32(seqId, hv, kUbBC_StateF, kUbBC_Fp32Tmp64K);
        } else if (saveDhCarry) {
            SyncVToMte3();
            DataCopy(dhCarryGm_[carryBase], Ub<float>(kUbBC_StateF), 128U * 128U);
            SyncMte3ToV();
            SyncMte3ToMte2();
        }
    }

    // =========================================================================
    // Engine 3: Phase B-Lite Vector (Reverse Checkpoint-Only dH Recurrence,
    //           V-Split + Symmetric Q/K Split + ZERO intermediate SyncMte3ToV + Full Akk Prefetch into kUbBC_A2!)
    // =========================================================================
    __aicore__ inline void IssueBLitePrefetchAll(uint32_t scDst, const SeqInfo &si,
                                                 uint32_t hk, uint32_t hv, uint32_t c, uint32_t clen,
                                                 bool hasPair, uint32_t vOff = 0U, uint32_t vCols = kDim) const
    {
        const uint32_t t0 = si.bos + c * kBt;
        const uint64_t cacheRow = CalcCacheRow(si, hv, c, t_.HV);
        const bool effHasPair = kFixedG1 ? false : (kFixedG2 ? true : hasPair);
        const bool needOwnQ = (!effHasPair || sub_ == 0U);
        // R11 Bubble-3 Fix: kUbBC_A2 is idle throughout Phase B-Lite -> prefetch Akk here in parallel with Q/K/dO!
        DataCopy(Ub<float>(kUbBC_A2), akkGm_[cacheRow * 1024ULL], 1024U);
        if constexpr (DisableRecomp) {
            constexpr uint32_t kBlQRstdUb = kUbBC_Pad1 + 256U;
            constexpr uint32_t kBlKRstdUb = kUbBC_Pad1 + 512U;
            DataCopy(Ub<float>(scDst + 0U), gCumsumCacheGm_[cacheRow * 32ULL], 32U);
            DataCopy(Ub<float>(scDst + 128U), betaSigCacheGm_[cacheRow * 32ULL], 32U);
            if constexpr (UseQkL2) {
                if (needOwnQ) {
                    DataCopy(Ub<float>(kBlQRstdUb), qRstdCacheGm_[cacheRow * 32ULL], 32U);
                    LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
                }
                DataCopy(Ub<float>(kBlKRstdUb), kRstdCacheGm_[cacheRow * 32ULL], 32U);
            } else if (clen < kBt) {
                LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
            }
            LoadVec128Full(kUbBC_Work0, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
            LoadVecSliceFull(kUbBC_Work1, doGm_, si.batchIdx, hv, t_.HV, t0, clen, vOff, vCols);
        } else {
            IssueLoadScalar32<GT>(kUbBC_Pad0, gGm_, si.batchIdx, hv, t0, clen);
            IssueLoadScalar32<BetaT>(kUbBC_Pad1, betaGm_, si.batchIdx, hv, t0, clen);
            if constexpr (UseQkL2) {
                if (needOwnQ) {
                    LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
                }
            } else if (clen < kBt) {
                LoadVec128Full(kUbBC_Q, qGm_, si.batchIdx, hk, t_.HK, t0, clen);
            }
            LoadVec128Full(kUbBC_Work0, kGm_, si.batchIdx, hk, t_.HK, t0, clen);
            LoadVecSliceFull(kUbBC_Work1, doGm_, si.batchIdx, hv, t_.HV, t0, clen, vOff, vCols);
        }
    }

    __aicore__ inline void FinishBLitePrepFromUb(uint32_t scDst, uint32_t prepDst, uint32_t clen,
                                                 float aLogVal, float dtBiasVal, bool uploadTailDo,
                                                 bool hasPair, uint32_t vCols,
                                                 bool waitPrevPrepMte3, bool setPrepMte3Ev) const
    {
        const uint32_t sb = sub_ * kL1BC_Stride;
        const bool effHasPair = kFixedG1 ? false : (kFixedG2 ? true : hasPair);
        constexpr uint32_t relDummyRstd = kUbBC_Scalars + 2432U;

        SyncMte2ToV();
        if constexpr (DisableRecomp) {
            constexpr uint32_t kBlQRstdUb = kUbBC_Pad1 + 256U;
            constexpr uint32_t kBlKRstdUb = kUbBC_Pad1 + 512U;
            // Ultra-light B-Lite scalars: ZERO gGm read, ZERO softplus/Ln/Div/betaDeriv!
            ComputeBLiteCachedScalarsVF(
                UbPtr<float>(scDst + 0U), UbPtr<float>(scDst + 128U),
                UbPtr<float>(scDst + 256U), UbPtr<float>(scDst + 384U), UbPtr<float>(scDst + 512U), clen);
            if (waitPrevPrepMte3) {
                WaitFlag<HardEvent::MTE3_V>(1);
            }
            CastFp32Mat32ToBf16VF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(kUbBC_A2), clen);
            PipeBarrier<PIPE_V>();
            PrepAbgFullVF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(scDst + 384U),
                          UbPtr<bfloat16_t>(kUbBC_MatB1), clen, -1.0f);

            // ZERO intermediate SyncMte3ToV: kUbBC_TmpNz0 & kUbBC_TmpNz1 are idle throughout Phase B-Lite!
            if constexpr (UseQkL2) {
                if (effHasPair && sub_ == 0U) {
                    ScaleRows128ToPaddedNzOnlyVF(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(kBlQRstdUb),
                                                 UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    if (vCols == kDim) {
                        ScaleKrawAndDoToPrep1NzVF(
                            UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                            UbPtr<float>(kBlKRstdUb), UbPtr<float>(scDst + 512U), UbPtr<float>(scDst + 256U),
                            UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                            t_.scale, clen);
                    } else {
                        ScaleKrawToKdecNzOnlyVF(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kBlKRstdUb),
                                                UbPtr<float>(scDst + 512U), UbPtr<bfloat16_t>(kUbBC_NxtNz0), clen);
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepQ),    Ub<bfloat16_t>(kUbBC_TmpNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                } else if (effHasPair) {
                    ScaleKAndKdecToNdNzVF<false>(
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kBlKRstdUb), UbPtr<float>(scDst + 512U),
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                        UbPtr<bfloat16_t>(kUbBC_NxtNz1), clen);
                    if (vCols == kDim) {
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_TmpNz0), t_.scale, clen);
                    } else {
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_TmpNz0), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_TmpNz0), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                } else {
                    ScaleKAndKdecToNdNzVF<false>(
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(kBlKRstdUb), UbPtr<float>(scDst + 512U),
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                        UbPtr<bfloat16_t>(kUbBC_NxtNz1), clen);
                    ScaleRows128ToPaddedNzOnlyVF(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<float>(kBlQRstdUb),
                                                 UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    if (vCols == kDim) {
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_TmpNz1), t_.scale, clen);
                    } else {
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_TmpNz1), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepQ),    Ub<bfloat16_t>(kUbBC_TmpNz0));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_TmpNz1), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                }
            } else {
                if (uploadTailDo && clen < kBt) {
                    SyncVToMte3();
                    CopyNdToL1(L1(sb + kL1BC_Q),  Ub<bfloat16_t>(kUbBC_Q),     kBt, kDim);
                    CopyNdToL1(L1(sb + kL1BC_K),  Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    SyncMte3ToV();
                }
                if (vCols == kDim) {
                    PrepFusedBCPrep1NzV9VF(
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                        UbPtr<float>(scDst + 512U), UbPtr<float>(scDst + 256U),
                        UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                        t_.scale, clen);
                } else {
                    ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(scDst + 512U),
                                               UbPtr<bfloat16_t>(kUbBC_NxtNz0), 1.0f, clen);
                    ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, clen, vCols);
                }
                SyncVToMte3();
                CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1), vCols);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
            }
        } else {
            ConvertScalar32<GT>(scDst + 0U, kUbBC_Pad0, clen);
            ConvertScalar32<BetaT>(scDst + 128U, kUbBC_Pad1, clen);
            PipeBarrier<PIPE_V>();
            ComputeFlashGateScalarsLiteVF(
                UbPtr<float>(scDst + 0U), UbPtr<float>(scDst + 128U),
                UbPtr<float>(scDst + 256U), UbPtr<float>(scDst + 384U),
                UbPtr<float>(scDst + 512U),
                aLogVal, dtBiasVal, t_.useGateInKernel != 0U, t_.useBetaSigmoid != 0U,
                t_.allowNegEigval != 0U, clen);
            if (waitPrevPrepMte3) {
                WaitFlag<HardEvent::MTE3_V>(1);
            }
            CastFp32Mat32ToBf16VF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(kUbBC_A2), clen);
            PipeBarrier<PIPE_V>();
            PrepAbgFullVF(UbPtr<bfloat16_t>(kUbBC_MatB1), UbPtr<float>(scDst + 384U),
                          UbPtr<bfloat16_t>(kUbBC_MatB1), clen, -1.0f);
            if constexpr (UseQkL2) {
                if (effHasPair && sub_ == 0U) {
                    L2NormRows128FastVF<false, true>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_Q),
                                                     UbPtr<float>(relDummyRstd), UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    PipeBarrier<PIPE_V>();
                    L2NormKToKdecNzVF<false>(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(scDst + 512U),
                                             UbPtr<float>(relDummyRstd), UbPtr<bfloat16_t>(kUbBC_TmpNz1),
                                             UbPtr<bfloat16_t>(kUbBC_NxtNz0), clen);
                    if (vCols == kDim) {
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, clen);
                    } else {
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepQ),    Ub<bfloat16_t>(kUbBC_TmpNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                } else if (effHasPair) {
                    L2NormKToKdecNzVF<true>(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(scDst + 512U),
                                            UbPtr<float>(relDummyRstd), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                            UbPtr<bfloat16_t>(kUbBC_NxtNz1), clen);
                    if (vCols == kDim) {
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_TmpNz0), t_.scale, clen);
                    } else {
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_TmpNz0), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_TmpNz0), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                } else {
                    L2NormRows128FastVF<false, true>(UbPtr<bfloat16_t>(kUbBC_Q), UbPtr<bfloat16_t>(kUbBC_Q),
                                                     UbPtr<float>(relDummyRstd), UbPtr<bfloat16_t>(kUbBC_TmpNz0), clen);
                    PipeBarrier<PIPE_V>();
                    L2NormKToKdecNzVF<true>(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(scDst + 512U),
                                            UbPtr<float>(relDummyRstd), UbPtr<bfloat16_t>(kUbBC_NxtNz0),
                                            UbPtr<bfloat16_t>(kUbBC_NxtNz1), clen);
                    if (vCols == kDim) {
                        ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_TmpNz1), t_.scale, clen);
                    } else {
                        ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                       UbPtr<bfloat16_t>(kUbBC_TmpNz1), t_.scale, clen, vCols);
                    }
                    SyncVToMte3();
                    CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepQ),    Ub<bfloat16_t>(kUbBC_TmpNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepK),    Ub<bfloat16_t>(kUbBC_NxtNz0));
                    CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz1));
                    CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_TmpNz1), vCols);
                    if (uploadTailDo && clen < kBt) {
                        CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    }
                    AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
                }
            } else {
                if (uploadTailDo && clen < kBt) {
                    SyncVToMte3();
                    CopyNdToL1(L1(sb + kL1BC_Q),  Ub<bfloat16_t>(kUbBC_Q),     kBt, kDim);
                    CopyNdToL1(L1(sb + kL1BC_K),  Ub<bfloat16_t>(kUbBC_Work0), kBt, kDim);
                    CopyNdToL1(L1(sb + kL1BC_Do), Ub<bfloat16_t>(kUbBC_Work1), kBt, vCols);
                    SyncMte3ToV();
                }
                if (vCols == kDim) {
                    PrepFusedBCPrep1NzV9VF(
                        UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<bfloat16_t>(kUbBC_Work1),
                        UbPtr<float>(scDst + 512U), UbPtr<float>(scDst + 256U),
                        UbPtr<bfloat16_t>(kUbBC_NxtNz0), UbPtr<bfloat16_t>(kUbBC_NxtNz1),
                        t_.scale, clen);
                } else {
                    ScaleRows128ToPaddedNzV8VF(UbPtr<bfloat16_t>(kUbBC_Work0), UbPtr<float>(scDst + 512U),
                                               UbPtr<bfloat16_t>(kUbBC_NxtNz0), 1.0f, clen);
                    ScaleRowsSmallColsToPaddedNzVF(UbPtr<bfloat16_t>(kUbBC_Work1), UbPtr<float>(scDst + 256U),
                                                   UbPtr<bfloat16_t>(kUbBC_NxtNz1), t_.scale, clen, vCols);
                }
                SyncVToMte3();
                CopyNdToL1(L1(prepDst + kL1BC_PrepAbg), Ub<bfloat16_t>(kUbBC_MatB1), kBt, kBt);
                CopyPaddedNz32ToL1(L1(prepDst + kL1BC_PrepKdec), Ub<bfloat16_t>(kUbBC_NxtNz0));
                CopyPaddedNz32ColsToL1(L1(prepDst + kL1BC_PrepDog), Ub<bfloat16_t>(kUbBC_NxtNz1), vCols);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_2);
            }
        }
        if (setPrepMte3Ev) {
            SetFlag<HardEvent::MTE3_V>(1);
        }
    }

    __aicore__ inline void RunPhaseBLiteVec(uint32_t seqId, const SeqInfo &si, uint32_t hv,
                                            bool hasPair, uint32_t vSlice = 0U, uint32_t vCols = kDim)
    {
        if (si.numChunks <= t_.wSeg) {
            return;
        }
        const uint32_t sb = sub_ * kL1BC_Stride;
        const uint32_t hk = hv / t_.G;
        const uint32_t vOff = vSlice * vCols;
        const uint32_t stateElems = 128U * vCols;
        const uint64_t sliceOff = static_cast<uint64_t>(vSlice) * static_cast<uint64_t>(stateElems);
        const float aLogVal = ReadALog(hv);
        const float dtBiasVal = ReadDtBias(hv);
        const uint32_t steps = si.numChunks - t_.wSeg;
        bool pendingCarryMte3 = false;

        LoadPublicStateFp32(dhtGm_, seqId, hv, kUbBC_StateF, kUbBC_StateB, kUbBC_Fp32Tmp64K, vOff, vCols);

        // Prologue: stage c0 = numChunks - 1 into Prep[0] -> V2C_2 + dH_nz -> V2C_0
        {
            const uint32_t c0 = si.numChunks - 1U;
            const uint32_t t0 = si.bos + c0 * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            SyncVToMte2();
            SyncMte3ToMte2();
            IssueBLitePrefetchAll(kUbBC_Scalars, si, hk, hv, c0, clen, hasPair, vOff, vCols);
            FinishBLitePrepFromUb(kUbBC_Scalars, sb + kL1BC_PrepBase, clen, aLogVal, dtBiasVal, true, hasPair, vCols,
                                  false, steps > 1U);
            CopyNzToL1(L1(sb + kL1BC_Dh), Ub<bfloat16_t>(kUbBC_StateB), kDim, vCols);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
        }

        for (uint32_t step = 0U; step < steps; ++step) {
            const uint32_t cur = step & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t curSc = (cur == 0U) ? kUbBC_Scalars : kUbBC_NextSc;
            const uint32_t nxtSc = (cur == 0U) ? kUbBC_NextSc  : kUbBC_Scalars;
            const uint32_t c = si.numChunks - 1U - step;
            const uint32_t t0 = si.bos + c * kBt;
            const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
            const bool hasNext = (step + 1U < steps);

            // Early prefetch ALL next chunk inputs (Akk->A2 + scalars + Q + K + dO) BEFORE C2V_0 (100% overlapped with AIC R1!)
            if (hasNext) {
                SyncVToMte2();
                if (step == 0U && clen < kBt) {
                    SyncMte3ToMte2();  // Protect Prologue tail MTE3 reading Q/Work0/Work1
                }
                IssueBLitePrefetchAll(nxtSc, si, hk, hv, c - 1U, kBt, hasPair, vOff, vCols);
            }

            AivWaitAic<PIPE_V>(kFlagC2V_0);
            ComputePLocalFullVF(UbPtr<float>(kUbBC_Kq), UbPtr<float>(curSc + 0U),
                                UbPtr<bfloat16_t>(kUbBC_MatB0), t_.scale, clen);
            SyncVToMte3();
            CopyNdToL1(L1(sb + kL1BC_Plocal), Ub<bfloat16_t>(kUbBC_MatB0), kBt, kBt);
            AivSignalAic<PIPE_MTE3>(kFlagV2C_1);

            if (hasNext) {
                const bool hasNext2 = (step + 2U < steps);
                FinishBLitePrepFromUb(nxtSc, sb + kL1BC_PrepBase + nxt * kL1BC_PrepStride, kBt,
                                      aLogVal, dtBiasVal, false, hasPair, vCols, true, hasNext2);
            }

            AivWaitAic<PIPE_V>(kFlagC2V_1);
            // R11 Bubble-3 Fix: NO SyncMte3ToV() here! Prep MTE3 (26-42K) overlaps 100% with UpdateState!
            if (pendingCarryMte3) {
                WaitFlag<HardEvent::MTE3_V>(2);
                pendingCarryMte3 = false;
            }
            UpdateStateBf16DeltaV8VF(UbPtr<float>(kUbBC_StateF), UbPtr<bfloat16_t>(kUbBC_StateB),
                                     UbPtr<bfloat16_t>(kUbBC_Shared32), UbPtr<float>(curSc + 256U), clen, stateElems);
            SyncVToMte3();
            if (hasNext) {
                CopyNzToL1(L1(sb + kL1BC_Dh), Ub<bfloat16_t>(kUbBC_StateB), kDim, vCols);
                AivSignalAic<PIPE_MTE3>(kFlagV2C_0);
            }
            if ((c % t_.wSeg) == 0U) {
                const uint32_t ckptSeg = c / t_.wSeg - 1U;
                const uint64_t ckptBase =
                    ((static_cast<uint64_t>(seqId) * t_.HV + hv) * t_.maxCkptPerHead + ckptSeg) * 16384ULL;
                DataCopy(dhCarryGm_[ckptBase + sliceOff], Ub<float>(kUbBC_StateF), stateElems);
                SetFlag<HardEvent::MTE3_V>(2);
                pendingCarryMte3 = true;
            }
        }
        if (pendingCarryMte3) {
            WaitFlag<HardEvent::MTE3_V>(2);
        }
        SyncMte3ToV();
        SyncMte3ToMte2();
    }

    // =========================================================================
    // Mode 2: Concurrent-Checkpoint (V-Split Parallel!) + Segment-Parallel Fused(B+C)
    // =========================================================================
    __aicore__ inline void ProcessSegParallel()
    {
        const uint32_t gpCnt = (t_.G >= 2U) ? ((t_.G + 1U) / 2U) : 1U;
        const uint32_t pairsPerSeq = (t_.G >= 2U) ? (t_.HK * gpCnt) : ((t_.HK + 1U) / 2U);
        const uint32_t totalPairs = t_.numSeqs * pairsPerSeq;
        const uint32_t vSplitB = ((t_.p12VSplit & 0xFFFFU) > 0U) ? (t_.p12VSplit & 0xFFFFU) : 1U;
        const uint32_t vSplitA = ((t_.p12VSplit >> 16U) > 0U) ? (t_.p12VSplit >> 16U) : vSplitB;
        const uint32_t totalB = totalPairs * vSplitB;
        const uint32_t totalA = DisableRecomp ? 0U : (totalPairs * vSplitA);
        const uint32_t totalP12 = totalB + totalA;
        const uint32_t numRoundsP12 = (totalP12 + t_.coreNum - 1U) / t_.coreNum;
        const uint32_t winH = coreId_ * 2U + sub_;

        for (uint32_t r = 0U; r < numRoundsP12; ++r) {
            const uint32_t tIdx = GetSerpentineTaskIdx(r, coreId_, t_.coreNum);
            if (tIdx >= totalP12) {
                continue;
            }
            const bool isPhaseA = (!DisableRecomp && tIdx >= totalB);
            const uint32_t localIdx = isPhaseA ? (tIdx - totalB) : tIdx;
            const uint32_t vSlice = localIdx / totalPairs;
            const uint32_t pGlobal = localIdx % totalPairs;
            const uint32_t vCols = kDim / (isPhaseA ? vSplitA : vSplitB);
            const uint32_t seqId = pGlobal / pairsPerSeq;
            const uint32_t pLocal = pGlobal % pairsPerSeq;

            SeqInfo si;
            GetSeqInfo(seqId, t_, seqMetaGm_, si);
            const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;

            uint32_t hv = 0U;
            bool active = false;
            bool hasPair = false;
            if (t_.G >= 2U) {
                const uint32_t hk = pLocal / gpCnt;
                const uint32_t gp = (pLocal % gpCnt) * 2U;
                const uint32_t g = gp + sub_;
                active = (g < t_.G);
                hasPair = (gp + 1U < t_.G);
                hv = hk * t_.G + g;
            } else {
                hv = pLocal * 2U + sub_;
                active = (hv < t_.HK);
                hasPair = false;
            }
            if (active) {
                if (!isPhaseA && vSlice == 0U) {
                    ZeroPaddingTail(si, hv);
                }
                if (si.numChunks == 0U) {
                    if (!isPhaseA && vSlice == 0U) {
                        HandleSingleEmptyHeadDh0(seqId, hv);
                    }
                } else if (numSegs > 1U) {
                    if constexpr (!DisableRecomp) {
                        if (isPhaseA) {
                            const uint32_t cEndA = (numSegs - 1U) * t_.wSeg + 1U;
                            const uint32_t ckptHead = seqId * t_.HV + hv;
                            RunPhaseAVec(seqId, si, hv, winH, 0U, cEndA, true, 1U, t_.wSeg,
                                         si.numChunks, si.numChunks, false, 0U, ckptHead, vSlice, vCols, hasPair);
                        } else {
                            RunPhaseBLiteVec(seqId, si, hv, hasPair, vSlice, vCols);
                        }
                    } else {
                        RunPhaseBLiteVec(seqId, si, hv, hasPair, vSlice, vCols);
                    }
                }
            }
            if (numRoundsP12 > 1U && numSegs > 1U) {
                LocalCoreBarrier();
            }
        }

        SyncAllCrossAicAiv();

        const uint32_t totalSegSlots = CountTotalSegSlots(t_, seqMetaGm_);
        if (totalSegSlots == 0U) {
            return;
        }

        if constexpr (!kFixedG1) {
            if (kKnownGe2 || t_.G >= 2U) {
                const uint32_t totalSegTasks = totalSegSlots * t_.HK;
                const uint32_t numRounds3 = (totalSegTasks + t_.coreNum - 1U) / t_.coreNum;
                for (uint32_t r = 0U; r < numRounds3; ++r) {
                    const uint32_t task = GetSerpentineTaskIdx(r, coreId_, t_.coreNum);
                    if (task >= totalSegTasks) {
                        continue;
                    }
                    const uint32_t slot = task / t_.HK;
                    const uint32_t hk = task % t_.HK;
                    uint32_t seqId = 0U, segIdx = 0U, numSegs = 0U;
                    SeqInfo si;
                    LocateSegSlot(slot, t_, seqMetaGm_, seqId, segIdx, si, numSegs);
                    const uint32_t segStart = segIdx * t_.wSeg;
                    const uint32_t segChunks =
                        (segStart + t_.wSeg <= si.numChunks) ? t_.wSeg : (si.numChunks - segStart);
                    for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                        const bool has1 = (gp + 1U < t_.G);
                        const bool isFirstGp = (gp == 0U);
                        const bool isLastGp = (gp + (has1 ? 2U : 1U) >= t_.G);
                        const uint32_t g = gp + sub_;
                        if (g < t_.G) {
                            const uint32_t hv = hk * t_.G + g;
                            const uint32_t ckptHead = seqId * t_.HV + hv;
                            const uint32_t carryIdx = ckptHead * t_.maxCkptPerHead + segIdx;
                            if constexpr (!DisableRecomp) {
                                RunPhaseAVec(seqId, si, hv, winH, segStart, segStart + segChunks,
                                             false, 1U, t_.wSeg, segStart, segStart + segChunks,
                                             segIdx > 0U, segIdx, ckptHead, 0U, kDim, has1);
                                LocalCoreBarrier();
                            }
                            if constexpr (kFixedG2) {
                                RunFusedBCVec<false>(seqId, si, hv, winH, carryIdx, segStart, segChunks,
                                                     segIdx == numSegs - 1U, segIdx == 0U, true, true, true, false);
                            } else if constexpr (kFixedMultiG) {
                                RunFusedBCVec<true>(seqId, si, hv, winH, carryIdx, segStart, segChunks,
                                                    segIdx == numSegs - 1U, segIdx == 0U, has1, isFirstGp, isLastGp, false);
                            } else {
                                if (t_.G <= 2U) {
                                    RunFusedBCVec<false>(seqId, si, hv, winH, carryIdx, segStart, segChunks,
                                                         segIdx == numSegs - 1U, segIdx == 0U, has1, true, true, false);
                                } else {
                                    RunFusedBCVec<true>(seqId, si, hv, winH, carryIdx, segStart, segChunks,
                                                        segIdx == numSegs - 1U, segIdx == 0U, has1, isFirstGp, isLastGp, false);
                                }
                            }
                        }
                        if constexpr (!kFixedG2) {
                            if (t_.G > 2U) {
                                LocalCoreBarrier();
                            }
                        }
                    }
                }
                return;
            }
        }
        if constexpr (!kKnownGe2) {
            const uint32_t pairsPerSlot = (t_.HK + 1U) / 2U;
            const uint32_t totalSegPairs = totalSegSlots * pairsPerSlot;
            const uint32_t numRounds3 = (totalSegPairs + t_.coreNum - 1U) / t_.coreNum;
            for (uint32_t r = 0U; r < numRounds3; ++r) {
                const uint32_t pairTask = GetSerpentineTaskIdx(r, coreId_, t_.coreNum);
                if (pairTask >= totalSegPairs) {
                    continue;
                }
                const uint32_t slot = pairTask / pairsPerSlot;
                const uint32_t pLocal = pairTask % pairsPerSlot;
                const uint32_t hk = pLocal * 2U + sub_;
                if (hk < t_.HK) {
                    uint32_t seqId = 0U, segIdx = 0U, numSegs = 0U;
                    SeqInfo si;
                    LocateSegSlot(slot, t_, seqMetaGm_, seqId, segIdx, si, numSegs);
                    const uint32_t segStart = segIdx * t_.wSeg;
                    const uint32_t segChunks =
                        (segStart + t_.wSeg <= si.numChunks) ? t_.wSeg : (si.numChunks - segStart);
                    const uint32_t ckptHead = seqId * t_.HV + hk;
                    const uint32_t carryIdx = ckptHead * t_.maxCkptPerHead + segIdx;
                    if constexpr (!DisableRecomp) {
                        RunPhaseAVec(seqId, si, hk, winH, segStart, segStart + segChunks,
                                     false, 1U, t_.wSeg, segStart, segStart + segChunks,
                                     segIdx > 0U, segIdx, ckptHead);
                        LocalCoreBarrier();
                    }
                    RunFusedBCVec<false>(seqId, si, hk, winH, carryIdx, segStart, segChunks,
                                         segIdx == numSegs - 1U, segIdx == 0U, false, true, true, false);
                }
                if ((t_.HK & 1U) != 0U) {
                    LocalCoreBarrier();
                }
            }
        }
    }

    // =========================================================================
    // Mode 1: Per-Core Zero-SyncAll Fused (G >= 2 & G == 1)
    // =========================================================================
    __aicore__ inline void ProcessPerCoreMultiG()
    {
        const uint32_t totalTasks = t_.numSeqs * t_.HK;
        const uint32_t winH = coreId_ * 2U + sub_;

        uint32_t seqOrder[kMaxLptSeqs];
        bool useLpt = false;
        BuildLptSeqOrder(t_, seqMetaGm_, seqOrder, useLpt);

        const uint32_t numRounds = (totalTasks + t_.coreNum - 1U) / t_.coreNum;
        for (uint32_t roundIdx = 0U; roundIdx < numRounds; ++roundIdx) {
            const uint32_t task = GetSerpentineTaskIdx(roundIdx, coreId_, t_.coreNum);
            if (task >= totalTasks) {
                continue;
            }
            const uint32_t sOrd = task / t_.HK;
            const uint32_t seqId = useLpt ? seqOrder[sOrd] : sOrd;
            const uint32_t hk = task % t_.HK;
            SeqInfo si;
            GetSeqInfo(seqId, t_, seqMetaGm_, si);
            if (si.numChunks == 0U) {
                for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                    const uint32_t g = gp + sub_;
                    if (g < t_.G) {
                        const uint32_t hv = hk * t_.G + g;
                        ZeroPaddingTail(si, hv);
                        HandleSingleEmptyHeadDh0(seqId, hv);
                    }
                }
                continue;
            }

            const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;
            const uint32_t ckptStride = (!DisableRecomp && numSegs > 1U && t_.maxCkptPerHead > 0U)
                                            ? ((numSegs + t_.maxCkptPerHead - 1U) / t_.maxCkptPerHead)
                                            : 1U;
            const uint32_t firstSegLen = (numSegs > 1U) ? (si.numChunks - (numSegs - 1U) * t_.wSeg) : si.numChunks;

            if constexpr (!DisableRecomp) {
                if (numSegs > 1U) {
                    uint32_t lastStart = 0U, lastLen = 0U;
                    ComputeFusedSegSpan(si.numChunks, t_.wSeg, numSegs - 1U, lastStart, lastLen);
                    for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                        const bool has1 = (gp + 1U < t_.G);
                        const uint32_t g = gp + sub_;
                        if (g < t_.G) {
                            const uint32_t hv = hk * t_.G + g;
                            const uint32_t ckptHead = coreId_ * t_.G + g;
                            const uint32_t wStart = (t_.G <= 2U) ? lastStart : si.numChunks;
                            RunPhaseAVec(seqId, si, hv, winH, 0U, si.numChunks, true, ckptStride, firstSegLen,
                                         wStart, si.numChunks, false, 0U, ckptHead, 0U, kDim, has1);
                        }
                    }
                    if (t_.G > 2U) {
                        LocalCoreBarrier();
                    }
                }
            }

            for (int32_t seg = static_cast<int32_t>(numSegs) - 1; seg >= 0; --seg) {
                const uint32_t segU = static_cast<uint32_t>(seg);
                uint32_t segStart = 0U, segChunks = 0U;
                ComputeFusedSegSpan(si.numChunks, t_.wSeg, segU, segStart, segChunks);

                for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                    const bool has1 = (gp + 1U < t_.G);
                    const bool isFirstGp = (gp == 0U);
                    const bool isLastGp = (gp + (has1 ? 2U : 1U) >= t_.G);
                    const uint32_t g = gp + sub_;
                    if (g < t_.G) {
                        const uint32_t hv = hk * t_.G + g;
                        const uint32_t carryHead = coreId_ * t_.G + g;
                        if constexpr (!DisableRecomp) {
                            const bool alreadyFilled = (numSegs > 1U && segU == numSegs - 1U && gp + 2U >= t_.G && gp == 0U);
                            if (!alreadyFilled) {
                                const uint32_t ckptSeg = (segU == 0U) ? 0U : ((segU / ckptStride) * ckptStride);
                                uint32_t fwdStart = 0U, dummy = 0U;
                                ComputeFusedSegSpan(si.numChunks, t_.wSeg, ckptSeg, fwdStart, dummy);
                                const uint32_t fwdEnd = segStart + segChunks;
                                RunPhaseAVec(seqId, si, hv, winH, fwdStart, fwdEnd, false, ckptStride, firstSegLen,
                                             segStart, fwdEnd, ckptSeg > 0U, ckptSeg / ckptStride, carryHead,
                                             0U, kDim, has1);
                            }
                            LocalCoreBarrier();
                        }
                        if constexpr (kFixedG2) {
                            RunFusedBCVec<false>(seqId, si, hv, winH, carryHead, segStart, segChunks,
                                                 segU == numSegs - 1U, segU == 0U, true, true, true);
                        } else if constexpr (kFixedMultiG) {
                            RunFusedBCVec<true>(seqId, si, hv, winH, carryHead, segStart, segChunks,
                                                segU == numSegs - 1U, segU == 0U, has1, isFirstGp, isLastGp);
                        } else {
                            if (t_.G <= 2U) {
                                RunFusedBCVec<false>(seqId, si, hv, winH, carryHead, segStart, segChunks,
                                                     segU == numSegs - 1U, segU == 0U, has1, true, true);
                            } else {
                                RunFusedBCVec<true>(seqId, si, hv, winH, carryHead, segStart, segChunks,
                                                    segU == numSegs - 1U, segU == 0U, has1, isFirstGp, isLastGp);
                            }
                        }
                        if (segU == 0U) {
                            ZeroPaddingTail(si, hv);
                        }
                    }
                    if constexpr (!kFixedG2) {
                        if (t_.G > 2U) {
                            LocalCoreBarrier();
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void ProcessPerCoreG1()
    {
        const uint32_t totalTasks = t_.numSeqs * t_.HK;
        const uint32_t totalPairs = (totalTasks + 1U) / 2U;
        const uint32_t winH = coreId_ * 2U + sub_;

        uint32_t seqOrder[kMaxLptSeqs];
        bool useLpt = false;
        BuildLptSeqOrder(t_, seqMetaGm_, seqOrder, useLpt);

        const uint32_t numRounds = (totalPairs + t_.coreNum - 1U) / t_.coreNum;
        for (uint32_t roundIdx = 0U; roundIdx < numRounds; ++roundIdx) {
            const uint32_t p = GetSerpentineTaskIdx(roundIdx, coreId_, t_.coreNum);
            if (p >= totalPairs) {
                continue;
            }
            const uint32_t tIdx = p * 2U + sub_;
            if (tIdx >= totalTasks) {
                continue;
            }
            const uint32_t sOrd = tIdx / t_.HK;
            const uint32_t seqId = useLpt ? seqOrder[sOrd] : sOrd;
            const uint32_t hk = tIdx % t_.HK;
            SeqInfo si;
            GetSeqInfo(seqId, t_, seqMetaGm_, si);
            if (si.numChunks == 0U) {
                ZeroPaddingTail(si, hk);
                HandleSingleEmptyHeadDh0(seqId, hk);
                continue;
            }
            const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;
            const uint32_t ckptStride = (!DisableRecomp && numSegs > 1U && t_.maxCkptPerHead > 0U)
                                            ? ((numSegs + t_.maxCkptPerHead - 1U) / t_.maxCkptPerHead)
                                            : 1U;
            const uint32_t firstSegLen = (numSegs > 1U) ? (si.numChunks - (numSegs - 1U) * t_.wSeg) : si.numChunks;

            if constexpr (!DisableRecomp) {
                if (numSegs > 1U) {
                    uint32_t lastStart = 0U, lastLen = 0U;
                    ComputeFusedSegSpan(si.numChunks, t_.wSeg, numSegs - 1U, lastStart, lastLen);
                    RunPhaseAVec(seqId, si, hk, winH, 0U, si.numChunks, true, ckptStride, firstSegLen,
                                 lastStart, si.numChunks, false, 0U);
                }
            }
            for (int32_t seg = static_cast<int32_t>(numSegs) - 1; seg >= 0; --seg) {
                const uint32_t segU = static_cast<uint32_t>(seg);
                uint32_t segStart = 0U, segChunks = 0U;
                ComputeFusedSegSpan(si.numChunks, t_.wSeg, segU, segStart, segChunks);
                if constexpr (!DisableRecomp) {
                    if (numSegs == 1U || segU < numSegs - 1U) {
                        const uint32_t ckptSeg = (segU == 0U) ? 0U : ((segU / ckptStride) * ckptStride);
                        uint32_t fwdStart = 0U, dummy = 0U;
                        ComputeFusedSegSpan(si.numChunks, t_.wSeg, ckptSeg, fwdStart, dummy);
                        const uint32_t fwdEnd = segStart + segChunks;
                        RunPhaseAVec(seqId, si, hk, winH, fwdStart, fwdEnd, false, ckptStride, firstSegLen,
                                     segStart, fwdEnd, ckptSeg > 0U, ckptSeg / ckptStride);
                    }
                    LocalCoreBarrier();
                }
                RunFusedBCVec<false>(seqId, si, hk, winH, winH, segStart, segChunks,
                                     segU == numSegs - 1U, segU == 0U, false, true, true);
                if (segU == 0U) {
                    ZeroPaddingTail(si, hk);
                }
            }
        }
    }

    FlashGdnGradTilingData t_{};
    OnChipBuffer buf_{};
    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, doGm_;
    GlobalTensor<GT> gGm_, dGGm_;
    GlobalTensor<BetaT> betaGm_, dBetaGm_;
    GlobalTensor<float> dhtGm_, akkGm_, initStateGm_;
    GlobalTensor<float> chunkStatesGm_, vNewCacheGm_;
    GlobalTensor<float> gCumsumCacheGm_, qRstdCacheGm_, kRstdCacheGm_, betaSigCacheGm_;
    GlobalTensor<float> aLogGm_, dtBiasGm_;
    GlobalTensor<int64_t> seqMetaGm_;
    GlobalTensor<bfloat16_t> dqGm_, dkGm_, dvGm_;
    GlobalTensor<float> dh0Gm_, dALogGm_, dDtBiasGm_;
    GlobalTensor<bfloat16_t> hWinGm_, vNewWinGm_, hCkptGm_, l2SharedQGm_, l2SharedKGm_, l2StageBfGm_;
    GlobalTensor<float> dqDkAccGm_, l2ExchGm_, l2SharedQRstdGm_, l2SharedKRstdGm_, l2StageRstdGm_, dhCarryGm_, scalarWinGm_, paramReduceGm_;
    uint32_t coreId_{0};
    uint32_t sub_{0};
};

}  // namespace GdnBwd32

#endif  // FLASH_GDN_GRAD_VECTOR_H
