/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef FLASH_GDN_GRAD_CUBE_H
#define FLASH_GDN_GRAD_CUBE_H

#include "flash_gdn_grad_common.h"

namespace GdnBwd32 {

using namespace AscendC;

template <bool DisableRecomp, bool IsMode2, bool UseQkL2, GvaMode Gva>
class FlashGdnGradCube {
public:
    __aicore__ inline void Init(const FlashGdnGradTilingData &tiling,
                                GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR doGm,
                                GM_ADDR seqMetaGm, GM_ADDR workspaceGm)
    {
        t_ = tiling;
        coreId_ = static_cast<uint32_t>(GetBlockIdx());
        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qGm));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kGm));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vGm));
        doGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(doGm));

        if (t_.hasSeqMeta != 0U && seqMetaGm != nullptr) {
            seqMetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(seqMetaGm));
        }

        if constexpr (!DisableRecomp) {
            auto *wsBase = reinterpret_cast<__gm__ uint8_t *>(workspaceGm);
            vNewWinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wsBase + t_.offVnewWin));
        } else {
            (void)workspaceGm;
        }

        l0A_[0] = buf_.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(0);
        l0A_[1] = buf_.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(32 * 1024);
        l0B_[0] = buf_.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(0);
        l0B_[1] = buf_.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(32 * 1024);
        l0C_[0] = buf_.GetBuffer<BufferType::ASCEND_L0C, float>(0);
        l0C_[1] = buf_.GetBuffer<BufferType::ASCEND_L0C, float>(64 * 1024);
    }

    __aicore__ inline void Process()
    {
        if (t_.T == 0U) {
            if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
                AscendC::SyncAll<false>();
            }
            return;
        }
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_MTE1>(2);
        SetFlag<HardEvent::M_MTE1>(3);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::MTE1_MTE2>(2);
        SetFlag<HardEvent::MTE1_MTE2>(3);
        slot_ = 0U;

        if constexpr (IsMode2) {
            ProcessSegParallel();
        } else if constexpr (Gva == GvaMode::kG1) {
            ProcessPerCoreG1();
        } else if constexpr (Gva == GvaMode::kG2 || Gva == GvaMode::kMultiG) {
            ProcessPerCoreMultiG();
        } else {
            if (t_.G >= 2U) {
                ProcessPerCoreMultiG();
            } else {
                ProcessPerCoreG1();
            }
        }

        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::M_MTE1>(2);
        WaitFlag<HardEvent::M_MTE1>(3);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        WaitFlag<HardEvent::MTE1_MTE2>(3);

        if (t_.hasALog != 0U || t_.hasDtBias != 0U) {
            AscendC::SyncAll<false>();
        }
    }

private:
    __aicore__ inline LocalTensor<bfloat16_t> L1(uint32_t off) const
    {
        return buf_.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(off);
    }

    __aicore__ inline LocalTensor<float> UbF(uint32_t off) const
    {
        return buf_.GetBuffer<BufferType::ASCEND_UB, float>(off);
    }

    __aicore__ inline LocalTensor<bfloat16_t> UbB(uint32_t off) const
    {
        return buf_.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(off);
    }

    __aicore__ inline uint64_t SeqOrHeadOff(uint32_t batchIdx, uint32_t headIdx, uint32_t numHeads,
                                            uint32_t t0) const
    {
        if (t_.seqMajor != 0U) {
            return ((static_cast<uint64_t>(batchIdx) * t_.T + t0) * numHeads + headIdx) * kDim;
        }
        return ((static_cast<uint64_t>(batchIdx) * numHeads + headIdx) * t_.T + t0) * kDim;
    }

    __aicore__ inline void SyncAllCrossAicAiv() const
    {
        AscendC::SyncAll<false>();
        AicWaitAiv<PIPE_MTE2>(0U, kFlagV2C_3);
        AicWaitAiv<PIPE_MTE2>(1U, kFlagV2C_3);
        AicSignalAiv<PIPE_FIX>(0U, kFlagC2V_3);
        AicSignalAiv<PIPE_FIX>(1U, kFlagC2V_3);
    }

    __aicore__ inline void LocalCoreBarrier(bool has1) const
    {
        AicWaitAiv<PIPE_MTE2>(0U, kFlagV2C_3);
        if (has1) {
            AicWaitAiv<PIPE_MTE2>(1U, kFlagV2C_3);
        }
        AicSignalAiv<PIPE_FIX>(0U, kFlagC2V_3);
        if (has1) {
            AicSignalAiv<PIPE_FIX>(1U, kFlagC2V_3);
        }
    }

    // =========================================================================
    // Core Cube Primitives
    // =========================================================================
    __aicore__ inline void GemmToUb(uint32_t l1AOff, uint32_t l1BOff, uint32_t ubDstOff,
                                    int32_t m, int32_t n, int32_t k,
                                    bool transA, bool transB, uint8_t subBlk)
    {
        const uint32_t s = slot_;
        slot_ ^= 1U;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1AOff), l0A_[s], m, k, transA);
        LoadL1ToL0B(L1(l1BOff), l0B_[s], n, k, transB);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], m, n, k, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeFp32Ub(UbF(ubDstOff), l0C_[s], m, n, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmToUbBf16(uint32_t l1AOff, uint32_t l1BOff, uint32_t ubDstOff,
                                        int32_t m, int32_t n, int32_t k,
                                        bool transA, bool transB, uint8_t subBlk)
    {
        const uint32_t s = slot_;
        slot_ ^= 1U;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1AOff), l0A_[s], m, k, transA);
        LoadL1ToL0B(L1(l1BOff), l0B_[s], n, k, transB);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], m, n, k, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16Ub(UbB(ubDstOff), l0C_[s], m, n, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmToUbBf16Nz(uint32_t l1AOff, uint32_t l1BOff, uint32_t ubDstOff,
                                          int32_t m, int32_t n, int32_t k,
                                          bool transA, bool transB, uint8_t subBlk)
    {
        const uint32_t s = slot_;
        slot_ ^= 1U;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1AOff), l0A_[s], m, k, transA);
        LoadL1ToL0B(L1(l1BOff), l0B_[s], n, k, transB);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], m, n, k, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16UbNz(UbB(ubDstOff), l0C_[s], m, n, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmToL1(uint32_t l1AOff, uint32_t l1BOff, uint32_t l1DstOff,
                                    int32_t m, int32_t n, int32_t k,
                                    bool transA, bool transB, uint32_t fixMte1Ev = 0U)
    {
        const uint32_t s = slot_;
        slot_ ^= 1U;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1AOff), l0A_[s], m, k, transA);
        LoadL1ToL0B(L1(l1BOff), l0B_[s], n, k, transB);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], m, n, k, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16L1(L1(l1DstOff), l0C_[s], m, n);
        SetFlag<HardEvent::FIX_M>(s);
        SetFlag<HardEvent::FIX_MTE1>(fixMte1Ev);
    }

    __aicore__ inline void GemmVnewToUbBf16V8(uint32_t l1AbetaOff, uint32_t l1VOff,
                                              uint32_t l1WnegOff, uint32_t l1HOff,
                                              uint32_t ubDstOff, uint32_t sub,
                                              uint32_t fixMte1Ev, int32_t vCols = kDim)
    {
        const uint32_t s = slot_;
        const uint32_t s2 = s ^ 1U;
        slot_ = s2;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        const uint32_t evA2 = 2U * s2;
        const uint32_t evB2 = 2U * s2 + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1AbetaOff), l0A_[s], kBt, kBt, false);
        LoadL1ToL0B(L1(l1VOff), l0B_[s], vCols, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], kBt, vCols, kBt, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);

        WaitFlag<HardEvent::M_MTE1>(evA2);
        WaitFlag<HardEvent::M_MTE1>(evB2);
        WaitFlag<HardEvent::FIX_MTE1>(fixMte1Ev);
        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_0);
        LoadL1ToL0A(L1(l1WnegOff), l0A_[s2], kBt, kDim, false);
        LoadL1ToL0B(L1(l1HOff), l0B_[s2], vCols, kDim, true);
        SetFlag<HardEvent::MTE1_M>(s2);
        WaitFlag<HardEvent::MTE1_M>(s2);
        MmadL0ToL0C(l0A_[s2], l0B_[s2], l0C_[s], kBt, vCols, kDim, false);
        SetFlag<HardEvent::M_MTE1>(evA2);
        SetFlag<HardEvent::M_MTE1>(evB2);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16Ub(UbB(ubDstOff), l0C_[s], kBt, vCols, static_cast<uint8_t>(sub));
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmDuToL1OnlyV9(uint32_t l1POff, uint32_t l1DoOff,
                                            uint32_t l1KdecOff, uint32_t l1DhOff,
                                            uint32_t l1DstOff, uint32_t sub, uint32_t duFixMte1Ev,
                                            int32_t vCols = kDim)
    {
        const uint32_t s = slot_;
        const uint32_t s2 = s ^ 1U;
        slot_ = s2;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        const uint32_t evA2 = 2U * s2;
        const uint32_t evB2 = 2U * s2 + 1U;
        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_1);
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1POff), l0A_[s], kBt, kBt, false);
        LoadL1ToL0B(L1(l1DoOff), l0B_[s], vCols, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], kBt, vCols, kBt, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);

        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_0);
        WaitFlag<HardEvent::M_MTE1>(evA2);
        WaitFlag<HardEvent::M_MTE1>(evB2);
        LoadL1ToL0A(L1(l1KdecOff), l0A_[s2], kBt, kDim, false);
        LoadL1ToL0B(L1(l1DhOff), l0B_[s2], vCols, kDim, true);
        SetFlag<HardEvent::MTE1_M>(s2);
        WaitFlag<HardEvent::MTE1_M>(s2);
        MmadL0ToL0C(l0A_[s2], l0B_[s2], l0C_[s], kBt, vCols, kDim, false);
        SetFlag<HardEvent::M_MTE1>(evA2);
        SetFlag<HardEvent::M_MTE1>(evB2);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16L1(L1(l1DstOff), l0C_[s], kBt, vCols);
        SetFlag<HardEvent::FIX_MTE1>(duFixMte1Ev);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmDhDeltaAfterDuReadyV10(uint32_t l1QOff, uint32_t l1DogOff,
                                                      uint32_t l1WnegOff, uint32_t l1DuOff,
                                                      uint32_t ubDstOff, uint8_t subBlk,
                                                      uint32_t wFixMte1Ev)
    {
        const uint32_t s = slot_;
        const uint32_t s2 = s ^ 1U;
        slot_ = s2;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        const uint32_t evA2 = 2U * s2;
        const uint32_t evB2 = 2U * s2 + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1QOff), l0A_[s], kDim, kBt, true);
        LoadL1ToL0B(L1(l1DogOff), l0B_[s], kDim, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], kDim, kDim, kBt, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);

        WaitFlag<HardEvent::M_MTE1>(evA2);
        WaitFlag<HardEvent::M_MTE1>(evB2);
        WaitFlag<HardEvent::FIX_MTE1>(wFixMte1Ev);
        LoadL1ToL0A(L1(l1WnegOff), l0A_[s2], kDim, kBt, true);
        LoadL1ToL0B(L1(l1DuOff), l0B_[s2], kDim, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s2);
        WaitFlag<HardEvent::MTE1_M>(s2);
        MmadL0ToL0C(l0A_[s2], l0B_[s2], l0C_[s], kDim, kDim, kBt, false);
        SetFlag<HardEvent::M_MTE1>(evA2);
        SetFlag<HardEvent::M_MTE1>(evB2);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16UbNz(UbB(ubDstOff), l0C_[s], kDim, kDim, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmDhDeltaToUbBf16NzV8(uint32_t l1QOff, uint32_t l1DogOff,
                                                   uint32_t l1WnegOff, uint32_t l1DuOff,
                                                   uint32_t ubDstOff, uint8_t subBlk,
                                                   uint32_t wFixMte1Ev, uint32_t duFixMte1Ev,
                                                   int32_t vCols = kDim)
    {
        const uint32_t s = slot_;
        const uint32_t s2 = s ^ 1U;
        slot_ = s2;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        const uint32_t evA2 = 2U * s2;
        const uint32_t evB2 = 2U * s2 + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1QOff), l0A_[s], kDim, kBt, true);
        LoadL1ToL0B(L1(l1DogOff), l0B_[s], vCols, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], kDim, vCols, kBt, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);

        WaitFlag<HardEvent::M_MTE1>(evA2);
        WaitFlag<HardEvent::M_MTE1>(evB2);
        WaitFlag<HardEvent::FIX_MTE1>(wFixMte1Ev);
        WaitFlag<HardEvent::FIX_MTE1>(duFixMte1Ev);
        LoadL1ToL0A(L1(l1WnegOff), l0A_[s2], kDim, kBt, true);
        LoadL1ToL0B(L1(l1DuOff), l0B_[s2], vCols, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s2);
        WaitFlag<HardEvent::MTE1_M>(s2);
        MmadL0ToL0C(l0A_[s2], l0B_[s2], l0C_[s], kDim, vCols, kBt, false);
        SetFlag<HardEvent::M_MTE1>(evA2);
        SetFlag<HardEvent::M_MTE1>(evB2);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16UbNz(UbB(ubDstOff), l0C_[s], kDim, vCols, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    __aicore__ inline void GemmDqHvToUbBf16(uint32_t l1DogOff, uint32_t l1HOff,
                                            uint32_t l1DsOff, uint32_t l1KOff,
                                            uint32_t ubDstOff, uint8_t subBlk)
    {
        const uint32_t s = slot_;
        const uint32_t s2 = s ^ 1U;
        slot_ = s2;
        const uint32_t evA = 2U * s;
        const uint32_t evB = 2U * s + 1U;
        const uint32_t evA2 = 2U * s2;
        const uint32_t evB2 = 2U * s2 + 1U;
        WaitFlag<HardEvent::M_MTE1>(evA);
        WaitFlag<HardEvent::M_MTE1>(evB);
        LoadL1ToL0A(L1(l1DogOff), l0A_[s], kBt, kDim, false);
        LoadL1ToL0B(L1(l1HOff), l0B_[s], kDim, kDim, false);
        SetFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::MTE1_M>(s);
        WaitFlag<HardEvent::FIX_M>(s);
        MmadL0ToL0C(l0A_[s], l0B_[s], l0C_[s], kBt, kDim, kDim, true);
        SetFlag<HardEvent::M_MTE1>(evA);
        SetFlag<HardEvent::M_MTE1>(evB);

        WaitFlag<HardEvent::M_MTE1>(evA2);
        WaitFlag<HardEvent::M_MTE1>(evB2);
        LoadL1ToL0A(L1(l1DsOff), l0A_[s2], kBt, kBt, false);
        LoadL1ToL0B(L1(l1KOff), l0B_[s2], kDim, kBt, true);
        SetFlag<HardEvent::MTE1_M>(s2);
        WaitFlag<HardEvent::MTE1_M>(s2);
        MmadL0ToL0C(l0A_[s2], l0B_[s2], l0C_[s], kBt, kDim, kBt, false);
        SetFlag<HardEvent::M_MTE1>(evA2);
        SetFlag<HardEvent::M_MTE1>(evB2);
        SetFlag<HardEvent::M_FIX>(s);
        WaitFlag<HardEvent::M_FIX>(s);
        FixpipeBf16Ub(UbB(ubDstOff), l0C_[s], kBt, kDim, subBlk);
        SetFlag<HardEvent::FIX_M>(s);
    }

    // =========================================================================
    // Engine 1: Phase A Cube (only runs when DisableRecomp == false)
    //   V19: When UseQkL2 == true, V[2] ping-pong (kL1AB_V / kL1AB_V1) with Wait(MTE2_MTE1)
    //        sunk below W_neg GEMM and step+1 V prefetched behind Round2!
    // =========================================================================
    __aicore__ inline void PhaseACubeRound1Mte2(uint32_t sub, uint32_t par, const SeqInfo &si,
                                                uint32_t hv, uint32_t c, bool reuseKFromSlot0,
                                                uint32_t vOff = 0U, uint32_t vCols = kDim)
    {
        const uint32_t sb = sub * kL1AB_Stride;
        const uint32_t t0 = si.bos + c * kBt;
        const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
        const uint32_t hk = hv / t_.G;
        const uint32_t kStride = (t_.seqMajor != 0U) ? (t_.HK * kDim) : kDim;
        const uint32_t vStride = (t_.seqMajor != 0U) ? (t_.HV * kDim) : kDim;
        const uint32_t ev = UseQkL2 ? (sub * 2U + par) : (sub * 2U);

        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        if (clen == kBt) {
            if constexpr (!UseQkL2) {
                if (!reuseKFromSlot0) {
                    LoadGmToL1Nz(L1(sb + kL1AB_K), kGm_[SeqOrHeadOff(si.batchIdx, hk, t_.HK, t0)],
                                 kBt, kDim, kStride, kBt);
                }
            } else {
                (void)hk;
                (void)kStride;
                (void)reuseKFromSlot0;
            }
            LoadGmToL1Nz(L1(PhaseAVL1Off(sb, par, UseQkL2)), vGm_[SeqOrHeadOff(si.batchIdx, hv, t_.HV, t0) + vOff],
                         kBt, static_cast<uint16_t>(vCols), vStride, kBt);
        }
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    __aicore__ inline void PhaseACubeRound1Compute(uint32_t sub, uint32_t stepParity, uint32_t clen,
                                                   bool hasNext, bool reuseKFromSlot0, uint32_t vCols = kDim,
                                                   bool sharePrepK = false)
    {
        const uint32_t sb = sub * kL1AB_Stride;
        const uint32_t kb = reuseKFromSlot0 ? 0U : sb;
        const uint32_t prepBase = sb + kL1AB_PrepBase + stepParity * kL1AB_PrepStride;
        const uint32_t prep0Base = kL1AB_PrepBase + stepParity * kL1AB_PrepStride;
        const uint32_t ev = UseQkL2 ? (sub * 2U + stepParity) : (sub * 2U);

        if constexpr (!UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(ev);
        }
        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_2);
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep0Base : prepBase) + kL1AB_PrepK)
                                     : ((clen == kBt) ? (kb + kL1AB_K) : (sb + kL1AB_TailK));
        const uint32_t vL1 = (clen == kBt) ? PhaseAVL1Off(sb, stepParity, UseQkL2) : (sb + kL1AB_TailV);

        GemmToL1(prepBase + kL1AB_PrepMat0, kL1, sb + kL1AB_W, kBt, kDim, kBt, false, true, sub);
        if constexpr (UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(ev);
        }
        GemmVnewToUbBf16V8(prepBase + kL1AB_PrepMat1, vL1, sb + kL1AB_W, sb + kL1AB_State,
                           kUbAB_Buf0, sub, sub, static_cast<int32_t>(vCols));
        if constexpr (UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(ev);
        } else if (!hasNext) {
            SetFlag<HardEvent::MTE1_MTE2>(ev);
        }
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_0);
    }

    __aicore__ inline void PhaseACubeRound2(uint32_t sub, uint32_t stepParity, uint32_t clen, bool reuseKFromSlot0,
                                            uint32_t vCols = kDim, bool sharePrepK = false)
    {
        const uint32_t sb = sub * kL1AB_Stride;
        const uint32_t kb = reuseKFromSlot0 ? 0U : sb;
        const uint32_t prepBase = sb + kL1AB_PrepBase + stepParity * kL1AB_PrepStride;
        const uint32_t prep0Base = kL1AB_PrepBase + stepParity * kL1AB_PrepStride;
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep0Base : prepBase) + kL1AB_PrepK)
                                     : ((clen == kBt) ? (kb + kL1AB_K) : (sb + kL1AB_TailK));
        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_1);
        GemmToUbBf16Nz(kL1, sb + kL1AB_Du, kUbAB_Fix0, kDim, static_cast<int32_t>(vCols), kBt, true, true,
                       static_cast<uint8_t>(sub));
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_1);
        if constexpr (!UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(sub * 2U);
        }
    }

    __aicore__ inline void RunPhaseACubePair(const SeqInfo &si0, uint32_t hv0, uint32_t cStart0, uint32_t cEnd0,
                                             bool has1, const SeqInfo &si1, uint32_t hv1, uint32_t cStart1, uint32_t cEnd1,
                                             bool shareKSlot0 = false, uint32_t vOff = 0U, uint32_t vCols = kDim)
    {
        const bool effectiveShare = (!UseQkL2) && shareKSlot0;
        const uint32_t n0 = (cEnd0 > cStart0) ? (cEnd0 - cStart0) : 0U;
        const uint32_t n1 = (has1 && cEnd1 > cStart1) ? (cEnd1 - cStart1) : 0U;
        const uint32_t nMax = (n0 > n1) ? n0 : n1;
        if constexpr (UseQkL2) {
            if (n0 > 0U) {
                PhaseACubeRound1Mte2(0U, 0U, si0, hv0, cStart0, false, vOff, vCols);
            }
            if (n1 > 0U) {
                PhaseACubeRound1Mte2(1U, 0U, si1, hv1, cStart1, false, vOff, vCols);
            }
        }
        for (uint32_t step = 0U; step < nMax; ++step) {
            const bool a0 = (step < n0);
            const bool a1 = (step < n1);
            const bool next0 = (step + 1U < n0);
            const bool next1 = (step + 1U < n1);
            const bool reuse1 = (effectiveShare && a0);
            const bool sharePrepK1 = (UseQkL2 && shareKSlot0 && a0 && a1);
            const uint32_t par = step & 1U;
            const uint32_t c0 = cStart0 + step;
            const uint32_t c1 = cStart1 + step;
            const uint32_t clen0 = a0 ? ((si0.bos + c0 * kBt + kBt <= si0.eos) ? kBt : (si0.eos - (si0.bos + c0 * kBt))) : kBt;
            const uint32_t clen1 = a1 ? ((si1.bos + c1 * kBt + kBt <= si1.eos) ? kBt : (si1.eos - (si1.bos + c1 * kBt))) : kBt;
            if constexpr (!UseQkL2) {
                if (a0) {
                    if (effectiveShare && a1) {
                        WaitFlag<HardEvent::MTE1_MTE2>(2U);
                        SetFlag<HardEvent::MTE1_MTE2>(2U);
                    }
                    PhaseACubeRound1Mte2(0U, par, si0, hv0, c0, false, vOff, vCols);
                }
                if (a1) {
                    PhaseACubeRound1Mte2(1U, par, si1, hv1, c1, reuse1, vOff, vCols);
                }
            }
            if (a0) { PhaseACubeRound1Compute(0U, par, clen0, next0, false, vCols, false); }
            if (a1) { PhaseACubeRound1Compute(1U, par, clen1, next1, reuse1, vCols, sharePrepK1); }
            if constexpr (UseQkL2) {
                if (a0 && next0) { PhaseACubeRound1Mte2(0U, par ^ 1U, si0, hv0, c0 + 1U, false, vOff, vCols); }
                if (a1 && next1) { PhaseACubeRound1Mte2(1U, par ^ 1U, si1, hv1, c1 + 1U, false, vOff, vCols); }
            }
            if (a0 && next0) { PhaseACubeRound2(0U, par, clen0, false, vCols, false); }
            if (a1 && next1) { PhaseACubeRound2(1U, par, clen1, reuse1, vCols, sharePrepK1); }
        }
    }

    // =========================================================================
    // Engine 2: Fused Phase (B + C) Cube (Recompute & No-Recompute unified!)
    //   V19: When UseQkL2 == true, Do[2] ping-pong (kL1BC_Do / kL1BC_Do1) with Wait(MTE2_MTE1)
    //        sunk below W/KQ/A2 GEMMs, released immediately after Round2A, and step+1 dO
    //        prefetched completely behind R2B + R3Pre + R3Main + R4!
    // =========================================================================
    __aicore__ inline void FusedBCCubeRound1Mte2(uint32_t sub, uint32_t par, const SeqInfo &si,
                                                 uint32_t hv, uint32_t winHeadIdx, uint32_t c, uint32_t localC,
                                                 bool reuseQKFromSlot0)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t t0 = si.bos + c * kBt;
        const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
        const uint32_t hk = hv / t_.G;
        const uint32_t kStride = (t_.seqMajor != 0U) ? (t_.HK * kDim) : kDim;
        const uint32_t vStride = (t_.seqMajor != 0U) ? (t_.HV * kDim) : kDim;
        const uint32_t ev = UseQkL2 ? (sub * 2U + par) : (sub * 2U);

        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        (void)winHeadIdx;
        (void)localC;
        if (clen == kBt) {
            if constexpr (!UseQkL2) {
                if (!reuseQKFromSlot0) {
                    LoadGmToL1Nz(L1(sb + kL1BC_Q), qGm_[SeqOrHeadOff(si.batchIdx, hk, t_.HK, t0)],
                                 kBt, kDim, kStride, kBt);
                    LoadGmToL1Nz(L1(sb + kL1BC_K), kGm_[SeqOrHeadOff(si.batchIdx, hk, t_.HK, t0)],
                                 kBt, kDim, kStride, kBt);
                }
            } else {
                (void)hk;
                (void)kStride;
                (void)reuseQKFromSlot0;
            }
            LoadGmToL1Nz(L1(DoL1Off(sb, par, UseQkL2)), doGm_[SeqOrHeadOff(si.batchIdx, hv, t_.HV, t0)],
                         kBt, kDim, vStride, kBt);
        }
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    __aicore__ inline void FusedBCCubeRound1Compute(uint32_t sub, uint32_t par, uint32_t clen,
                                                    bool reuseQKFromSlot0, bool sharePrepQ = false,
                                                    bool sharePrepK = false, bool waitedV2C2 = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep0Base = kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep1Base = kL1BC_Stride + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint8_t s8 = static_cast<uint8_t>(sub);
        const uint32_t ev = UseQkL2 ? (sub * 2U + par) : (sub * 2U);

        if constexpr (!UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(ev);
        }
        if (!waitedV2C2) {
            AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_2);
        }
        const uint32_t qL1 = UseQkL2 ? ((sharePrepQ ? prep0Base : prepBase) + kL1BC_PrepQ)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_Q : (sb + kL1BC_Q));
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep1Base : prepBase) + kL1BC_PrepK)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_K : (sb + kL1BC_K));

        GemmToL1(prepBase + kL1BC_PrepAbg, kL1, sb + kL1BC_W, kBt, kDim, kBt, false, true, sub);
        GemmToUb(kL1, qL1, kUbBC_Kq, kBt, kBt, kDim, false, false, s8);
        GemmToUb(kL1, kL1, kUbBC_A2, kBt, kBt, kDim, false, false, s8);
        if constexpr (UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(ev);
        }
        GemmToUb(DoL1Off(sb, par, UseQkL2), VnewL1Off(sb, par, true), kUbBC_Ds0, kBt, kBt, kDim, false, false, s8);
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_0);
    }

    __aicore__ inline void FusedBCCubeRound2A(uint32_t sub, uint32_t par)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t aL1 = prepBase + kL1BC_PrepA;
        const uint8_t s8 = static_cast<uint8_t>(sub);

        GemmDuToL1OnlyV9(sb + kL1BC_Plocal, DoL1Off(sb, par, UseQkL2), prepBase + kL1BC_PrepKdec, sb + kL1BC_Dh,
                         sb + kL1BC_Du, sub, 2U + sub);
        if constexpr (UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(sub * 2U + par);
        }
        WaitFlag<HardEvent::FIX_MTE1>(2U + sub);
        GemmToUbBf16(aL1, sb + kL1BC_Du, kUbBC_Dvb, kBt, kDim, kBt, true, true, s8);
    }

    __aicore__ inline void FusedBCCubeRound2B(uint32_t sub, uint32_t par, uint32_t clen,
                                              bool reuseQKFromSlot0, bool sharePrepQ = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep0Base = kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t qL1 = UseQkL2 ? ((sharePrepQ ? prep0Base : prepBase) + kL1BC_PrepQ)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_Q : (sb + kL1BC_Q));
        const uint32_t aL1 = prepBase + kL1BC_PrepA;
        const uint8_t s8 = static_cast<uint8_t>(sub);

        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_3);
        GemmDhDeltaAfterDuReadyV10(qL1, prepBase + kL1BC_PrepDog, sb + kL1BC_W, sb + kL1BC_Du,
                                   kUbBC_Shared32, s8, sub);
        GemmToL1(sb + kL1BC_Du, sb + kL1BC_H, sb + kL1BC_W, kBt, kDim, kDim, false, false, sub);
        GemmToUb(sb + kL1BC_Du, sb + kL1BC_Vb, kUbBC_Mat0, kBt, kBt, kDim, false, false, s8);
        WaitFlag<HardEvent::FIX_MTE1>(sub);
        GemmToUbBf16(aL1, sb + kL1BC_W, kUbBC_Dkbg0, kBt, kDim, kBt, true, true, s8);
        GemmToUb(sb + kL1BC_W, sb + kL1BC_Kbg, kUbBC_Mat1, kBt, kBt, kDim, false, false, s8);
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_1);
    }

    __aicore__ inline void FusedBCCubeRound3Pre(uint32_t sub, uint32_t par)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        GemmToUbBf16(VdecL1Off(sb, par, true), sb + kL1BC_Dh, kUbBC_DkBase, kBt, kDim, kDim, false, false,
                     static_cast<uint8_t>(sub));
    }

    __aicore__ inline void FusedBCCubeRound3Main(uint32_t sub, uint32_t par, uint32_t clen,
                                                 bool reuseQKFromSlot0, bool sharePrepQ = false,
                                                 bool sharePrepK = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep0Base = kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep1Base = kL1BC_Stride + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t qL1 = UseQkL2 ? ((sharePrepQ ? prep0Base : prepBase) + kL1BC_PrepQ)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_Q : (sb + kL1BC_Q));
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep1Base : prepBase) + kL1BC_PrepK)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_K : (sb + kL1BC_K));
        const uint32_t aL1 = prepBase + kL1BC_PrepA;
        const uint8_t s8 = static_cast<uint8_t>(sub);

        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_0);
        GemmToL1(sb + kL1BC_Da0, aL1, sb + kL1BC_Da1, kBt, kBt, kBt, false, false, sub);
        GemmDqHvToUbBf16(prepBase + kL1BC_PrepDog, sb + kL1BC_H, sb + kL1BC_Ds, kL1, kUbBC_DqHv, s8);
        GemmToUbBf16(sb + kL1BC_Ds, qL1, kUbBC_DkIntra, kBt, kDim, kBt, true, true, s8);
        WaitFlag<HardEvent::FIX_MTE1>(sub);
        GemmToUb(aL1, sb + kL1BC_Da1, kUbBC_Mat0, kBt, kBt, kBt, true, true, s8);
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_2);
    }

    __aicore__ inline void FusedBCCubeRound4(uint32_t sub, uint32_t par, uint32_t clen,
                                             bool reuseQKFromSlot0, bool sharePrepK = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep1Base = kL1BC_Stride + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep1Base : prepBase) + kL1BC_PrepK)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_K : (sb + kL1BC_K));
        const uint8_t s8 = static_cast<uint8_t>(sub);

        AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_1);
        GemmToUbBf16(sb + kL1BC_Da0, kL1, kUbBC_Dvb, kBt, kDim, kBt, false, true, s8);
        GemmToUbBf16(sb + kL1BC_Da0, sb + kL1BC_Kb, kUbBC_Dkbt, kBt, kDim, kBt, true, true, s8);
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_3);
        if constexpr (!UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(sub * 2U);
        }
    }

    __aicore__ inline void RunFusedBCCubePair(const SeqInfo &si0, uint32_t hv0, uint32_t winH0,
                                              uint32_t segStart0, uint32_t segChunks0,
                                              bool has1, const SeqInfo &si1, uint32_t hv1, uint32_t winH1,
                                              uint32_t segStart1, uint32_t segChunks1,
                                              bool shareQKSlot0 = false)
    {
        const bool effectiveShare = (!UseQkL2) && shareQKSlot0;
        const uint32_t n0 = segChunks0;
        const uint32_t n1 = has1 ? segChunks1 : 0U;
        const uint32_t nMax = (n0 > n1) ? n0 : n1;
        if constexpr (UseQkL2) {
            if (n0 > 0U) {
                FusedBCCubeRound1Mte2(0U, 0U, si0, hv0, winH0, segStart0 + n0 - 1U, n0 - 1U, false);
            }
            if (n1 > 0U) {
                FusedBCCubeRound1Mte2(1U, 0U, si1, hv1, winH1, segStart1 + n1 - 1U, n1 - 1U, false);
            }
        }
        for (uint32_t step = 0U; step < nMax; ++step) {
            const uint32_t par = step & 1U;
            const bool a0 = (step < n0);
            const bool a1 = (step < n1);
            const uint32_t lc0 = a0 ? (n0 - 1U - step) : 0U;
            const uint32_t lc1 = a1 ? (n1 - 1U - step) : 0U;
            const uint32_t c0 = segStart0 + lc0;
            const uint32_t c1 = segStart1 + lc1;
            const uint32_t clen0 = a0 ? ((si0.bos + c0 * kBt + kBt <= si0.eos) ? kBt : (si0.eos - (si0.bos + c0 * kBt))) : kBt;
            const uint32_t clen1 = a1 ? ((si1.bos + c1 * kBt + kBt <= si1.eos) ? kBt : (si1.eos - (si1.bos + c1 * kBt))) : kBt;
            const bool reuse1 = (effectiveShare && a0);
            const bool sharePrepQ1 = (UseQkL2 && shareQKSlot0 && a0 && a1);
            const bool sharePrepK0 = (UseQkL2 && step > 0U && shareQKSlot0 && a0 && a1);
            if constexpr (!UseQkL2) {
                if (a0) {
                    if (effectiveShare && a1) {
                        WaitFlag<HardEvent::MTE1_MTE2>(2U);
                        SetFlag<HardEvent::MTE1_MTE2>(2U);
                    }
                    FusedBCCubeRound1Mte2(0U, par, si0, hv0, winH0, c0, lc0, false);
                }
                if (a1) {
                    FusedBCCubeRound1Mte2(1U, par, si1, hv1, winH1, c1, lc1, reuse1);
                }
            }
            if (sharePrepK0) {
                AicWaitAiv<PIPE_MTE1>(0U, kFlagV2C_2);
                AicWaitAiv<PIPE_MTE1>(1U, kFlagV2C_2);
            }
            if (a0) { FusedBCCubeRound1Compute(0U, par, clen0, false, false, sharePrepK0, sharePrepK0); }
            if (a1) { FusedBCCubeRound1Compute(1U, par, clen1, reuse1, sharePrepQ1, false, sharePrepK0); }
            if (a0) { FusedBCCubeRound2A(0U, par); }
            if (a1) { FusedBCCubeRound2A(1U, par); }
            if constexpr (UseQkL2) {
                if (a0 && step + 1U < n0) {
                    FusedBCCubeRound1Mte2(0U, par ^ 1U, si0, hv0, winH0, c0 - 1U, lc0 - 1U, false);
                }
                if (a1 && step + 1U < n1) {
                    FusedBCCubeRound1Mte2(1U, par ^ 1U, si1, hv1, winH1, c1 - 1U, lc1 - 1U, false);
                }
            }
            if (a0) { FusedBCCubeRound2B(0U, par, clen0, false, false); }
            if (a1) { FusedBCCubeRound2B(1U, par, clen1, reuse1, sharePrepQ1); }
            if (a0) { FusedBCCubeRound3Pre(0U, par); }
            if (a1) { FusedBCCubeRound3Pre(1U, par); }
            if (a0) { FusedBCCubeRound3Main(0U, par, clen0, false, false, sharePrepK0); }
            if (a1) { FusedBCCubeRound3Main(1U, par, clen1, reuse1, sharePrepQ1, false); }
            if (a0) { FusedBCCubeRound4(0U, par, clen0, false, sharePrepK0); }
            if (a1) { FusedBCCubeRound4(1U, par, clen1, reuse1, false); }
        }
    }

    // =========================================================================
    // Engine 3: Phase B-Lite Cube (Reverse Checkpoint-Only dH Recurrence, V-Split Parallel!)
    //   V19: When UseQkL2 == true, Do[2] ping-pong (kL1BC_Do / kL1BC_Do1); Round1Compute
    //        ZERO MTE2 wait, step+1 dO prefetched ahead of Round1, Wait(MTE2_MTE1) sunk to Round2!
    // =========================================================================
    __aicore__ inline void PhaseBLiteCubeRound1Mte2(uint32_t sub, uint32_t par, const SeqInfo &si,
                                                    uint32_t hv, uint32_t c, bool reuseQKFromSlot0,
                                                    uint32_t vOff = 0U, uint32_t vCols = kDim)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t t0 = si.bos + c * kBt;
        const uint32_t clen = (t0 + kBt <= si.eos) ? kBt : (si.eos - t0);
        const uint32_t hk = hv / t_.G;
        const uint32_t kStride = (t_.seqMajor != 0U) ? (t_.HK * kDim) : kDim;
        const uint32_t vStride = (t_.seqMajor != 0U) ? (t_.HV * kDim) : kDim;
        const uint32_t ev = UseQkL2 ? (sub * 2U + par) : (sub * 2U);

        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        if (clen == kBt) {
            if constexpr (!UseQkL2) {
                if (!reuseQKFromSlot0) {
                    LoadGmToL1Nz(L1(sb + kL1BC_Q), qGm_[SeqOrHeadOff(si.batchIdx, hk, t_.HK, t0)],
                                 kBt, kDim, kStride, kBt);
                    LoadGmToL1Nz(L1(sb + kL1BC_K), kGm_[SeqOrHeadOff(si.batchIdx, hk, t_.HK, t0)],
                                 kBt, kDim, kStride, kBt);
                }
            } else {
                (void)hk;
                (void)kStride;
                (void)reuseQKFromSlot0;
            }
            LoadGmToL1Nz(L1(DoL1Off(sb, par, UseQkL2)), doGm_[SeqOrHeadOff(si.batchIdx, hv, t_.HV, t0) + vOff],
                         kBt, static_cast<uint16_t>(vCols), vStride, kBt);
        }
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    __aicore__ inline void PhaseBLiteCubeRound1Compute(uint32_t sub, uint32_t par, uint32_t clen,
                                                       bool reuseQKFromSlot0, bool sharePrepQ = false,
                                                       bool sharePrepK = false, bool waitedV2C2 = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep0Base = kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep1Base = kL1BC_Stride + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint8_t s8 = static_cast<uint8_t>(sub);

        if constexpr (!UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(sub * 2U);
        }
        if (!waitedV2C2) {
            AicWaitAiv<PIPE_MTE1>(sub, kFlagV2C_2);
        }
        const uint32_t qL1 = UseQkL2 ? ((sharePrepQ ? prep0Base : prepBase) + kL1BC_PrepQ)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_Q : (sb + kL1BC_Q));
        const uint32_t kL1 = UseQkL2 ? ((sharePrepK ? prep1Base : prepBase) + kL1BC_PrepK)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_K : (sb + kL1BC_K));

        GemmToL1(prepBase + kL1BC_PrepAbg, kL1, sb + kL1BC_W, kBt, kDim, kBt, false, true, sub);
        GemmToUb(kL1, qL1, kUbBC_Kq, kBt, kBt, kDim, false, false, s8);
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_0);
    }

    __aicore__ inline void PhaseBLiteCubeRound2(uint32_t sub, uint32_t par, uint32_t clen,
                                                bool reuseQKFromSlot0, uint32_t vCols = kDim,
                                                bool sharePrepQ = false)
    {
        const uint32_t sb = sub * kL1BC_Stride;
        const uint32_t prepBase = sb + kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t prep0Base = kL1BC_PrepBase + par * kL1BC_PrepStride;
        const uint32_t qL1 = UseQkL2 ? ((sharePrepQ ? prep0Base : prepBase) + kL1BC_PrepQ)
                                     : ((clen == kBt && reuseQKFromSlot0) ? kL1BC_Q : (sb + kL1BC_Q));
        const uint8_t s8 = static_cast<uint8_t>(sub);

        if constexpr (UseQkL2) {
            WaitFlag<HardEvent::MTE2_MTE1>(sub * 2U + par);
        }
        GemmDuToL1OnlyV9(sb + kL1BC_Plocal, DoL1Off(sb, par, UseQkL2), prepBase + kL1BC_PrepKdec, sb + kL1BC_Dh,
                         sb + kL1BC_Du, sub, 2U + sub, static_cast<int32_t>(vCols));
        if constexpr (UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(sub * 2U + par);
        }
        GemmDhDeltaToUbBf16NzV8(qL1, prepBase + kL1BC_PrepDog, sb + kL1BC_W, sb + kL1BC_Du,
                                kUbBC_Shared32, s8, sub, 2U + sub, static_cast<int32_t>(vCols));
        AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_1);
        if constexpr (!UseQkL2) {
            SetFlag<HardEvent::MTE1_MTE2>(sub * 2U);
        }
    }

    __aicore__ inline void RunPhaseBLiteCubePair(const SeqInfo &si, uint32_t hv0, bool has1, uint32_t hv1,
                                                 bool shareQKSlot0, uint32_t vOff = 0U, uint32_t vCols = kDim)
    {
        if (si.numChunks <= t_.wSeg) {
            return;
        }
        const bool effectiveShare = (!UseQkL2) && shareQKSlot0;
        const bool sharePrepQ1 = (UseQkL2 && shareQKSlot0 && has1);
        const bool sharePrepK0 = (UseQkL2 && shareQKSlot0 && has1);
        const uint32_t steps = si.numChunks - t_.wSeg;
        if constexpr (UseQkL2) {
            const uint32_t c0 = si.numChunks - 1U;
            PhaseBLiteCubeRound1Mte2(0U, 0U, si, hv0, c0, false, vOff, vCols);
            if (has1) {
                PhaseBLiteCubeRound1Mte2(1U, 0U, si, hv1, c0, false, vOff, vCols);
            }
        }
        for (uint32_t step = 0U; step < steps; ++step) {
            const uint32_t par = step & 1U;
            const uint32_t c = si.numChunks - 1U - step;
            const uint32_t clen = (si.bos + c * kBt + kBt <= si.eos) ? kBt : (si.eos - (si.bos + c * kBt));
            if constexpr (!UseQkL2) {
                if (effectiveShare && has1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(2U);
                    SetFlag<HardEvent::MTE1_MTE2>(2U);
                }
                PhaseBLiteCubeRound1Mte2(0U, par, si, hv0, c, false, vOff, vCols);
                if (has1) {
                    PhaseBLiteCubeRound1Mte2(1U, par, si, hv1, c, effectiveShare, vOff, vCols);
                }
            } else if (step + 1U < steps) {
                PhaseBLiteCubeRound1Mte2(0U, par ^ 1U, si, hv0, c - 1U, false, vOff, vCols);
                if (has1) {
                    PhaseBLiteCubeRound1Mte2(1U, par ^ 1U, si, hv1, c - 1U, false, vOff, vCols);
                }
            }
            if (sharePrepK0) {
                AicWaitAiv<PIPE_MTE1>(0U, kFlagV2C_2);
                AicWaitAiv<PIPE_MTE1>(1U, kFlagV2C_2);
            }
            PhaseBLiteCubeRound1Compute(0U, par, clen, false, false, sharePrepK0, sharePrepK0);
            if (has1) {
                PhaseBLiteCubeRound1Compute(1U, par, clen, effectiveShare, sharePrepQ1, false, sharePrepK0);
            }
            PhaseBLiteCubeRound2(0U, par, clen, false, vCols, false);
            if (has1) {
                PhaseBLiteCubeRound2(1U, par, clen, effectiveShare, vCols, sharePrepQ1);
            }
        }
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
            const uint32_t vOff = vSlice * vCols;
            const uint32_t seqId = pGlobal / pairsPerSeq;
            const uint32_t pLocal = pGlobal % pairsPerSeq;

            SeqInfo si;
            GetSeqInfo(seqId, t_, seqMetaGm_, si);
            const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;
            if (numSegs <= 1U) {
                continue;
            }

            uint32_t hv0 = 0U, hv1 = 0U;
            bool has1 = false;
            bool shareQK = false;
            if (t_.G >= 2U) {
                const uint32_t hk = pLocal / gpCnt;
                const uint32_t gp = (pLocal % gpCnt) * 2U;
                hv0 = hk * t_.G + gp;
                has1 = (gp + 1U < t_.G);
                hv1 = has1 ? (hv0 + 1U) : hv0;
                shareQK = has1;
            } else {
                hv0 = pLocal * 2U;
                has1 = (hv0 + 1U < t_.HK);
                hv1 = has1 ? (hv0 + 1U) : hv0;
                shareQK = false;
            }

            if constexpr (!DisableRecomp) {
                if (isPhaseA) {
                    const uint32_t cEndA = (numSegs - 1U) * t_.wSeg + 1U;
                    RunPhaseACubePair(si, hv0, 0U, cEndA, has1, si, hv1, 0U, cEndA, shareQK, vOff, vCols);
                } else {
                    RunPhaseBLiteCubePair(si, hv0, has1, hv1, shareQK, vOff, vCols);
                }
            } else {
                RunPhaseBLiteCubePair(si, hv0, has1, hv1, shareQK, vOff, vCols);
            }
            if (numRoundsP12 > 1U) {
                LocalCoreBarrier(true);
            }
        }

        SyncAllCrossAicAiv();

        const uint32_t totalSegSlots = CountTotalSegSlots(t_, seqMetaGm_);
        if (totalSegSlots == 0U) {
            return;
        }
        const uint32_t winH0 = coreId_ * 2U;
        const uint32_t winH1 = coreId_ * 2U + 1U;

        if (t_.G >= 2U) {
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
                    const uint32_t hv0 = hk * t_.G + gp;
                    const uint32_t hv1 = has1 ? (hv0 + 1U) : hv0;
                    if constexpr (!DisableRecomp) {
                        RunPhaseACubePair(si, hv0, segStart, segStart + segChunks,
                                          has1, si, hv1, segStart, segStart + segChunks, has1);
                        LocalCoreBarrier(has1);
                    }
                    RunFusedBCCubePair(si, hv0, winH0, segStart, segChunks,
                                       has1, si, hv1, winH1, segStart, segChunks, has1);
                    if (t_.G > 2U) {
                        LocalCoreBarrier(true);
                    }
                }
            }
        } else {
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
                const uint32_t hk0 = pLocal * 2U;
                const bool has1 = (hk0 + 1U < t_.HK);
                const uint32_t hk1 = has1 ? (hk0 + 1U) : hk0;
                uint32_t seqId = 0U, segIdx = 0U, numSegs = 0U;
                SeqInfo si;
                LocateSegSlot(slot, t_, seqMetaGm_, seqId, segIdx, si, numSegs);
                const uint32_t segStart = segIdx * t_.wSeg;
                const uint32_t segChunks =
                    (segStart + t_.wSeg <= si.numChunks) ? t_.wSeg : (si.numChunks - segStart);
                if constexpr (!DisableRecomp) {
                    RunPhaseACubePair(si, hk0, segStart, segStart + segChunks,
                                      has1, si, hk1, segStart, segStart + segChunks, false);
                    LocalCoreBarrier(has1);
                }
                RunFusedBCCubePair(si, hk0, winH0, segStart, segChunks,
                                   has1, si, hk1, winH1, segStart, segChunks, false);
                if ((t_.HK & 1U) != 0U) {
                    LocalCoreBarrier(true);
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
        const uint32_t winH0 = coreId_ * 2U;
        const uint32_t winH1 = coreId_ * 2U + 1U;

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
                continue;
            }

            const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;
            const uint32_t ckptStride = (!DisableRecomp && numSegs > 1U && t_.maxCkptPerHead > 0U)
                                            ? ((numSegs + t_.maxCkptPerHead - 1U) / t_.maxCkptPerHead)
                                            : 1U;

            if constexpr (!DisableRecomp) {
                if (numSegs > 1U) {
                    for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                        const bool has1 = (gp + 1U < t_.G);
                        const uint32_t hv0 = hk * t_.G + gp;
                        const uint32_t hv1 = has1 ? (hv0 + 1U) : hv0;
                        RunPhaseACubePair(si, hv0, 0U, si.numChunks,
                                          has1, si, hv1, 0U, si.numChunks, has1);
                    }
                    if (t_.G > 2U) {
                        LocalCoreBarrier(true);
                    }
                }
            }

            for (int32_t seg = static_cast<int32_t>(numSegs) - 1; seg >= 0; --seg) {
                const uint32_t segU = static_cast<uint32_t>(seg);
                uint32_t segStart = 0U, segChunks = 0U;
                ComputeFusedSegSpan(si.numChunks, t_.wSeg, segU, segStart, segChunks);

                for (uint32_t gp = 0U; gp < t_.G; gp += 2U) {
                    const bool has1 = (gp + 1U < t_.G);
                    const uint32_t hv0 = hk * t_.G + gp;
                    const uint32_t hv1 = has1 ? (hv0 + 1U) : hv0;
                    if constexpr (!DisableRecomp) {
                        const bool alreadyFilled = (numSegs > 1U && segU == numSegs - 1U && gp + 2U >= t_.G && gp == 0U);
                        if (!alreadyFilled) {
                            const uint32_t ckptSeg = (segU == 0U) ? 0U : ((segU / ckptStride) * ckptStride);
                            uint32_t fwdStart = 0U, dummy = 0U;
                            ComputeFusedSegSpan(si.numChunks, t_.wSeg, ckptSeg, fwdStart, dummy);
                            const uint32_t fwdEnd = segStart + segChunks;
                            RunPhaseACubePair(si, hv0, fwdStart, fwdEnd,
                                              has1, si, hv1, fwdStart, fwdEnd, has1);
                        }
                        LocalCoreBarrier(has1);
                    }
                    RunFusedBCCubePair(si, hv0, winH0, segStart, segChunks,
                                       has1, si, hv1, winH1, segStart, segChunks, has1);
                    if (t_.G > 2U) {
                        LocalCoreBarrier(true);
                    }
                }
            }
        }
    }

    __aicore__ inline void RunPerCoreG1SingleSub(uint32_t sub, const SeqInfo &si, uint32_t hk, uint32_t winH)
    {
        if (si.numChunks == 0U) {
            return;
        }
        const uint32_t numSegs = (si.numChunks + t_.wSeg - 1U) / t_.wSeg;
        const uint32_t ckptStride = (!DisableRecomp && numSegs > 1U && t_.maxCkptPerHead > 0U)
                                        ? ((numSegs + t_.maxCkptPerHead - 1U) / t_.maxCkptPerHead)
                                        : 1U;
        if constexpr (!DisableRecomp) {
            if (numSegs > 1U) {
                if constexpr (UseQkL2) {
                    PhaseACubeRound1Mte2(sub, 0U, si, hk, 0U, false);
                }
                for (uint32_t c = 0U; c < si.numChunks; ++c) {
                    const bool hasNext = (c + 1U < si.numChunks);
                    const uint32_t clen = (si.bos + c * kBt + kBt <= si.eos) ? kBt : (si.eos - (si.bos + c * kBt));
                    const uint32_t par = c & 1U;
                    if constexpr (!UseQkL2) {
                        PhaseACubeRound1Mte2(sub, par, si, hk, c, false);
                    }
                    PhaseACubeRound1Compute(sub, par, clen, hasNext, false);
                    if constexpr (UseQkL2) {
                        if (hasNext) { PhaseACubeRound1Mte2(sub, par ^ 1U, si, hk, c + 1U, false); }
                    }
                    if (hasNext) { PhaseACubeRound2(sub, par, clen, false); }
                }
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
                    if constexpr (UseQkL2) {
                        if (fwdStart < fwdEnd) {
                            PhaseACubeRound1Mte2(sub, 0U, si, hk, fwdStart, false);
                        }
                    }
                    for (uint32_t c = fwdStart; c < fwdEnd; ++c) {
                        const bool hasNext = (c + 1U < fwdEnd);
                        const uint32_t clen = (si.bos + c * kBt + kBt <= si.eos) ? kBt : (si.eos - (si.bos + c * kBt));
                        const uint32_t par = (c - fwdStart) & 1U;
                        if constexpr (!UseQkL2) {
                            PhaseACubeRound1Mte2(sub, par, si, hk, c, false);
                        }
                        PhaseACubeRound1Compute(sub, par, clen, hasNext, false);
                        if constexpr (UseQkL2) {
                            if (hasNext) { PhaseACubeRound1Mte2(sub, par ^ 1U, si, hk, c + 1U, false); }
                        }
                        if (hasNext) { PhaseACubeRound2(sub, par, clen, false); }
                    }
                }
                AicWaitAiv<PIPE_MTE2>(sub, kFlagV2C_3);
                AicSignalAiv<PIPE_FIX>(sub, kFlagC2V_3);
            }
            if constexpr (UseQkL2) {
                if (segChunks > 0U) {
                    FusedBCCubeRound1Mte2(sub, 0U, si, hk, winH, segStart + segChunks - 1U, segChunks - 1U, false);
                }
            }
            for (uint32_t step = 0U; step < segChunks; ++step) {
                const uint32_t par = step & 1U;
                const uint32_t lcu = segChunks - 1U - step;
                const uint32_t c = segStart + lcu;
                const uint32_t clen = (si.bos + c * kBt + kBt <= si.eos) ? kBt : (si.eos - (si.bos + c * kBt));
                if constexpr (!UseQkL2) {
                    FusedBCCubeRound1Mte2(sub, par, si, hk, winH, c, lcu, false);
                }
                FusedBCCubeRound1Compute(sub, par, clen, false, false);
                FusedBCCubeRound2A(sub, par);
                if constexpr (UseQkL2) {
                    if (step + 1U < segChunks) {
                        FusedBCCubeRound1Mte2(sub, par ^ 1U, si, hk, winH, c - 1U, lcu - 1U, false);
                    }
                }
                FusedBCCubeRound2B(sub, par, clen, false, false);
                FusedBCCubeRound3Pre(sub, par);
                FusedBCCubeRound3Main(sub, par, clen, false, false);
                FusedBCCubeRound4(sub, par, clen, false);
            }
        }
    }

    __aicore__ inline void ProcessPerCoreG1()
    {
        const uint32_t totalTasks = t_.numSeqs * t_.HK;
        const uint32_t totalPairs = (totalTasks + 1U) / 2U;
        const uint32_t winH0 = coreId_ * 2U;
        const uint32_t winH1 = coreId_ * 2U + 1U;

        uint32_t seqOrder[kMaxLptSeqs];
        bool useLpt = false;
        BuildLptSeqOrder(t_, seqMetaGm_, seqOrder, useLpt);

        const uint32_t numRounds = (totalPairs + t_.coreNum - 1U) / t_.coreNum;
        for (uint32_t roundIdx = 0U; roundIdx < numRounds; ++roundIdx) {
            const uint32_t p = GetSerpentineTaskIdx(roundIdx, coreId_, t_.coreNum);
            if (p >= totalPairs) {
                continue;
            }
            const uint32_t t0Idx = p * 2U;
            const bool has1 = (t0Idx + 1U < totalTasks);
            const uint32_t sOrd0 = t0Idx / t_.HK;
            const uint32_t seq0 = useLpt ? seqOrder[sOrd0] : sOrd0;
            const uint32_t hk0 = t0Idx % t_.HK;
            SeqInfo si0;
            GetSeqInfo(seq0, t_, seqMetaGm_, si0);

            SeqInfo si1{};
            uint32_t hk1 = 0U;
            if (has1) {
                const uint32_t sOrd1 = (t0Idx + 1U) / t_.HK;
                const uint32_t seq1 = useLpt ? seqOrder[sOrd1] : sOrd1;
                hk1 = (t0Idx + 1U) % t_.HK;
                GetSeqInfo(seq1, t_, seqMetaGm_, si1);
            }

            if (has1 && si0.numChunks > 0U && si0.numChunks == si1.numChunks) {
                const uint32_t numSegs = (si0.numChunks + t_.wSeg - 1U) / t_.wSeg;
                const uint32_t ckptStride = (!DisableRecomp && numSegs > 1U && t_.maxCkptPerHead > 0U)
                                                ? ((numSegs + t_.maxCkptPerHead - 1U) / t_.maxCkptPerHead)
                                                : 1U;
                if constexpr (!DisableRecomp) {
                    if (numSegs > 1U) {
                        RunPhaseACubePair(si0, hk0, 0U, si0.numChunks,
                                          true, si1, hk1, 0U, si1.numChunks, false);
                    }
                }
                for (int32_t seg = static_cast<int32_t>(numSegs) - 1; seg >= 0; --seg) {
                    const uint32_t segU = static_cast<uint32_t>(seg);
                    uint32_t segStart = 0U, segChunks = 0U;
                    ComputeFusedSegSpan(si0.numChunks, t_.wSeg, segU, segStart, segChunks);
                    if constexpr (!DisableRecomp) {
                        if (numSegs == 1U || segU < numSegs - 1U) {
                            const uint32_t ckptSeg = (segU == 0U) ? 0U : ((segU / ckptStride) * ckptStride);
                            uint32_t fwdStart = 0U, dummy = 0U;
                            ComputeFusedSegSpan(si0.numChunks, t_.wSeg, ckptSeg, fwdStart, dummy);
                            const uint32_t fwdEnd = segStart + segChunks;
                            RunPhaseACubePair(si0, hk0, fwdStart, fwdEnd,
                                              true, si1, hk1, fwdStart, fwdEnd, false);
                        }
                        LocalCoreBarrier(true);
                    }
                    RunFusedBCCubePair(si0, hk0, winH0, segStart, segChunks,
                                       true, si1, hk1, winH1, segStart, segChunks, false);
                }
            } else {
                if (si0.numChunks > 0U) { RunPerCoreG1SingleSub(0U, si0, hk0, winH0); }
                if (has1 && si1.numChunks > 0U) { RunPerCoreG1SingleSub(1U, si1, hk1, winH1); }
            }
        }
    }

    FlashGdnGradTilingData t_{};
    OnChipBuffer buf_{};
    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, doGm_;
    GlobalTensor<bfloat16_t> vNewWinGm_;
    GlobalTensor<int64_t> seqMetaGm_;
    LocalTensor<bfloat16_t> l0A_[2];
    LocalTensor<bfloat16_t> l0B_[2];
    LocalTensor<float> l0C_[2];
    uint32_t coreId_{0};
    uint32_t slot_{0};
};

}  // namespace GdnBwd32

#endif  // FLASH_GDN_GRAD_CUBE_H
