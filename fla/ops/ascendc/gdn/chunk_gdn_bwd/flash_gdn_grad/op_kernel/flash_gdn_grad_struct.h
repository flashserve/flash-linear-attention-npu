/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef FLASH_GDN_GRAD_STRUCT_H
#define FLASH_GDN_GRAD_STRUCT_H

#include <cstdint>

// Layout codes:
//   0 = BNSD ([B, H, S, D], g/beta=[B, HV, S], do=[B, HV, S, D])
//   1 = BSND ([B, S, H, D], g/beta=[B, S, HV], do=[B, S, HV, D])
//   2 = TND  ([T, H, D],    g/beta=[T, HV],    do=[T, HV, D])
//
// seq_meta layout (when hasSeqMeta != 0):
//   [Nseq * 5] int64: per sequence s -> (batchIdx, start, length, groupBaseRow, groupRows)
//   plus groupLocalPos encoded via packed formula:
//   Actually [Nseq * 6] int64: (batchIdx, start, length, groupBaseRow, groupRows, groupLocalSeqPos)
//   Cache row for (seq s, chunk c, head hv) = groupBaseRow + c * groupRows + groupLocalSeqPos * HV + hv.
//   When hasSeqMeta == 0 (fixed-length padded BSND/BNSD without seqused):
//   batchIdx = s, start = 0, length = T, groupBaseRow = 0, groupRows = B * HV, groupLocalSeqPos = s.

struct FlashGdnGradTilingData {
    uint32_t B;
    uint32_t HK;
    uint32_t HV;
    uint32_t T;
    uint32_t G;
    uint32_t numSeqs;
    uint32_t layoutCode;       // 0=BNSD, 1=BSND, 2=TND
    uint32_t seqMajor;         // 0 for BNSD, 1 for BSND/TND
    uint32_t hasSeqMeta;       // 1 if seq_meta tensor provided (TND or seqused or custom groups)
    uint32_t hasPaddingTail;   // 1 if BSND/BNSD with seqused (must zero gradients in [len, T))

    uint32_t gIsFp32;
    uint32_t betaIsFp32;
    uint32_t useQkL2norm;
    uint32_t useGateInKernel;
    uint32_t useBetaSigmoid;
    uint32_t allowNegEigval;
    uint32_t disableRecompute;
    uint32_t hasInitialState;
    uint32_t hasAqk;
    uint32_t hasALog;
    uint32_t hasDtBias;
    float scale;

    uint32_t coreNum;
    uint32_t hkGrp;
    uint32_t hGrp;
    uint32_t fusedMode;        // 0=SplitPhase, 1=PerCoreFused, 2=SegParallelFused
    uint32_t wSeg;
    uint32_t maxCkptPerHead;   // Mode 1/0: max ckpt slots; Mode 2: maxSegs per head
    uint32_t seqBatch;
    uint32_t p12VSplit;        // Mode 2 Pass 1/2 V-dimension split factor in {1, 2, 4} for low-head parallelism

    uint64_t offHWin;
    uint64_t offDhWin;
    uint64_t offVnewWin;
    uint64_t offDuWin;
    uint64_t offWWin;
    uint64_t offHCkpt;
    uint64_t offDhCarry;
    uint64_t offScalarWin;
    uint64_t offParamReduce;   // [coreNum * 2 * HV * 2] FP32 deterministic (dA_log, ddt_bias) reduction
    uint64_t userWorkspaceBytes;
};

#endif  // FLASH_GDN_GRAD_STRUCT_H
