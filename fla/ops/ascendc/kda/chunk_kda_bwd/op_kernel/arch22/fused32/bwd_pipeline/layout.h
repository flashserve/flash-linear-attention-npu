// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../contract.h"
#include "../saved_contract.h"
#include "../p64/contract.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
struct Plan {
    Saved::GroupLayout records;
    KDA::Arch22::Pipeline64::Layout finalize;
    uint64_t finalizeOffset, terminal, accumulator, parameter, betaPartial, exchange, tape, bytes;
    uint64_t rebuildG, rebuildW, rebuildQg, rebuildKg, rebuildVn, rebuildU;
};
inline bool MakePlan(const Config &c, Plan &out) {
    Saved::Layout saved{};
    Plan p{};
    if (!Saved::MakeLayout(c.keys,c.values,1,1,1,saved) ||
        !KDA::Arch22::Pipeline64::MakeLayout(c.keys,c.values,1,1,1,1,0,p.finalize)) return false;
    p.records = saved.group;
    uint64_t cursor = saved.group.bytes;
    auto reserve = [&](uint64_t size, uint64_t &offset) {
        offset = cursor;
        uint64_t aligned;
        return Saved::Align(size,aligned) && Saved::CheckedAdd(cursor,aligned,cursor);
    };
    if (!reserve(p.finalize.groupBytes,p.finalizeOffset) ||
        !reserve(saved.group.record.stateBytes,p.terminal) ||
        !reserve((uint64_t(saved.group.record.paddedK)+1)*4,p.accumulator) ||
        !reserve((uint64_t(saved.group.record.paddedK)+1)*4,p.parameter) ||
        !reserve(2*64*4,p.betaPartial) || !reserve(64,p.exchange)) return false;
    uint64_t tapeBytes = 0;
    if (c.recompute && !Saved::CheckedMul(c.chunks,saved.group.record.stateBytes,tapeBytes)) return false;
    if (!reserve(tapeBytes,p.tape) || cursor > uint64_t(INT64_MAX)) return false;
    if(c.recompute) {
        uint64_t tokens, keyBytes, valueBytes;
        if(!Saved::CheckedMul(c.batch,c.tokens,tokens) ||
           !Saved::CheckedMul(tokens,uint64_t(c.keys)*4,keyBytes) ||
           !Saved::CheckedMul(tokens,uint64_t(c.values)*4,valueBytes))return false;
        if(!reserve(keyBytes,p.rebuildG) || !reserve(keyBytes,p.rebuildW) ||
           !reserve(keyBytes,p.rebuildQg) || !reserve(keyBytes,p.rebuildKg) ||
           !reserve(valueBytes,p.rebuildVn) || !reserve(uint64_t(32)*c.values*4,p.rebuildU))return false;
    }
    if(cursor>uint64_t(INT64_MAX))return false;
    p.bytes=cursor; out=p; return true;
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
