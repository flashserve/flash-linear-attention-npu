// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "flashgdn_features.h"

namespace FlashGdn::Stream32 {
constexpr uint32_t NEGK = 0, QG = 8192, VB = 16384, KRES = 24576;
constexpr uint32_t GAMMA = 32768, SOL = 36864, ATT = 38912;
// A2 的 WriteGmBypassDCache 仅支持每 128 B 中的前 32 B；不同代数使用独立对齐行。
// γ 高低位后有 3 KiB 空隙，末 2 KiB 与解和注意力高位连续。
constexpr uint32_t ATT_LOW = SOL - 2048;
static_assert(GAMMA + 1024 <= ATT_LOW && SOL + 2048 == ATT);
constexpr uint32_t QG_LOW = ATT + 2048;
static_assert(RECORD == QG_LOW + 8192);
using DeviceAddress = __gm__ uint8_t *;
struct Job {
    DeviceAddress q, k, v, g, beta, o, seed, ht, rec, score, flag, scoreFlag, eye, zero;
    DeviceAddress nextHistory;
    uint64_t qStride, kStride, vStride, gStride, betaStride, outStride;
    uint32_t valid, local, epoch, gateLane;
    float scale;
    bool first, last;
};

__aicore__ inline void Post(GM_ADDR ptr, uint32_t value)
{
    AscendC::WriteGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t *>(ptr), static_cast<int32_t>(value));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void Wait(GM_ADDR ptr, uint32_t value)
{
    while (AscendC::ReadGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t *>(ptr)) <
           static_cast<int32_t>(value)) {}
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void PublishFactor(const Job &j) { Post(j.flag, j.epoch); }
__aicore__ inline void PublishSolve(const Job &j) { Post(j.flag + LINE, j.epoch); }
__aicore__ inline void WaitScore(const Job &j) { Wait(j.scoreFlag, 1); }
__aicore__ inline void WaitSolve(const Job &j) { Wait(j.flag + LINE, j.epoch); }
__aicore__ inline void Release(const Job &j) { Post(j.flag + 2 * LINE, j.epoch); }
} // namespace FlashGdn::Stream32

#include "flashgdn_pipe_score.h"
#include "flashgdn_pipe_vec.h"
#include "flashgdn_pipe_state.h"

namespace FlashGdn::Stream32 {
// 窗内打分表只写一次。跨窗复用前，各个 V 头必须已消费完这一窗的分数。
struct Plan {
    uint32_t total, scores, states, hv, hk, ratio, tokens, seqs;
    uint64_t chains, slots, scoreCount, flagsBytes;
    bool packed, hasSeed;
    DeviceAddress q, k, v, g, beta, o, init, ht, eye, zero, seeds, records, flags, matrices, ready;
    AscendC::GlobalTensor<int64_t> cu;
    AscendC::GlobalTensor<int64_t> historyBases;
    DeviceAddress history = nullptr;
    uint64_t chunks;
    uint32_t rowBase, windowRows, skip;
    bool spill, prefixed;
    DeviceAddress carry;
    uint32_t mask;
    float scale;

    __aicore__ inline bool Setup(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user, GM_ADDR seq,
                                GM_ADDR indices, GM_ADDR h, const Features::Window &w)
    {
        total = t.cubeCores;
        scores = t.scoreCores;
        states = t.stateCores;
        hv = t.valueHeads;
        hk = t.keyHeads;
        ratio = hv / hk;
        tokens = t.tokens;
        seqs = w.sequences;
        rowBase = w.start;
        windowRows = w.rows;
        skip = w.skip;
        spill = w.spill;
        carry = user + t.carryOffset;
        chains = uint64_t(seqs) * hv;
        packed = t.isVarlen;
        hasSeed = t.hasInitialState;
        scale = t.scale;
        mask = t.tokenMajorMask;
        if (t.features & Features::kNorm) mask |= 3;
        prefixed = t.features & Features::kKeep;
        if (prefixed || (t.features & Features::kGate)) mask |= 8;
        if (t.features & Features::kSigmoid) mask |= 16;
        if (packed) cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(seq) + w.first);
        if (t.features & Features::kHistory) {
            history = h;
            chunks = t.chunks;
            if (packed) {
                historyBases.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices) + 2 * t.chunks + w.first);
            } else {
                history += w.first * chunks * hv * kSeedBytes;
            }
        }
        slots = states * DEPTH;
        scoreCount = t.scoreSlots;
        flags = user;
        ready = flags + slots * 3 * LINE;
        flagsBytes = (slots * 3 + scoreCount) * LINE;
        // ValidContract 已限定链数与总块头数，按实际布局计算最后一个分数槽的末端。
        const uint64_t required = flagsBytes + kSeedBytes + kEyeBytes + (hasSeed ? chains * kSeedBytes : 0) +
                                  slots * RECORD + scoreCount * kScoreBytes;
        if (required > t.streamBytes) return false;
        zero = flags + flagsBytes;
        eye = zero + kSeedBytes;
        seeds = eye + kEyeBytes;
        records = seeds + (hasSeed ? chains * kSeedBytes : 0);
        matrices = records + slots * RECORD;
        return true;
    }
    __aicore__ inline uint32_t Begin(uint32_t s) const
    {
        return packed && s != 0 ? static_cast<uint32_t>(cu.GetValue(s)) - rowBase : 0;
    }
    __aicore__ inline uint32_t Length(uint32_t s) const
    {
        if (!packed) return windowRows;
        const uint32_t end = s + 1 == seqs ? windowRows : static_cast<uint32_t>(cu.GetValue(s + 1)) - rowBase;
        return end - Begin(s);
    }
    __aicore__ inline DeviceAddress FirstHistory(uint32_t s, uint32_t head) const
    {
        const uint64_t base = packed ? static_cast<uint64_t>(historyBases.GetValue(s)) : s * chunks;
        return history + ((base + (s == 0 ? skip : 0)) * hv + head) * kSeedBytes;
    }
    __aicore__ inline uint64_t Row(uint64_t batch, uint32_t row, uint32_t head, uint32_t heads, uint32_t bit) const
    {
        return batch * tokens * heads + ((mask & bit) ? uint64_t(row) * heads + head :
                                                        uint64_t(head) * tokens + row);
    }
    __aicore__ inline void Bind(Job &j, uint32_t s, uint32_t h, uint32_t start,
                               uint32_t length, uint32_t c) const
    {
        const uint32_t kh = h / ratio;
        const uint64_t b = packed ? 0 : s;
        const uint32_t row = start + 32 * c;
        const uint32_t left = length - 32 * c;
        j.local = c;
        j.first = c == 0;
        j.last = left <= 32;
        j.valid = j.last ? left : 32;
        j.scale = scale;
        j.qStride = (mask & 1 ? uint64_t(hk) : 1) * 128;
        j.kStride = (mask & 2 ? uint64_t(hk) : 1) * 128;
        j.vStride = (mask & 4 ? uint64_t(hv) : 1) * 128;
        j.gStride = mask & 8 ? hv : 1;
        j.betaStride = mask & 16 ? hv : 1;
        // 相邻列必须同一行。短行满块连续读两列的包围区间，短行尾块回退单列。
        j.gateLane = (mask & 24U) == 24U && (j.valid == 32 || j.gStride >= 128 / sizeof(float)) &&
                     j.gStride == j.betaStride && ratio > 1 && (h ^ 1U) < hv &&
                     hv - 2 <= UINT32_MAX / sizeof(float) ? (h & 1U) : 2U;
        j.outStride = uint64_t(hv) * 128;
        j.q = q + Row(b,row,kh,hk,1) * 256;
        j.k = k + Row(b,row,kh,hk,2) * 256;
        j.v = v + Row(b,row,h,hv,4) * 256;
        j.g = g + Row(b,row,h,hv,8) * 4;
        j.beta = beta + Row(b,row,h,hv,16) * 4;
        j.o = o + ((b * tokens + row) * hv + h) * 256;
        const uint64_t chain = uint64_t(s) * hv + h;
        j.ht = ht ? ht + chain * 65536 : nullptr;
        j.seed = hasSeed ? seeds + chain * 32768 : zero;
        j.eye = eye;
        j.zero = zero;
        // 相邻序列的起点之差至少为 ceil(length/32)，尾块独占一份。
        const uint64_t sc = (((b * tokens + start) / 32 + s + c) * hk + kh);
        j.score = matrices + sc * 8192;
        j.scoreFlag = ready + sc * LINE;
    }

#if defined(__DAV_C220_VEC__)
    __aicore__ inline void Initialize(uint32_t id)
    {
        using AscendC::HardEvent;
        using Features::Fence;
        constexpr uint32_t tile = 16384;
        auto x = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, 0, tile);
        auto y = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECCALC, tile * 4, tile);
        AscendC::GlobalTensor<float> clear, src;
        AscendC::GlobalTensor<bfloat16_t> seedGm, identity;
        clear.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(flags));
        const uint64_t count = flagsBytes / 4 + 8192;
        AscendC::Duplicate(x, 0.0f, tile);
        Fence<HardEvent::V_MTE3>();
        for (uint64_t i = uint64_t(id) * tile; i < count; i += 2 * total * tile) {
            AscendC::DataCopy(clear[i], x, static_cast<uint32_t>(count - i > tile ? tile : count - i));
        }
        if (id == 0) {
            // 只有 0 号 AIV 需要把清零搬出源改为单位阵。
            Fence<HardEvent::MTE3_S>();
            for (uint32_t i = 0; i < 32; ++i) x.SetValue(33 * i, 1.0f);
            Fence<HardEvent::S_V>();
            AscendC::Cast(y, x, AscendC::RoundMode::CAST_RINT, 1024);
            Fence<HardEvent::V_MTE3>();
            identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(eye));
            AscendC::DataCopy(identity, y, 1024);
        }
        if ((!hasSeed && !history) || id >= chains) return;
        if (hasSeed) {
            // 初态首次搬入会覆盖 x；0 号核还需等单位阵写回完才能复用 y。
            Fence<HardEvent::MTE3_MTE2>();
            seedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(seeds));
            src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(init));
        } else {
            // 没有初态时，每个首块只读同一个零矩阵，不需要逐链等搬出。
            if (id == 0) Fence<HardEvent::MTE3_V>();
            AscendC::Duplicate(y.template ReinterpretCast<uint16_t>(), uint16_t{0}, tile);
            Fence<HardEvent::V_MTE3>();
        }
        const uint32_t stride = 2 * total;
        for (uint64_t ch = id; ch < chains; ch += stride) {
            if (hasSeed) {
                AscendC::DataCopy(x, src[ch * tile], tile);
                Fence<HardEvent::MTE2_V>();
                AscendC::Cast(y, x, AscendC::RoundMode::CAST_RINT, tile);
                Fence<HardEvent::V_MTE3>();
                AscendC::DataCopy(seedGm[ch * tile], y, tile);
            }
            if (history && !(skip && ch < hv) && Length(ch / hv) != 0) {
                AscendC::GlobalTensor<bfloat16_t> first;
                first.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(FirstHistory(ch / hv, ch % hv)));
                AscendC::DataCopy(first, y, tile);
            }
            if (hasSeed && ch + stride < chains) {
                // MTE2 可先复用 x，下一次 Cast 必须等 y 的两个读者结束。
                Fence<HardEvent::V_MTE2>();
                Fence<HardEvent::MTE3_V>();
            }
        }
    }
#endif
#if defined(__DAV_C220_CUBE__)
    __aicore__ inline void ProduceScorePair(uint32_t rank)
    {
        PairedScoreCube kernel{};
        // 按状态链消费次序产生 KK/QK。每组共享 K 的第一个 V 头触发一次生产。
        for (uint64_t first = 0; first < chains; first += states) {
            uint64_t limit = first + states < chains ? first + states : chains;
            uint64_t beginKey = (first + ratio - 1) / ratio;
            uint64_t endKey = (limit + ratio - 1) / ratio;
            if (beginKey == endKey) continue;
            uint32_t maxLen = 0;
            for (uint32_t s = beginKey / hk; s <= (endKey - 1) / hk; ++s) {
                uint32_t len = Length(s);
                maxLen = len > maxLen ? len : maxLen;
            }
            const uint32_t keys = endKey - beginKey;
            const uint64_t jobs = ((uint64_t(maxLen) + 63) / 64) * keys;
            for (uint64_t x = rank; x < jobs; x += scores) {
                uint32_t idx = beginKey + x % keys;
                uint32_t c = x / keys;
                uint32_t s = idx / hk;
                uint32_t length = Length(s);
                if (64 * c >= length) continue;
                const uint32_t rows = length - 64 * c;
                Job j{};
                Bind(j, s, (idx % hk) * ratio, Begin(s), length, 2 * c);
                kernel.Run(j, rows < 64 ? rows : 64, hk);
            }
        }
        // 包括单任务、奇数任务和跨序列最后一个有效块。
        kernel.Finish();
    }
    __aicore__ inline void ProduceScores(uint32_t rank)
    {
        ScoreCube kernel{};
        // 按状态链消费次序产生 KK/QK。每组共享 K 的第一个 V 头触发一次生产。
        for (uint64_t first = 0; first < chains; first += states) {
            uint64_t limit = first + states < chains ? first + states : chains;
            uint64_t beginKey = (first + ratio - 1) / ratio;
            uint64_t endKey = (limit + ratio - 1) / ratio;
            if (beginKey == endKey) continue;
            uint32_t maxLen = 0;
            for (uint32_t s = beginKey / hk; s <= (endKey - 1) / hk; ++s) {
                uint32_t len = Length(s);
                maxLen = len > maxLen ? len : maxLen;
            }
            const uint32_t keys = endKey - beginKey;
            const uint64_t jobs = uint64_t((maxLen + 31) / 32) * keys;
            for (uint64_t x = rank; x < jobs; x += scores) {
                uint32_t idx = beginKey + x % keys;
                uint32_t c = x / keys;
                uint32_t s = idx / hk;
                uint32_t length = Length(s);
                if (32 * c >= length) continue;
                Job j{};
                Bind(j, s, (idx % hk) * ratio, Begin(s), length, c);
                kernel.Run(j);
            }
        }
        // 包括单任务、奇数任务和跨序列最后一个有效块。
        kernel.Finish();
    }
#endif
    // 每个周期的完整轮次后，供给多一个 Vector 的双流组再取一轮完整链。
    // 链内没有重分配。与 Vector 游标共用该步进，打分仍按全局链号产生。
    __aicore__ inline uint64_t Advance(uint64_t chain, uint32_t cid) const
    {
        if (scores == (total + 4) / 5) return chain + states;
        const uint32_t bonus = 2 * ((2 * total) % (states / 2));
        // 分配给宽、窄双流组的完整链轮数与各自可用的生产者数量一致。
        const uint32_t full = ((2 * total) / (states / 2)) * states;
        const uint32_t offset = static_cast<uint32_t>(chain % (full + bonus));
        if (offset >= full) return chain + bonus;
        if (cid >= bonus && offset >= full - states) return chain + states + bonus;
        return chain + states;
    }
    // 仅旋转完整轮内等宽供给的后缀。轮首偏两个头时，使每四条相邻流从同一 K 头内起步。
    // Advance 和记录槽仍按逻辑编号前进，绑定输入和状态时统一映射为物理链。
    __aicore__ inline uint64_t HeadChain(uint64_t logical, uint32_t cid) const
    {
        if (scores == (total + 4) / 5 || (ratio & 3U) != 0) return logical;
        const uint32_t first = 2 * ((2 * total) % (states / 2));
        const uint64_t wave = logical - cid;
        if (cid < first || (first & 3U) != 0 || (wave & 3U) != 2 || wave + states > chains)
            return logical;
        return cid + 2 < states ? logical + 2 : logical - (states - first - 2);
    }
    template<class Op, bool Vector>
    __aicore__ inline void Process(Op &kernel, uint32_t cid, uint32_t start, uint32_t stride)
    {
        kernel.Init();
        uint32_t serial = 0;
        for (uint64_t ch = cid; ch < chains; ch = Advance(ch, cid)) {
            const uint64_t real = HeadChain(ch, cid);
            uint32_t s = real / hv, head = real % hv;
            uint32_t begin = Begin(s), len = Length(s), chunks = (len + 31) / 32;
            DeviceAddress snapshot = nullptr;
            if constexpr (!Vector) {
                if (history && chunks) snapshot = FirstHistory(s, head);
            }
            for (uint32_t c = start; c < chunks; c += stride) {
                Job j{};
                Bind(j, s, head, begin, len, c);
                if constexpr (!Vector) {
                    // Only one sequence straddles a cut. Its next block reads the
                    // same BF16 state the old in-window L1 hand-off would use.
                    if (j.first && skip && s == 0) {
                        j.seed = snapshot ? snapshot : carry + uint64_t(head) * kSeedBytes;
                    }
                    if (j.last && spill && s + 1 == seqs) {
                        j.ht = nullptr;
                        j.nextHistory = snapshot ? snapshot + uint64_t(hv) * kSeedBytes :
                                                   carry + uint64_t(head) * kSeedBytes;
                    } else if (snapshot && !j.last) {
                        snapshot += uint64_t(hv) * kSeedBytes;
                        j.nextHistory = snapshot;
                    }
                }
                uint32_t pos = serial + c;
                uint32_t slot = cid * DEPTH + pos % DEPTH;
                j.epoch = pos / DEPTH + 1;
                j.rec = records + uint64_t(slot) * RECORD;
                j.flag = flags + slot * 3 * LINE;
                if constexpr (Vector) {
                    if (j.epoch > 1) Wait(j.flag + 2 * LINE, j.epoch - 1);
                } else {
                    Wait(j.flag, j.epoch);
                }
                kernel.Run(j);
            }
            serial += chunks;
        }
    }
#if defined(__DAV_C220_VEC__)
    // 两条递推流共享一组生产者。各流继续使用自己的序号、记录槽及代次。
    // 相邻两流独立编号，每个生产者处理各自流上相同的模组宽余数。
    struct StreamCursor {
        uint64_t chain;
        uint32_t cid, pos, step;
        uint32_t first, end, seq, head, start, len;
        Job job;
    };
    __aicore__ inline bool NextBlock(StreamCursor &x)
    {
        while (x.pos >= x.end) {
            if (x.chain >= chains) return false;
            const uint64_t real = HeadChain(x.chain, x.cid);
            x.seq = real / hv;
            x.head = real % hv;
            x.start = Begin(x.seq);
            x.len = Length(x.seq);
            x.first = x.end;
            x.end += (x.len + 31) / 32;
            x.chain = Advance(x.chain, x.cid);
        }
        Job &j = x.job;
        Bind(j, x.seq, x.head, x.start, x.len, x.pos - x.first);
        const uint32_t slot = x.cid * DEPTH + x.pos % DEPTH;
        j.epoch = x.pos / DEPTH + 1;
        j.rec = records + uint64_t(slot) * RECORD;
        j.flag = flags + slot * 3 * LINE;
        x.pos += x.step;
        return true;
    }
    __aicore__ inline bool SlotReady(const Job &j)
    {
        return j.epoch <= 1 || AscendC::ReadGmBypassDCache<int32_t>(
            reinterpret_cast<__gm__ int32_t *>(j.flag + 2 * LINE)) >= static_cast<int32_t>(j.epoch - 1);
    }
    __aicore__ inline bool ScoreReady(const Job &j)
    {
        return AscendC::ReadGmBypassDCache<int32_t>(
            reinterpret_cast<__gm__ int32_t *>(j.scoreFlag)) >= 1;
    }
    // 两个相邻流对共用同一批 Vector。每条流仍有独立的序号、代次和解通知。
    __aicore__ inline void ProcessFour(PrepareVec &kernel, uint32_t basePair,
                                       uint32_t lane, uint32_t width)
    {
        StreamCursor x[4]{};
        uint32_t live = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            x[i].chain = x[i].cid = basePair * 2 + i;
            x[i].pos = lane;
            x[i].step = width;
            if (NextBlock(x[i])) live |= 1U << i;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<event_t>(0));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<event_t>(0));
        // 从不同流启动，按轮转次序只取可写槽，不为命中等待另一条流。
        uint32_t next = (lane & 1U) * 2U;
        while (live != 0) {
            uint32_t i = next;
            while ((live & (1U << i)) == 0 || !SlotReady(x[i].job)) {
                i = (i + 1U) & 3U;
                if (i == next) {
                    kernel.FinishSolve();
                }
            }
            next = (i + 1U) & 3U;
            kernel.Run<true>(x[i].job);
            if (!NextBlock(x[i])) live &= ~(1U << i);
        }
        kernel.FinishSolve();
    }

    __aicore__ inline void ProcessPair(PrepareVec &kernel, uint32_t id)
    {
        kernel.Init(hv);
        const uint32_t pairs = states / 2;
        const uint32_t cid = id % pairs;
        const uint32_t lane = id / pairs;
        // 只对能容纳四个同源头的任务、完整相邻两对、同宽且总宽不超过记录深度的组扩展。
        const uint32_t first = cid & ~1U;
        const uint32_t producers = 2 * total;
        const uint32_t width = (producers + pairs - 1 - first) / pairs;
        if (ratio >= 4 && first + 1 < pairs && width * 2 <= DEPTH &&
            width == (producers + pairs - 2 - first) / pairs) {
            ProcessFour(kernel, first, lane * 2 + (cid & 1U), width * 2);
            return;
        }
        StreamCursor a{}, b{};
        a.chain = a.cid = 2 * cid;
        b.chain = b.cid = a.cid + 1;
        a.pos = b.pos = lane;
        a.step = b.step = (2 * total + pairs - 1 - cid) / pairs;
        bool left = NextBlock(a);
        bool right = NextBlock(b);
        // 首次装入依赖初始化。后续装入由前一轮 Solve 前的低位 UB 交接保护。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(static_cast<event_t>(0));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(static_cast<event_t>(0));
        bool preferRight = (lane & 1U) != 0;
        bool diverted = false;
        while (left || right) {
            bool second = !left;
            if (left && right) {
                second = preferRight;
                // 优先保持已有复用。错位且下一个不是同一分数时，让落后一方先尝试一次。
                // 选择不改变就绪要求。偏离轮换后下一轮恢复，不能围着慢流等。
                if (!diverted && a.pos != b.pos &&
                    (second ? b.job : a.job).score != kernel.prevScore) {
                    second = b.pos < a.pos;
                }
                // 仅在两边槽都忙时轮询。分数相同可直接开始准备，异步等分留在发布因子后。
                if (!SlotReady(second ? b.job : a.job)) {
                    second = !second;
                    if (!SlotReady(second ? b.job : a.job)) {
                        kernel.FinishSolve();
                        do { second = !second; } while (!SlotReady(second ? b.job : a.job));
                    }
                }
                const Job &pick = second ? b.job : a.job;
                const Job &peer = second ? a.job : b.job;
                if (pick.score != peer.score && !ScoreReady(pick) && SlotReady(peer) && ScoreReady(peer)) {
                    second = !second;
                }
                diverted = second != preferRight;
                preferRight = !second;
            }
            const Job &j = second ? b.job : a.job;

            kernel.Run<true>(j);
            if (second) right = NextBlock(b);
            else left = NextBlock(a);
        }
        kernel.FinishSolve();
    }
#endif
    __aicore__ inline void Run()
    {
        const uint32_t id = AscendC::GetBlockIdx();
#if defined(__DAV_C220_VEC__)
        Initialize(id);
#endif
        // 所有核等 flags、eye、seed 和首块 h 发布；DAV220 的 SyncAll 已含本核屏障。
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
        if (id < scores) {
            if (ratio == 1 && (packed ? windowRows : windowRows * static_cast<uint64_t>(seqs)) > 32ULL * seqs && 2ULL * chains > 5ULL * scores * ((chains + states - 1) / states)) ProduceScorePair(id);
            else ProduceScores(id);
        }
        // 单组时先发布全部分数，再由同一个 AIC 依次消费状态链；不需要其他算子的内核。
        if (id >= scores || total == 1) {
            if (total == 1) AscendC::PipeBarrier<PIPE_ALL>();
            StateCube kernel;
            Process<StateCube, false>(kernel, total == 1 ? 0 : id - scores, 0, 1);
        }
#elif defined(__DAV_C220_VEC__)
        PrepareVec kernel;
        kernel.prefixed = prefixed;
        if (states * 5 == total * 4 || scores < (total + 4) / 5) {
            ProcessPair(kernel, id);
        } else {
            const uint32_t cid = id % states;
            Process<PrepareVec, true>(kernel, cid, id / states, (2 * total + states - 1 - cid) / states);
        }
#endif
        // 后续跨核读状态由调用者同步，否则由本次发射的 TPipe 统一收尾。
    }
};
} // namespace FlashGdn::Stream32
