// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. BT32：单个 AIC 持有完整 128 列的 H/O 递推链。
#ifndef FLA_FLASHGDN_PIPE_STATE_H
#define FLA_FLASHGDN_PIPE_STATE_H

namespace FlashGdn::Stream32 {
#if defined(__DAV_C220_CUBE__)

struct StateCube {
    // L1（KiB）：K-/Q/V 合用 [0,24)，I 28，Kres [52,60)，注意力低位/解/高位 [60,66)，
    // Corr/Vnew 32/40，Gamma 48，H 双槽 80/112，QG 低位 144，最高 152。
    // L0A 最高 64 KiB，L0B 最高 49 KiB；L0C 的 H 为 [64,128) KiB。
    static constexpr uint32_t KB = 1024;
    static constexpr AscendC::FixpipeConfig NZ{AscendC::CO2Layout::NZ, false};
    static constexpr AscendC::FixpipeConfig ND{AscendC::CO2Layout::ROW_MAJOR, false};
    AscendC::LocalTensor<bfloat16_t> l1, a, b;
    AscendC::LocalTensor<float> c;
    bool constantsLoaded{false};

    template<AscendC::HardEvent Event>
    __aicore__ inline void Fence()
    {
        AscendC::SetFlag<Event>(static_cast<event_t>(0));
        AscendC::WaitFlag<Event>(static_cast<event_t>(0));
    }

    template<uint32_t Rows, uint32_t Cols>
    __aicore__ inline void ReadNd(uint32_t dstBytes, GM_ADDR src)
    {
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
        AscendC::Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = Rows;
        p.dValue = Cols;
        p.srcDValue = Cols;
        p.dstNzNStride = 1;
        p.dstNzC0Stride = Rows;
        AscendC::DataCopy(l1[dstBytes / 2], gm, p);
    }

    // NZ [K/16,M/16,16,16] -> L0A [M/16,K/16,16,16]。
    template<uint32_t Rows, uint32_t Inner, uint32_t Leading = Rows>
    __aicore__ inline void Left(uint32_t dstBytes, uint32_t srcBytes)
    {
        AscendC::LoadData2DParams p{};
        p.repeatTimes = Inner / 16;
        p.srcStride = Leading / 16;
        p.dstGap = 0;
        p.ifTranspose = false;
        for (uint32_t row = 0; row < Rows / 16; ++row) {
            AscendC::LoadData(a[dstBytes / 2 + row * Inner * 16],
                             l1[srcBytes / 2 + row * 256], p);
        }
    }

    template<uint32_t Inner, uint32_t Cols, uint32_t Leading = Inner>
    __aicore__ inline void Right(uint32_t dstBytes, uint32_t srcBytes)
    {
        AscendC::LoadData2DParams p{};
        p.repeatTimes = Cols / 16;
        p.srcStride = Leading / 16;
        p.dstGap = 0;
        p.ifTranspose = true;
        for (uint32_t k = 0; k < Inner / 16; ++k) {
            AscendC::LoadData(b[dstBytes / 2 + k * Cols * 16],
                             l1[srcBytes / 2 + k * 256], p);
        }
    }

    __aicore__ inline void Multiply(uint32_t dstBytes, uint32_t leftBytes,
                                    uint32_t rightBytes, uint32_t rows,
                                    uint32_t inner, bool initialize, uint32_t columns = 128)
    {
        AscendC::MmadParams p{};
        p.m = rows;
        p.n = columns;
        p.k = inner;
        p.cmatrixInitVal = initialize;
        AscendC::Mmad(c[dstBytes / 4], a[leftBytes / 2], b[rightBytes / 2], p);
    }

    __aicore__ inline void StoreNz(uint32_t dstBytes, uint32_t srcBytes, uint32_t rows)
    {
        auto p = AscendC::FixpipeParamsV220(128, rows, rows, rows, false);
        p.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, NZ>(l1[dstBytes / 2], c[srcBytes / 4], p);
    }

    __aicore__ inline void Init()
    {
        l1 = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, 0, 152 * KB / 2);
        a = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2, 0, 64 * KB / 2);
        b = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2, 0, 48 * KB / 2 + 512);
        c = AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 0, 128 * KB / 4);
        constantsLoaded = false;
    }

    __aicore__ inline void Run(const Job &j)
    {
        const uint32_t oldH = (80 + 32 * (j.local & 1U)) * KB;
        const uint32_t newH = (112 - 32 * (j.local & 1U)) * KB;
        if (!constantsLoaded) {
            ReadNd<128, 128>(48 * KB, j.zero);
            ReadNd<32, 32>(28 * KB, j.eye);
        }
        if (j.first) ReadNd<128, 128>(oldH, j.seed);
        // 三份 32×128 在 GM 连续，视为一个 96×128，NZ 每列六个块。
        ReadNd<96, 128>(0, j.rec);
        // 首批仅等 NEGK、QG 高位、VB 和必要的初态。低位与 γ 在同一因子通知后已可读。
        Fence<AscendC::HardEvent::MTE2_MTE1>();
        ReadNd<32, 128>(144 * KB, j.rec + QG_LOW);
        AscendC::GlobalTensor<bfloat16_t> gamma;
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.rec + 32768));
        AscendC::DataCopy(l1[48*KB/2],gamma,512);
        if (!constantsLoaded) {
            Left<32, 32>(28 * KB, 28 * KB);
            constantsLoaded = true;
        }
        Left<32, 128, 96>(0, 0);
        Left<32, 128, 96>(8 * KB, 1 * KB);
        // 链首由本块加载种子。链内的 H 已由前一块发起装载，与本批其余 L0 操作数共同交接。
        if (j.first) Right<128, 128>(0, oldH);
        Right<32, 128, 96>(32 * KB, 2 * KB);
        Fence<AscendC::HardEvent::MTE1_M>();

        // L0A 高 32 KiB 已交接，旧 H 已就绪。预装与 Corr 的计算和写回重叠。
        AscendC::LoadData2DParams stateBlocks{};
        stateBlocks.repeatTimes = 64;
        stateBlocks.srcStride = 1;
        stateBlocks.dstGap = 0;
        stateBlocks.ifTranspose = false;
        AscendC::LoadData(a[32 * KB / 2], l1[oldH / 2], stateBlocks);

        // Corr 的两项在同一个 FP32 L0C 内相加，只在合并后舍入。
        Multiply(32 * KB, 0, 0, 32, 128, true);
        Multiply(32 * KB, 28 * KB, 32 * KB, 32, 32, false);
        Fence<AscendC::HardEvent::M_FIX>();
        StoreNz(32 * KB, 32 * KB, 32);
        Fence<AscendC::HardEvent::FIX_MTE1>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(0));

        // Qplus·H 与 Gamma·H 独立于三角求解，先发给 Cube。
        // 两份 QG 使用同一个 L0B H，依次累加到同一个 FP32 L0C。
        Multiply(0, 8 * KB, 0, 32, 128, true);
        // Corr 已通过 M→FIX→MTE1 交出 NEGK，低位与 QG 高位乘法并行装入。
        Fence<AscendC::HardEvent::MTE2_MTE1>();
        Left<32, 128>(0, 144 * KB);
        Right<16,16>(48*KB,48*KB);
        Right<16,16>(48*KB+512,48*KB+512);
        Fence<AscendC::HardEvent::MTE1_M>();
        // QG 低位和 γ 已装入，和解更新相互独立。保留各自累加先后。

        WaitSolve(j);
        // KRES、注意力两份及解均在 WaitSolve 后读。
        ReadNd<32, 128>(52 * KB, j.rec + 24576);
        ReadNd<96, 32>(60 * KB, j.rec + ATT_LOW);
        // 本代槽内最后一次读取已下发，确认只在两笔读取都完成后生效。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(0));
        Fence<AscendC::HardEvent::MTE2_MTE1>();
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(0));
        // Kres 行主序 [32,128] 的 NZ 块连续转置，形成 [128,32]。
        AscendC::LoadData2DParams transpose{};
        transpose.repeatTimes = 16;
        transpose.srcStride = 1;
        transpose.dstGap = 0;
        transpose.ifTranspose = true;
        // Kres 独占 [16,24) KiB，跨块复用由块末 M→MTE1 保护。
        AscendC::LoadData(a[16 * KB / 2], l1[52 * KB / 2], transpose);
        // NZ 每列 6 个 16×16 块。解和高位沿用原 L0A，低位放在常量 I 与旧 H 之间。
        Left<64, 32, 96>(24 * KB, 61 * KB);
        Left<32, 32, 96>(30 * KB, 60 * KB);
        Right<32, 128>(32 * KB, 32 * KB);
        Fence<AscendC::HardEvent::MTE1_M>();
        Fence<AscendC::HardEvent::FIX_M>();
        // 保留 32 KiB 处的 FP32 Corr，原地累加 (A-I) * BF16(Corr)。
        Multiply(32 * KB, 24 * KB, 32 * KB, 32, 32, false);
        // 先下发原位累加，确认本代 GM 读取完成后再允许 Vector 复用槽。
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(0));
        Release(j);

        Fence<AscendC::HardEvent::M_FIX>();
        StoreNz(40 * KB, 32 * KB, 32);
        // 这里只读旧 H 和已交接的独立操作数。Fixpipe 读取 Corr 的 [32,48) KiB，
        // 计算仅访问 O 的 [0,16) 或状态的 [64,128)，Vnew 就绪前 M 流可继续工作。
        Multiply(0, 0, 0, 32, 128, false);
        Multiply(64*KB,32*KB,48*KB,1024,16,true,16);
        Multiply(64*KB,32*KB,48*KB+512,1024,16,false,16);
        Fence<AscendC::HardEvent::FIX_MTE1>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        Right<32, 128>(40 * KB, 40 * KB);
        Fence<AscendC::HardEvent::MTE1_M>();

        Multiply(64 * KB, 16 * KB, 40 * KB, 128, 32, false);
        // H 在 [64,128) KiB 已完成。后两次乘法只累加 O 的 [0,16) KiB。
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(1));
        Multiply(0, 26 * KB, 40 * KB, 32, 32, false);
        Multiply(0, 30 * KB, 40 * KB, 32, 32, false);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(1));
        if (j.last && j.ht != nullptr) {
            AscendC::GlobalTensor<float> ht;
            ht.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(j.ht));
            auto p = AscendC::FixpipeParamsV220(128, 128, 128, 128, false);
            p.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe<float, float, ND>(ht, c[64 * KB / 4], p);
        } else if (!j.last) {
            // 在复用 L0C 前导出下一个逻辑块的起始状态。与 L1 递推使用相同舍入。
            if (j.nextHistory != nullptr) {
                AscendC::GlobalTensor<bfloat16_t> history;
                history.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.nextHistory));
                auto p = AscendC::FixpipeParamsV220(128, 128, 128, 128, false);
                p.quantPre = QuantMode_t::F322BF16;
                AscendC::Fixpipe<bfloat16_t, float, ND>(history, c[64 * KB / 4], p);
            }
            StoreNz(newH, 64 * KB, 128);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(1));
        }
        // O 两项都完成才能输出。独立于上面的 H 就绪事件。
        Fence<AscendC::HardEvent::M_FIX>();
        AscendC::GlobalTensor<bfloat16_t> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.o));
        auto p = AscendC::FixpipeParamsV220(128, j.valid, 32,
                                           static_cast<uint32_t>(j.outStride), false);
        p.quantPre = QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t, float, ND>(out, c, p);

        if (j.last) {
            // 链尾恢复完整排空，下一条链可以装入任意种子，单块链不挂跨块事件。
            Fence<AscendC::HardEvent::FIX_MTE1>();
            Fence<AscendC::HardEvent::FIX_MTE2>();
            Fence<AscendC::HardEvent::FIX_M>();
            Fence<AscendC::HardEvent::M_MTE1>();
            Fence<AscendC::HardEvent::FIX_S>();
        } else {
            // 前一笔 M→FIX→MTE1 已保护 H，O 只读 [40,48) KiB 的 Vnew。
            // 预装只写 [0,32) KiB。下一块覆盖其余 L0A/B 前仍等 O 读完。
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(1));
            Right<128, 128>(0, newH);
            Fence<AscendC::HardEvent::M_MTE1>();
            Fence<AscendC::HardEvent::FIX_M>();
        }
    }
};

#endif
} // namespace FlashGdn::Stream32
#endif
