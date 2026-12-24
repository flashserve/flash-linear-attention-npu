// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. BT32：单个 AIC 持有完整 128 列的 H/O 递推链。
#ifndef FLA_FLASHGDN_PIPE_STATE_H
#define FLA_FLASHGDN_PIPE_STATE_H

namespace FlashGdn::Stream32 {
#if defined(__DAV_C220_CUBE__)

struct StateCube {
    // KiB：高位 H 双槽 80/112，低位 H 单槽 144，两个 γI 和 −I 占 48..49.5。
    // L0A 高半分时读三次状态矩阵，L0B 48..49.5 驻留三个对角阵。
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
        l1 = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, 0, 176 * KB / 2);
        a = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2, 0, 64 * KB / 2);
        b = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2, 0, 48 * KB / 2 + 768);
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
            ReadNd<16, 16>(49 * KB, j.eye + 2048);
        }
        if (j.first) {
            ReadNd<128, 128>(oldH, j.seed);
            ReadNd<128, 128>(144 * KB, j.seedLo);
        }
        // 三份 32×128 在 GM 连续，视为一个 96×128，NZ 每列六个块。
        ReadNd<96, 128>(0, j.rec);
        Fence<AscendC::HardEvent::MTE2_MTE1>();
        if (!constantsLoaded) {
            Left<32, 32>(28 * KB, 28 * KB);
            Right<16,16>(49*KB,49*KB);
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
        Multiply(0, 8 * KB, 0, 32, 128, true);
        AscendC::GlobalTensor<bfloat16_t> gamma;
        gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.rec + 32768));
        AscendC::DataCopy(l1[48*KB/2],gamma,512);
        Fence<AscendC::HardEvent::MTE2_MTE1>();
        Right<16,16>(48*KB,48*KB);
        Right<16,16>(48*KB+512,48*KB+512);
        Fence<AscendC::HardEvent::MTE1_M>();
        // 四个乘积都加进同一份 FP32 L0C，低位不参与预测或 O 乘法。
        Multiply(64*KB,32*KB,48*KB,1024,16,true,16);
        Multiply(64*KB,32*KB,48*KB+512,1024,16,false,16);
        Fence<AscendC::HardEvent::M_MTE1>();
        // 双次 1024×16 运算连续读取同一个高半区；低位覆盖前先排空。
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LoadData(a[32*KB/2],l1[144*KB/2],stateBlocks);
        Fence<AscendC::HardEvent::MTE1_M>();
        Multiply(64*KB,32*KB,48*KB,1024,16,false,16);
        Multiply(64*KB,32*KB,48*KB+512,1024,16,false,16);

        WaitSolve(j);
        // KRES 不能在首批读取。解和注意力仍按原顺序连续存放。
        ReadNd<32, 128>(52 * KB, j.rec + 24576);
        ReadNd<64, 32>(24 * KB, j.rec + 36864);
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
        AscendC::LoadData(a[16 * KB / 2], l1[52 * KB / 2], transpose);
        Left<64, 32>(24 * KB, 24 * KB);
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
        Fence<AscendC::HardEvent::FIX_MTE1>();
        Fence<AscendC::HardEvent::FIX_MTE2>();
        Right<32, 128>(40 * KB, 40 * KB);
        Fence<AscendC::HardEvent::MTE1_M>();

        Multiply(64 * KB, 16 * KB, 40 * KB, 128, 32, false);
        Multiply(0, 26 * KB, 40 * KB, 32, 32, false);
        Fence<AscendC::HardEvent::M_FIX>();
        if (j.last) {
            AscendC::GlobalTensor<float> ht;
            ht.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(j.ht));
            auto p = AscendC::FixpipeParamsV220(128, 128, 128, 128, false);
            p.quantPre = QuantMode_t::NoQuant;
            AscendC::Fixpipe<float, float, ND>(ht, c[64 * KB / 4], p);
        } else {
            StoreNz(newH, 64 * KB, 128);
            // FIX 先读完完整 H 才允许原位扣除高位。单槽低位已被本块消费完。
            Fence<AscendC::HardEvent::FIX_MTE1>();
            Fence<AscendC::HardEvent::FIX_M>();
            Fence<AscendC::HardEvent::M_MTE1>();
            AscendC::LoadData(a[32*KB/2],l1[newH/2],stateBlocks);
            Fence<AscendC::HardEvent::MTE1_M>();
            Multiply(64*KB,32*KB,49*KB,1024,16,false,16);
            Fence<AscendC::HardEvent::M_FIX>();
            StoreNz(144*KB,64*KB,128);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(1));
        }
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
            // 上面 X 写回后的 FIX_MTE2 已隔开低位 L1。下一块的 K/Q/V 在
            // [0,24) KiB，可与 [80,144) KiB 的 H 和 GM 输出写回重叠。
            // M 读完才允许 MTE1 复用 L0A/B，FIX 取完输出才允许 M 覆盖 L0C。
            Fence<AscendC::HardEvent::M_MTE1>();
            // 上一轮 MMAD 释放 L0B，FIX 交出新 H。只在同链内跨块，O 的 FIX 不读 H。
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(1));
            Right<128, 128>(0, newH);
            Fence<AscendC::HardEvent::FIX_M>();
        }
    }
};

#endif
} // namespace FlashGdn::Stream32
#endif
