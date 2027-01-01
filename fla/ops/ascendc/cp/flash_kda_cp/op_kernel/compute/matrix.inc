// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Two independent FP32 L1 banks, each up to 128 x 128. The right
// operand uses the 3D conversion into L0B for the 16x8 FP32 fractal.
template<int Rows, int Depth, bool Transpose = false>
__aicore__ inline void MatFp32(TPipe& pipe, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR out)
{
    SetHF32Mode(HF32Mode::DISABLE);
    LocalTensor<float> a1(TPosition::A1, 0, K * K);
    LocalTensor<float> b1(TPosition::A1, STATE_BYTES, K * K);
    LocalTensor<float> a2(TPosition::A2, 0, K * K);
    LocalTensor<float> b2(TPosition::B2, 0, K * K);
    Nd2NzParams cp{};
    cp.ndNum = cp.dstNzNStride = 1;
    cp.nValue = cp.dstNzC0Stride = Transpose ? Depth : Rows;
    cp.dValue = cp.srcDValue = Transpose ? Rows : Depth;
    DataCopy(a1, Gm<float>(lhs), cp);
    cp.nValue = cp.dstNzC0Stride = Depth;
    cp.dValue = cp.srcDValue = K;
    DataCopy(b1, Gm<float>(rhs), cp);
    Fence<HardEvent::MTE2_MTE1>(pipe);
    LoadData3DParamsV2<float> trans{};
    trans.l1H = 1;
    trans.strideW = trans.strideH = trans.filterW = trans.filterH = 1;
    trans.dilationFilterW = trans.dilationFilterH = 1;
    trans.enTranspose = true;
    trans.l1W = trans.mExtension = Depth;
    if constexpr (Transpose) {
        trans.channelSize = trans.kExtension = Rows;
        LoadData(a2, a1, trans);
    } else {
        LoadData2DParams ld{};
        ld.repeatTimes = Depth / 8;
        ld.srcStride = Rows / 16;
        for (int row = 0; row < Rows; row += 16) {
            LoadData(a2[row * Depth], a1[row * 8], ld);
        }
    }
    trans.channelSize = trans.kExtension = K;
    LoadData(b2, b1, trans);
    Fence<HardEvent::MTE1_MTE2>(pipe);
    Fence<HardEvent::MTE1_M>(pipe);
    MmadParams mm{};
    mm.m = Rows;
    mm.k = Depth;
    mm.n = K;
    mm.cmatrixInitVal = true;
    Mmad(LocalTensor<float>(TPosition::CO1, 0, K * K), a2, b2, mm);
    Fence<HardEvent::M_MTE1>(pipe);
    Store<float, Rows>(pipe, out, Rows);
    Fence<HardEvent::FIX_MTE2>(pipe);
}
