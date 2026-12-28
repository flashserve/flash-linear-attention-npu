#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_POLICY_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_POLICY_H
#include <cstdint>
namespace GDN::FinalizeArch92 {
template <uint32_t CG>
struct FinalizePolicy {
    static_assert(CG >= 1 && CG <= 3);
    static constexpr uint32_t HEAD_COUNT = CG;
    static constexpr uint32_t SLOT_COUNT = CG;
    static constexpr uint32_t WINDOW_COUNT = 3;
    static constexpr uint32_t WORKSPACE_BUFFER_COUNT = CG * WINDOW_COUNT;
    static constexpr uint32_t WORKSPACE_REGION_COUNT = 7;
    static constexpr uint32_t VECTOR_ELEMS = 64 * 128;
    static constexpr uint32_t VECTOR_BYTES = VECTOR_ELEMS * sizeof(uint16_t);
    static constexpr uint32_t MATRIX_BYTES = 64 * 64 * sizeof(uint16_t);
    static constexpr uint32_t STATE_BYTES = 128 * 128 * sizeof(uint16_t);
    static constexpr uint32_t SMALL_SLOT_BYTES = 64 * sizeof(float);
    static constexpr uint32_t SMALL_GROUP_BYTES = CG * SMALL_SLOT_BYTES;
    static constexpr bool PREFETCH_STATE = CG <= 2;
    static constexpr uint32_t UB_MAIN_BYTES = CG * 124 * 1024;
    static constexpr uint32_t UB_TOTAL_BYTES = UB_MAIN_BYTES + (PREFETCH_STATE ? 2 * CG * STATE_BYTES : 0);
    static constexpr uint32_t MTE2_V_EVENT_COUNT = CG * (PREFETCH_STATE ? 2 : 1);
    static constexpr uint32_t L1_TOTAL_BYTES = CG * 152 * 1024;
    static constexpr uint32_t L1_EVENT_COUNT = 2 * CG;
    static constexpr uint32_t MTE3_MTE2_EVENT_COUNT = 2 * CG + 1;
    static constexpr uint32_t V_MTE2_EVENT_COUNT = CG + 2;
    static constexpr uint32_t REQUIRED_EVENT_CAPACITY = 8;
    struct UB {
        static constexpr uint32_t K = 0;
        static constexpr uint32_t V = CG * 16 * 1024;
        static constexpr uint32_t GATE_DA = CG * 32 * 1024;
        static constexpr uint32_t VB = CG * 40 * 1024;
        static constexpr uint32_t DAU = CG * 56 * 1024;
        static constexpr uint32_t KBG = CG * 64 * 1024;
        static constexpr uint32_t KB = CG * 80 * 1024;
        static constexpr uint32_t DA2 = CG * 96 * 1024;
        static constexpr uint32_t DKBG0 = CG * 104 * 1024;
        static constexpr uint32_t H_STATE = PREFETCH_STATE ? UB_MAIN_BYTES : CG * 40 * 1024;
        static constexpr uint32_t DH_STATE = H_STATE + CG * STATE_BYTES;
        static constexpr uint32_t DS = V;
        static constexpr uint32_t DO_G = DAU;
        static constexpr uint32_t V_DECAY = CG * 72 * 1024;
        static constexpr uint32_t DKB = CG * 88 * 1024;
        static constexpr uint32_t DK_BASE = V;
        static constexpr uint32_t DQ_HV = VB;
        static constexpr uint32_t DK_INTRA = V_DECAY;
        static constexpr uint32_t DQ_ACC = K;
        static constexpr uint32_t DK_ACC = DO_G;
        static constexpr uint32_t DQ_PARTIAL = GATE_DA;
        static constexpr uint32_t DK_PARTIAL = CG == 1 ? V : DKB;
        static constexpr uint32_t NORM_Q = CG == 1 ? KB : DA2;
        static constexpr uint32_t NORM_K = DKBG0;
        static constexpr uint32_t BETA_RAW = CG * 122 * 1024;
        static constexpr uint32_t DB_V = BETA_RAW + SMALL_GROUP_BYTES;
        static constexpr uint32_t G = DB_V + SMALL_GROUP_BYTES;
        static constexpr uint32_t BETA = G + SMALL_GROUP_BYTES;
        static constexpr uint32_t G_EXP = BETA + SMALL_GROUP_BYTES;
        static constexpr uint32_t G_LAST = G_EXP + SMALL_GROUP_BYTES;
        static constexpr uint32_t DECAY = G_LAST + SMALL_GROUP_BYTES;
        static constexpr uint32_t BG = DECAY + SMALL_GROUP_BYTES;
    };
    struct L1 {
        static constexpr uint32_t A = 0;
        static constexpr uint32_t DH = CG * 16 * 1024;
        static constexpr uint32_t DA = CG * 48 * 1024;
        static constexpr uint32_t H = CG * 56 * 1024;
        static constexpr uint32_t DU = CG * 88 * 1024;
        static constexpr uint32_t KBG = CG * 104 * 1024;
        static constexpr uint32_t VB = CG * 120 * 1024;
        static constexpr uint32_t DW0 = CG * 136 * 1024;
    };
    static_assert(UB::BG + SMALL_GROUP_BYTES == UB_MAIN_BYTES);
    static_assert(UB::DKBG0 + CG * VECTOR_BYTES == CG * 120 * 1024);
    static_assert(UB::H_STATE + CG * STATE_BYTES == UB::DH_STATE);
    static_assert(PREFETCH_STATE ? UB::DH_STATE + CG * STATE_BYTES == UB_TOTAL_BYTES :
        UB::DH_STATE + CG * STATE_BYTES == UB::DKBG0);
    static_assert(CG == 1 || UB::DK_PARTIAL + VECTOR_ELEMS * sizeof(float) <= UB::DKBG0);
    static_assert(UB::NORM_Q + VECTOR_BYTES <= UB::NORM_K);
    static_assert(L1::DW0 + CG * VECTOR_BYTES == L1_TOTAL_BYTES);
    static_assert(MTE2_V_EVENT_COUNT <= REQUIRED_EVENT_CAPACITY);
    static_assert(MTE3_MTE2_EVENT_COUNT <= REQUIRED_EVENT_CAPACITY);
    static_assert(V_MTE2_EVENT_COUNT <= REQUIRED_EVENT_CAPACITY);
    static_assert(L1_EVENT_COUNT <= REQUIRED_EVENT_CAPACITY);
    static_assert(UB_TOTAL_BYTES <= 376 * 1024 && L1_TOTAL_BYTES <= 512 * 1024);
};
using DefaultPolicy = FinalizePolicy<3>;
constexpr uint32_t HEAD_COUNT = DefaultPolicy::HEAD_COUNT;
constexpr uint32_t SLOT_COUNT = DefaultPolicy::SLOT_COUNT;
constexpr uint32_t WINDOW_COUNT = DefaultPolicy::WINDOW_COUNT;
constexpr uint32_t WORKSPACE_BUFFER_COUNT = DefaultPolicy::WORKSPACE_BUFFER_COUNT;
constexpr uint32_t WORKSPACE_REGION_COUNT = DefaultPolicy::WORKSPACE_REGION_COUNT;
constexpr uint32_t VECTOR_ELEMS = DefaultPolicy::VECTOR_ELEMS;
constexpr uint32_t VECTOR_BYTES = DefaultPolicy::VECTOR_BYTES;
constexpr uint32_t MATRIX_BYTES = DefaultPolicy::MATRIX_BYTES;
constexpr uint32_t STATE_BYTES = DefaultPolicy::STATE_BYTES;
constexpr uint32_t SMALL_SLOT_BYTES = DefaultPolicy::SMALL_SLOT_BYTES;
constexpr uint32_t SMALL_GROUP_BYTES = DefaultPolicy::SMALL_GROUP_BYTES;
constexpr uint32_t UB_TOTAL_BYTES = DefaultPolicy::UB_TOTAL_BYTES;
constexpr uint32_t L1_TOTAL_BYTES = DefaultPolicy::L1_TOTAL_BYTES;
constexpr uint32_t L1_EVENT_COUNT = DefaultPolicy::L1_EVENT_COUNT;
constexpr uint32_t MTE3_MTE2_EVENT_COUNT = DefaultPolicy::MTE3_MTE2_EVENT_COUNT;
constexpr uint32_t V_MTE2_EVENT_COUNT = DefaultPolicy::V_MTE2_EVENT_COUNT;
constexpr uint32_t REQUIRED_EVENT_CAPACITY = DefaultPolicy::REQUIRED_EVENT_CAPACITY;
using UB = DefaultPolicy::UB;
using L1 = DefaultPolicy::L1;
// AIV-only SyncAll reserves downward flag 14; stage handoffs use 0..9.
enum class FinalizeCvFlag : uint16_t {
    S0Ready, S1Ready, S3Ready, S4Ready, S7Ready,
    S8Ready, S11Ready, S12Ready, S13Ready, S14Free,
};
} // namespace GDN::FinalizeArch92
#endif
