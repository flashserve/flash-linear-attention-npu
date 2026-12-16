// Host-only checks of actual resource and metadata helpers; no device execution.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch92/chunk_gated_delta_rule_bwd_finalize_policy.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_host/op_tiling/chunk_gated_delta_rule_bwd_finalize_schedule.h"

struct Buffer { const char *name; uint32_t begin; uint32_t bytes; };
void Check(const char *stage, uint32_t capacity, const std::vector<Buffer> &buffers)
{
    for (size_t i = 0; i < buffers.size(); ++i) {
        const auto &a = buffers[i];
        if (a.begin % 32 != 0 || a.bytes > capacity || a.begin > capacity - a.bytes) {
            std::cerr << stage << ": invalid range " << a.name << std::endl; std::exit(1);
        }
        for (size_t j = i + 1; j < buffers.size(); ++j) {
            const auto &b = buffers[j];
            if (a.begin < b.begin + b.bytes && b.begin < a.begin + a.bytes) {
                std::cerr << stage << ": overlap " << a.name << "/" << b.name << std::endl;
                std::exit(1);
            }
        }
    }
}
template <uint32_t C> void Resources()
{
    using P = GDN::FinalizeArch92::FinalizePolicy<C>;
    using U = typename P::UB; using L = typename P::L1;
    const uint32_t v = C * P::VECTOR_BYTES, m = C * P::MATRIX_BYTES;
    const Buffer small{"small", U::BETA_RAW, 8 * P::SMALL_GROUP_BYTES};
    if constexpr (P::PREFETCH_STATE) {
        Check("S2..S10 prefetched states",P::UB_TOTAL_BYTES,{
            {"main arena",0,P::UB_MAIN_BYTES},
            {"prefetched h",U::H_STATE,C*P::STATE_BYTES},
            {"prefetched dh",U::DH_STATE,C*P::STATE_BYTES}});
    }
    Check("S0/S1/S2",P::UB_TOTAL_BYTES,{{"k",U::K,v},{"v",U::V,v},{"gate",U::GATE_DA,m},
        {"vb",U::VB,v},{"dAu",U::DAU,m},{"kbg",U::KBG,v},{"kb",U::KB,v},small});
    // A2 is packed, while dAw0 has a vector stride. AIC S5(r) waits S4(r),
    // so only the already-consumed prefix can change meaning.
    for (uint32_t consumed = 0; consumed <= C; ++consumed) {
        std::vector<Buffer> b{{"k",U::K,v},{"v",U::V,v},{"gate",U::GATE_DA,m},
            {"dvb",U::VB,v},{"dAu",U::DAU,m},small};
        for (uint32_t h=0;h<C;++h) {
            if (h<consumed) b.push_back({"a2",U::KBG+h*P::MATRIX_BYTES,P::MATRIX_BYTES});
            else b.push_back({"dAw0",U::KBG+h*P::VECTOR_BYTES,P::MATRIX_BYTES});
        }
        Check("S4/S5 prefix",P::UB_TOTAL_BYTES,b);
    }
    Check("S6/S7/S8",P::UB_TOTAL_BYTES,{{"k",U::K,v},{"v",U::V,v},{"gate",U::GATE_DA,m},
        {"dvb",U::VB,v},{"a2",U::KBG,m},{"dA2",U::DA2,m},{"dkbg0",U::DKBG0,v},small});
    Check("S10/S11",P::UB_TOTAL_BYTES,{{"k",U::K,v},{"ds0",U::DS,m},{"gate",U::GATE_DA,m},
        {"h",U::H_STATE,C*P::STATE_BYTES},{"dh",U::DH_STATE,C*P::STATE_BYTES},
        {"dkbg0",U::DKBG0,v},small});
    Check("S12",P::UB_TOTAL_BYTES,{{"k",U::K,v},{"ds",U::DS,m},{"gate",U::GATE_DA,m},
        {"dkbT",U::VB,v},{"doG",U::DO_G,v},{"vDecay",U::V_DECAY,v},
        {"dkb",U::DKB,v},{"dkPrepare",U::DKBG0,v},small});
    Check("S13/S14",P::UB_TOTAL_BYTES,{{"k",U::K,v},{"dkBase",U::DK_BASE,v},
        {"dqHv",U::DQ_HV,v},{"dkIntra",U::DK_INTRA,v},{"dkPrepare",U::DKBG0,v},
        {"q cache",U::DO_G,v},small});
    Check("S15 BF16/norm",P::UB_TOTAL_BYTES,{{"dqAcc",U::DQ_ACC,v},{"dkAcc",U::DK_ACC,v},
        {"dqPartial",U::DQ_PARTIAL,P::VECTOR_BYTES},{"dkPartial",U::DK_PARTIAL,P::VECTOR_BYTES},
        {"q norm",U::NORM_Q,P::VECTOR_BYTES},{"k norm",U::NORM_K,P::VECTOR_BYTES},small});
    if constexpr(C==3) {
        Check("G>4 FP32 merge",P::UB_TOTAL_BYTES,{{"merge",U::DQ_ACC,2*P::VECTOR_BYTES},
            {"scratch",U::DK_PARTIAL,2*P::VECTOR_BYTES},{"dq final",U::DQ_PARTIAL,P::VECTOR_BYTES},
            {"dk final",U::DK_ACC,P::VECTOR_BYTES},small});
    }
    Check("L1",P::L1_TOTAL_BYTES,{{"A",L::A,v},{"DH",L::DH,C*P::STATE_BYTES},{"DA",L::DA,m},
        {"H",L::H,C*P::STATE_BYTES},{"du/k",L::DU,v},{"kbg",L::KBG,v},{"vb",L::VB,v},{"dw0",L::DW0,v}});
}
std::vector<int64_t> Pairs(const std::vector<int64_t> &cu)
{
    std::vector<int64_t> p;
    for(size_t s=0;s+1<cu.size();++s)
        for(int64_t c=0;c<(cu[s+1]-cu[s]+63)/64;++c) {p.push_back(s);p.push_back(c);}
    return p;
}
void ExpectSchedule(
    const std::vector<int64_t> &cu, const std::vector<int64_t> &pairs, int64_t expected)
{
    const int64_t actual = GDN::FinalizeSchedule::CanonicalChunkSchedule(
        cu.data(), cu.size(), pairs.data(), pairs.size(), cu.back(), 64);
    if (actual != expected) {
        std::cerr << "schedule mode: expected " << expected << ", got " << actual << std::endl;
        std::exit(1);
    }
}
void Metadata()
{
    // Positive dispatch assertions catch a helper that always returns fallback.
    for (const auto &cu : std::vector<std::vector<int64_t>>{{0, 65, 130}, {0, 1, 2}}) {
        ExpectSchedule(cu, Pairs(cu), cu[1] / 64 + (cu[1] % 64 != 0));
    }
    for (const auto &cu : std::vector<std::vector<int64_t>>{{0, 64, 64, 192, 193}, {0, 0, 0, 65}}) {
        ExpectSchedule(cu, Pairs(cu), -1);
    }
    ExpectSchedule({0, 63, 130}, Pairs({0, 63, 130}), 0);
    ExpectSchedule({0, 64, 128}, {0, 0}, 0); // Missing chunk.
    ExpectSchedule({0, 64, 128}, {0, 0, 0, 0}, 0); // Duplicate chunk.
    ExpectSchedule({0, 64, 128}, {1, 0, 0, 0}, 0); // Legal reorder.
    ExpectSchedule({0, 64, 128}, {0, 1, 1, 0}, 0); // Invalid local index.
    ExpectSchedule({0, 64}, {0}, 0); // Odd pair array.
    ExpectSchedule({0, 64, 63}, {0, 0}, 0); // Descending cu.
    ExpectSchedule({0, 0}, {}, 0);
    if (GDN::FinalizeSchedule::CanonicalChunkSchedule(nullptr, 2, nullptr, 2, 64, 64) != 0) {
        std::exit(1);
    }

    std::mt19937 gen(7913);
    for (int test = 0; test < 5000; ++test) {
        const int n = 1 + gen() % 8;
        std::vector<int64_t> cu{0};
        const int64_t uniform = 1 + gen() % 257;
        for (int seq = 0; seq < n; ++seq) {
            const int64_t len = test % 3 == 0 ? uniform :
                (test % 3 == 1 ? (gen() % 5) * 64 : gen() % 258);
            cu.push_back(cu.back() + len);
        }
        auto pairs = Pairs(cu);
        const auto mode = GDN::FinalizeSchedule::CanonicalChunkSchedule(
            cu.data(), cu.size(), pairs.data(), pairs.size(), cu.back(), 64);
        if (pairs.empty()) {
            if (mode != 0) { std::exit(1); }
            continue;
        }
        for (size_t record = 0; record < pairs.size() / 2; ++record) {
            const auto seq = pairs[2 * record];
            const auto local = pairs[2 * record + 1];
            const int64_t expectedStart = cu[seq] + local * 64;
            const int64_t expectedRows = std::min<int64_t>(64, cu[seq + 1] - expectedStart);
            if (mode != 0) {
                const int64_t length = cu.back() / n;
                const int64_t start = mode == -1 ? static_cast<int64_t>(record) * 64 :
                    static_cast<int64_t>(record) / mode * length + (record % mode) * 64;
                const int64_t rows = mode == -1 ? std::min<int64_t>(64, cu.back() - start) :
                    std::min<int64_t>(64, length - (record % mode) * 64);
                if (start != expectedStart || rows != expectedRows) {
                    std::cerr << "metadata mapping" << std::endl;
                    std::exit(1);
                }
            }
        }
        if (pairs.size() >= 4) {
            std::swap(pairs[0], pairs[2]);
            std::swap(pairs[1], pairs[3]);
            ExpectSchedule(cu, pairs, 0);
        }
    }
    const int64_t cu[] = {0, INT64_MAX}, pairs[] = {0, 0};
    if (GDN::FinalizeSchedule::CanonicalChunkSchedule(cu, 2, pairs, 2, INT64_MAX, 64) != 0) {
        std::exit(1);
    }
}
int main()
{
    Resources<1>();
    Resources<2>();
    Resources<3>();
    Metadata();
    std::cout << "PASS: CG1/2/3 live UB/L1 ranges, prefix aliases and 5000 metadata structures" << std::endl;
}
