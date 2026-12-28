// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Ascend C launch implementation. One session per process. The caller owns tensors and stream.
#include <cstring>
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/c3.h"
#ifdef FLA_CP_MIX
#include "launch_variant.h"
#endif

using namespace FlashKdaCp;
namespace {
uint8_t* arena = nullptr;
uint64_t ffts = 0;
int nextEpoch = 0;
int mixBudget = 0;
#ifndef FLA_CP_DYNAMIC
constexpr size_t HEAP_BYTES = (FLA_CP_SCAN_VARIANT_ID ? (FLA_CP_HELPER_BANKS == 8 ? 196ULL : 192ULL) : 64ULL) << 20;
constexpr size_t BYTES_PER_GROUP = FLA_CP_SCAN_VARIANT_ID ? sizeof(ScanGroup) +
    (FLA_CP_SCAN_VARIANT_ID == 2 ? sizeof(TreeScratch) : 0) : GROUP_BYTES;
#endif
static_assert(FLA_CP_BASE_BANKS > 0 && FLA_CP_BASE_BANKS <= LegacyScratchBanks);
constexpr int HELPERS = FLA_CP_HELPER_BANKS;
static_assert(HELPERS == 0 || ((HELPERS == 4 || HELPERS == 8) && FLA_CP_SCAN_VARIANT_ID != 0 && FLA_CP_BASE_BANKS == HELPERS * FANOUT));
#ifdef FLA_CP_COLUMNS
constexpr size_t COLUMN_EYE_BYTES = FlashKdaCp::BT * FlashKdaCp::BT * sizeof(uint16_t);
#else
constexpr size_t COLUMN_EYE_BYTES = 0;
#endif
#ifndef FLA_CP_DYNAMIC
constexpr size_t ALLOCATION = COLUMN_EYE_BYTES + FLA_CP_BASE_BANKS * BYTES_PER_GROUP + HELPERS * sizeof(PrepHelper) +
                              (FLA_CP_SCAN_VARIANT_ID ? sizeof(Summary) : 0);
static_assert(ALLOCATION < HEAP_BYTES);
#endif
#ifdef FLA_CP_MIX
static_assert(FLA_CP_BASE_BANKS + HELPERS <= ArenaGroups);
#endif
}

#ifdef FLA_CP_DYNAMIC
#include "plan.h"
static_assert(sizeof(View) == Host::HeaderWords * sizeof(int32_t));
static_assert(sizeof(Links) == 2 * Host::Levels * sizeof(int32_t));
static_assert(Host::HelperCapacity == HELPERS && Host::SlotsPerHelper == HelperSlots);
static_assert(MAX_SEGMENTS == Host::MaxSegments && LEVELS == Host::Levels);
#include "workspace.h"
#endif

#ifdef FLA_CP_FAMILY
constexpr bool FAMILY = true;
static_assert(FLA_CP_SCAN_VARIANT_ID == 2 && FLA_CP_CUT_PARTS == 2 && EARLY_WEIGHTS && OVERLAP_SCAN);
extern "C" size_t kda_family_bytes()
{
#ifdef FLA_CP_DYNAMIC
    return session.bytes + localBytes;
#else
    return ALLOCATION;
#endif
}
#else
constexpr bool FAMILY = false;
#endif

#if (FLA_CP_SCAN_VARIANT_ID == 3 || defined(FLA_CP_FAMILY)) && FLA_CP_CUT_PARTS == 2 && FLA_CP_SCAN_PIPELINE == 2
extern "C" int kda_whole_cut()
{
    return 1;
}
#endif

#ifdef FLA_CP_PAIR
// Separate template for two complete heads per worker. The host verifies
// the alignment and capacity of every partition before selecting this path.
extern "C" int kda_pair_tiles()
{
    return DIRECT_TOKENS / FlashKdaCp::BT;
}
#endif

#ifdef FLA_CP_COLUMNS
extern "C" int kda_column_tiles()
{
    return DIRECT_TOKENS / FlashKdaCp::BT;
}
#endif

#ifdef FLA_CP_DYNAMIC
// Each PE owns one cache line at every destination. No Forward
// mailboxes are active before the session has published its seed.
__global__ __mix__(1, 2) void PublishBudget(GM_ADDR buffer, int budget, int rank, int world)
{
    if ASCEND_IS_AIC { return; }
    if (GetSubBlockIdx()) return;
    auto* dst = reinterpret_cast<__gm__ int32_t*>(buffer + rank * LINE_BYTES);
    for (int i = 0; i < world; ++i) {
        aclshmemx_signal_op(dst, budget, ACLSHMEM_SIGNAL_SET, (rank + i) % world);
    }
    aclshmem_quiet();
}

extern "C" int kda_open(int rank, int world, const char* endpoint, int routes, int budget, aclrtStream stream)
#else
extern "C" int kda_init(int rank, int world, const char* endpoint)
#endif
{
#ifdef FLA_CP_DYNAMIC
    mixBudget = budget < ArenaGroups ? budget : ArenaGroups;
#endif
    aclshmemx_init_attr_t attr{};
    if (arena || !endpoint || std::strlen(endpoint) >= sizeof(attr.ip_port) ||
        world < 2 || world > 128 || rank < 0 || rank >= world) {
        return -1;
    }
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    uid.my_pe = attr.my_pe = rank;
    uid.n_pes = attr.n_pes = world;
    attr.comm_args = &uid;
    std::strcpy(attr.ip_port, endpoint);
#ifdef FLA_CP_DYNAMIC
    if (routes <= 0 || routes > 7) return -1;
    session = Symmetric(world, routes);
    attr.local_mem_size = session.heap;
    const auto ALLOCATION = session.bytes;
#else
    attr.local_mem_size = HEAP_BYTES;
#endif
    attr.option_attr = {int((1 << 16) + sizeof(attr)), ACLSHMEM_DATA_OP_MTE, 30, 30, 30};
    int rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    if (rc) {
        return rc;
    }
    arena = static_cast<uint8_t*>(aclshmem_calloc(1, ALLOCATION));
    if (!arena) {
        aclshmem_finalize();
        return -2;
    }
#ifdef FLA_CP_DYNAMIC
    // The seed is still unused. Exchange the width once per session, before
    // publishing the identity. Readers occupy disjoint local cache lines.
    auto* exchange = arena + SeedOffset;
    constexpr int pitch = LINE_BYTES;
    static_assert((Host::MaxRanks + 1) * pitch <= STATE_BYTES);
    aclshmem_barrier_all();
    PublishBudget<<<1, nullptr, stream>>>(exchange, mixBudget, rank, world);
    rc = aclrtSynchronizeStream(stream);
    aclshmem_barrier_all();
    int limits[Host::MaxRanks][pitch / sizeof(int)]{};
    if (!rc) rc = aclrtMemcpy(limits, sizeof(limits), exchange, world * pitch, ACL_MEMCPY_DEVICE_TO_HOST);
    for (int pe = 0; pe < world; ++pe) {
        if (limits[pe][0] < mixBudget) mixBudget = limits[pe][0];
    }
    // PublishBudget borrowed the zero part of the affine identity. Leaving
    // the line heads in B would leak the group limits into FP32 states.
    if (!rc) rc = aclrtMemset(exchange, STATE_BYTES, 0, world * pitch);
    if (rc || mixBudget <= 0) {
        aclshmem_free(arena);
        arena = nullptr;
        aclshmem_finalize();
        return rc ? rc : -3;
    }
#endif
    if constexpr (FLA_CP_SCAN_VARIANT_ID) {
        float eye[K * K] = {};
        for (int i = 0; i < K; ++i) {
            eye[i * (K + 1)] = 1.0f;
        }
        auto* seed = reinterpret_cast<Summary*>(arena + ArenaGroups * sizeof(ScanGroup));
        rc = aclrtMemcpy(seed->a, sizeof(eye), eye, sizeof(eye), ACL_MEMCPY_HOST_TO_DEVICE);
#ifdef FLA_CP_COLUMNS
        if (!rc) {
            constexpr int rows = FlashKdaCp::BT;
            uint16_t identity[rows * rows] = {};
            for (int i = 0; i < rows; ++i) {
                identity[i * (rows + 1)] = 0x3f80;
            }
#ifdef FLA_CP_DYNAMIC
            constexpr auto eyeOffset = EyeOffset;
#else
            constexpr auto eyeOffset = ALLOCATION - COLUMN_EYE_BYTES;
#endif
            rc = aclrtMemcpy(arena + eyeOffset, COLUMN_EYE_BYTES, identity, COLUMN_EYE_BYTES,
                             ACL_MEMCPY_HOST_TO_DEVICE);
        }
#endif
        if (rc) {
            aclshmem_free(arena);
            arena = nullptr;
            aclshmem_finalize();
            return rc;
        }
    }
    ffts = util_get_ffts_config();
#ifdef FLA_CP_SESSION
    rc = InitSessionBanks();
    if (rc) {
        if (local) aclrtFree(local);
        local = nullptr;
        localBytes = 0;
        aclshmem_free(arena);
        arena = nullptr;
        aclshmem_finalize();
        return rc;
    }
#endif
    nextEpoch = 1;
    return 0;
}

#ifdef FLA_CP_DYNAMIC
extern "C" int kda_init(int rank, int world, const char* endpoint)
{
    int32_t dev;
    int64_t cube, vec;
    if (aclrtGetDevice(&dev) || aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube) ||
        aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vec)) return -3;
    return kda_open(rank, world, endpoint, 7, cube < vec / 2 ? cube : vec / 2, nullptr);
}
#endif

#ifdef FLA_CP_MIX
template<bool Assisted>
static int LaunchMix(uint64_t key, const ForwardArgs &args)
{
    if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_SCAN, unsigned(Assisted), 0, 0, 0)) {
        LaunchVariant<FLASH_KDA_CP_SCAN, Assisted, 0, 0>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_DIRECT, unsigned(Assisted), 0, 0, 0)) {
        LaunchVariant<FLASH_KDA_CP_DIRECT, Assisted, 0, 0>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_PAIRED, unsigned(Assisted), 0, 0, 0)) {
        LaunchVariant<FLASH_KDA_CP_PAIRED, Assisted, 0, 0>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_COLUMNS, unsigned(Assisted), 0, 0, 0)) {
        LaunchVariant<FLASH_KDA_CP_COLUMNS, Assisted, 0, 0>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_SCAN, unsigned(Assisted), 1, 0, 0)) {
        LaunchVariant<FLASH_KDA_CP_SCAN, Assisted, 1, 0>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_PAIRED, unsigned(Assisted), 0, 1, 0)) {
        LaunchVariant<FLASH_KDA_CP_PAIRED, Assisted, 0, 1>(args);
    } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_COLUMNS, unsigned(Assisted), 0, 1, 0)) {
        LaunchVariant<FLASH_KDA_CP_COLUMNS, Assisted, 0, 1>(args);
    } else {
        return -1;
    }
    ++nextEpoch;
    return 0;
}
#endif

extern "C" int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                           uint8_t* q, uint8_t* k,
                           uint8_t* v, uint8_t* g, uint8_t* beta, uint8_t* aLog, uint8_t* out, uint8_t* meta
#ifdef FLA_CP_MIX
                           , bool multiRoot, bool ragged, bool extended, uint8_t *bias, uint8_t *initial, uint8_t *final
#endif
                           )
{
#ifdef FLA_CP_DYNAMIC
    if (!local || currentScan != int(scan) || currentHeads != heads || currentTokens == 0) return -1;
#endif
    if (!arena || !stream || !q || !k || !v || !g || !beta || !out || !meta ||
        heads <= 0 || heads > 128 || nextEpoch > 0xffffff || gate > 2 ||
        scan == 5 || scan > FLASH_KDA_CP_SLICE) {
        return -1;
    }
#ifdef FLA_CP_MIX
    ForwardArgs args{stream, ffts, arena, q, k, v, g, beta, aLog, out, meta, nextEpoch};
#ifdef FLA_CP_SESSION
    args.extension = currentExtra;
#endif
    if (gate != FLA_CP_GATE_VARIANT || (multiRoot && currentPrimary % MultiRootLayout::Width)) return -1;
    args.primary = currentPrimary;
    args.aux = currentAux;
    args.policy = static_cast<int>(currentSplit);
    const auto key = GET_TPL_TILING_KEY(scan, unsigned(args.aux != 0), unsigned(multiRoot), unsigned(ragged), unsigned(extended));
    if (scan == FLASH_KDA_CP_SLICE || scan == FLASH_KDA_CP_ZIGZAG || scan == FLASH_KDA_CP_ZIGZAG_C1) {
        args.policy = session.levels;
        args.extension = arena + session.channels + ArenaGroups * session.stride;
        if (extended) {
            if (!LaunchExtended(key, args, bias, initial, final)) return -1;
        } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_SLICE, 0, 0, 0, 0)) {
            LaunchVariant<FLASH_KDA_CP_SLICE, false, false, false>(args);
        } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG_C1, 0, 0, 0, 0)) {
            LaunchVariant<FLASH_KDA_CP_ZIGZAG_C1, false, false, false>(args);
        } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG, 0, 1, 0, 0)) {
            LaunchVariant<FLASH_KDA_CP_ZIGZAG, false, true, false>(args);
        } else if (key == GET_TPL_TILING_KEY(FLASH_KDA_CP_ZIGZAG, 0, 0, 0, 0)) {
            LaunchVariant<FLASH_KDA_CP_ZIGZAG, false, false, false>(args);
        } else {
            return -1;
        }
        ++nextEpoch;
        return 0;
    }
    return args.aux ? LaunchMix<true>(key, args) : LaunchMix<false>(key, args);
#else
#ifdef FLA_CP_COLUMNS
    if (scan == 6 && gate == FLA_CP_GATE_VARIANT && (heads == 32 || heads == 64 || heads == 96)) {
        const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
        if (key != GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 6, HELPERS)) {
            return -1;
        }
        KdaCpColumns<FLA_CP_GATE_VARIANT><<<FLA_CP_BASE_BANKS + HELPERS, nullptr, stream>>>(
            ffts, arena, q, k, v, g, beta, aLog, out, meta, nextEpoch++);
        return 0;
    }
#endif
#ifdef FLA_CP_PAIR
    if (scan == 4 && gate == FLA_CP_GATE_VARIANT && (heads == 32 || heads == 64 || heads == 96)) {
        const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
        if (key != GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 4, HELPERS)) {
            return -1;
        }
        KdaCpScan<FLA_CP_GATE_VARIANT, 0, true, HELPERS, true>
            <<<FLA_CP_BASE_BANKS + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta,
                                                         nextEpoch++, FLA_CP_BASE_BANKS);
        return 0;
    }
#endif
    if (scan != FLA_CP_SCAN_VARIANT_ID && !(FLA_CP_SCAN_VARIANT_ID == 2 && scan == 1) && !(FAMILY && scan == 3)) {
        return -1;
    }
    const auto key = GET_TPL_TILING_KEY(gate, scan, HELPERS);
    if (key != GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, FLA_CP_SCAN_VARIANT_ID, HELPERS) &&
        !(FLA_CP_SCAN_VARIANT_ID == 2 && key == GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 1, HELPERS)) &&
        !(FAMILY && key == GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 3, HELPERS))) {
        return -1;
    }
    const int groups = heads < FLA_CP_BASE_BANKS ? heads : FLA_CP_BASE_BANKS;
    const int epoch = nextEpoch++;
    if constexpr (FAMILY) {
        if (key == GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 3, HELPERS)) {
            KdaCpScan<FLA_CP_GATE_VARIANT, 0, true, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
            return 0;
        }
    }
    if constexpr (FLA_CP_SCAN_VARIANT_ID == 2) {
        if (key == GET_TPL_TILING_KEY(FLA_CP_GATE_VARIANT, 2, HELPERS)) {
            KdaCpScan<FLA_CP_GATE_VARIANT, FLA_CP_BASE_BANKS, false, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
        } else {
            KdaCpScan<FLA_CP_GATE_VARIANT, 0, false, HELPERS>
                <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
        }
    } else if constexpr (FLA_CP_SCAN_VARIANT_ID) {
        KdaCpScan<FLA_CP_GATE_VARIANT, 0, FLA_CP_SCAN_VARIANT_ID == 3, HELPERS>
            <<<groups + HELPERS, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta, epoch, groups);
    } else {
        KdaC0<FLA_CP_GATE_VARIANT><<<groups, nullptr, stream>>>(ffts, arena, q, k, v, g, beta, aLog, out, meta,
                                                     nullptr, nullptr, epoch, groups);
    }
    return 0;
#endif
}

// Check all sticky channel errors after draining the stream, outside the timed interval.
extern "C" int kda_close()
{
    if (!arena) {
        return -1;
    }
    int errors = 0;
#ifdef FLA_CP_SESSION
    int32_t poison = 0;
    errors |= aclrtMemcpy(&poison, sizeof(poison), kda_error_line(), sizeof(poison),
                          ACL_MEMCPY_DEVICE_TO_HOST);
    if (poison) errors |= 1;
#endif
    for (int group = 0; group < ArenaGroups; ++group) {
        for (int lane = 0; lane < 2; ++lane) {
            int code = 0;
            auto* src = arena + group * GROUP_BYTES + ARENA + lane * LINE_BYTES;
            if constexpr (FLA_CP_SCAN_VARIANT_ID) {
                src = reinterpret_cast<uint8_t*>(reinterpret_cast<ScanGroup*>(arena)[group].error[lane]);
            }
            int rc = aclrtMemcpy(&code, sizeof(code), src, sizeof(code), ACL_MEMCPY_DEVICE_TO_HOST);
            errors |= code | rc;
        }
    }
#ifdef FLA_CP_DYNAMIC
#ifdef FLA_CP_SESSION
    errors |= ReleaseExtra();
#endif
    if (local) errors |= aclrtFree(local);
    local = nullptr;
    localBytes = 0;
    currentScan = 0;
    session = {};
#endif
    aclshmem_free(arena);
    arena = nullptr;
    return aclshmem_finalize() | errors;
}

extern "C" int kda_agreed_budget() { return mixBudget; }
