// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

// One symmetric address space per collective session. The route mask is
// derived from every plan in the session, never from rank-local tensor data.
namespace {
#ifdef FLA_CP_SESSION
constexpr size_t PrepBytes = KdaPrepare::Arch22::GroupBytes + KdaPrepare::Arch22::TableBytes;
#else
constexpr size_t PrepBytes = KdaPrepare::Arch22::GroupBytes;
#endif
constexpr size_t SeedOffset = ArenaGroups * sizeof(ScanGroup);
constexpr size_t HelperOffset = SeedOffset + sizeof(Summary);
constexpr size_t EyeOffset = HelperOffset + HELPERS * sizeof(PrepHelper);
constexpr size_t TreeOffset = EyeOffset + COLUMN_EYE_BYTES;
constexpr size_t RoundUp(size_t n, size_t a) { return (n + a - 1) / a * a; }
constexpr int Route(int scan) { return scan < 3 ? (1 << (scan - 1)) : 4; }
struct SessionPlan {
    int mask, levels;
    size_t slots, shift, direct, multi, stride, channels, bytes, heap;

    size_t DirectedBase() const { return channels + ArenaGroups * stride; }
    static size_t DirectedSize(int depth)
    {
        return ArenaGroups * (1ULL + depth) * Contract::DirectionLanes * LANE_BYTES;
    }
    size_t ReverseRootBase() const { return DirectedBase() + DirectedSize(levels); }
};
SessionPlan session{};
uint8_t* local = nullptr;
size_t localBytes = 0;
int currentPrimary = 0, currentAux = 0;
PrepPolicy currentSplit = PrepPolicy::None;
int currentScan = 0, currentHeads = 0, currentTokens = 0;

SessionPlan Symmetric(int world, int mask)
{
    int levels = 0;
    if (mask & 2) {
        levels = LEVELS; // C2 reserves disjoint local and root levels.
    } else if (mask & 1) {
        while ((1 << levels) < world - 1) ++levels;
    }
    size_t slots = size_t(Contract::DirectionLanes) * levels * LANE_BYTES;
    size_t shift = (mask & 3) ? 2ULL * LANE_BYTES : 0;
    size_t direct = (mask & 4) ? 4ULL * LANE_BYTES : 0;
    size_t multi = 0;
#ifdef FLA_CP_SESSION
    if ((mask & 1) && MultiRootLayout::EligibleWorld(world)) multi = MR_BYTES;
#endif
    size_t stride = RoundUp(slots + shift + direct + multi, 512);
    size_t channels = RoundUp(TreeOffset + ((mask & 2) ? FLA_CP_BASE_BANKS * sizeof(TreeScratch) : 0), 4096);
    // Dedicated symmetric inboxes; do not alias R28 scan or paired-head credits.
    size_t bytes = channels + ArenaGroups * stride + SessionPlan::DirectedSize(levels);
    // Keep reverse roots disjoint from forward credits across launch skew.
    if (multi && world % MultiRootLayout::Width == 0) {
        bytes += ArenaGroups * (sizeof(ScanGroup) + MR_BYTES);
    }
    return {mask, levels, slots, shift, direct, multi, stride, channels, bytes, RoundUp(bytes, ACLSHMEM_PAGE_SIZE)};
}

// The two passes must consume exactly the same offsets. The first pass
// computes the extent without forming a pointer. The second binds local GM.
struct Region {
    uint8_t* base;
    size_t next = 0;
    bool valid = true;
    template<class T> void take(T*& address, size_t count)
    {
        if (!valid || count > (SIZE_MAX - next) / sizeof(T)) {
            valid = false;
            return;
        }
        address = base ? reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base + next)) : nullptr;
        next += sizeof(T) * count;
        valid = (next % 512 == 0);
    }
};

size_t BindRegions(uint8_t* base, int primary, int main, int capacity, int helpers, ScanCache* desc, uint8_t** aux)
{
    Region mem{base};
    for (int i = 0; i < primary; ++i) {
        auto& v = desc[i];
        // Reserve a disjoint prefix for multi-root. A fast peer may
        // already be sending the next plan while this PE drains the old one.
        auto* c = arena + session.channels + i * session.stride + session.multi;
#ifdef FLA_CP_SESSION
        v.poison = reinterpret_cast<int32_t*>(arena + offsetof(ScanGroup, pad));
#else
        v.mainTiles = main;
#endif
        v.slots = reinterpret_cast<decltype(v.slots)>(reinterpret_cast<uintptr_t>(c));
        v.shift = reinterpret_cast<decltype(v.shift)>(reinterpret_cast<uintptr_t>(c + session.slots));
        v.cutChannel = reinterpret_cast<decltype(v.cutChannel)>(reinterpret_cast<uintptr_t>(c + session.slots + session.shift));
        mem.take(v.prepare, PrepBytes);
        mem.take(v.gk, K * capacity);
        mem.take(v.w, TILE * capacity);
        mem.take(v.u, TILE * capacity);
        mem.take(v.kg, TILE * capacity);
        mem.take(v.aqk, FlashKdaCp::BT * FlashKdaCp::BT * capacity);
        mem.take(v.qg, TILE);
        mem.take(v.shadow, K * K);
        mem.take(v.x, TILE);
        mem.take(v.product, TILE);
        mem.take(v.delta, K * K);
        if (session.direct) mem.take(v.turn, STATE_BYTES);
    }
    for (int i = 0; i < helpers; ++i) mem.take(aux[i], PrepBytes);
    return mem.valid ? mem.next : 0;
}
}

#ifdef FLA_CP_SESSION
// The first line of group zero's unused padding is sticky until Close.
// It is never copied over by a descriptor update.
static_assert(offsetof(ScanGroup, pad) % LINE_BYTES == 0);
extern "C" void* kda_error_line()
{
    return arena + offsetof(ScanGroup, pad);
}

// One immutable descriptor table per growth tier. Existing launches retain
// their own pointer by value. No descriptor writes to a live SHMEM group.
namespace {
constexpr int ResidentTiles = DIRECT_TOKENS / FlashKdaCp::BT;
constexpr int SmallLimit = CACHE_TILES * 2;
static_assert(ResidentTiles < SmallLimit);
struct ExtraBanks {
    uint8_t* storage = nullptr;
    size_t bytes = 0;
};
ExtraBanks extraBanks[2];
uint64_t cacheBudget = 0;
ScanCache fixedBanks[ArenaGroups]{};
uint8_t* currentExtra = nullptr;

size_t LayoutExtra(uint8_t* base, int tiles, ScanCache* views)
{
    Region mem{base};
    mem.next = RoundUp(sizeof(fixedBanks), 512);
    for (int i = 0; i < ArenaGroups; ++i) {
        auto& v = views[i];
        v = fixedBanks[i];
        mem.take(v.gk, K * tiles);
        mem.take(v.w, TILE * tiles);
        mem.take(v.u, TILE * tiles);
        mem.take(v.kg, TILE * tiles);
        mem.take(v.aqk, FlashKdaCp::BT * FlashKdaCp::BT * tiles);
    }
    return mem.valid ? mem.next : 0;
}

int SelectExtra(int length)
{
    currentExtra = nullptr;
    const int tiles = ScanTail::ExtraTiles(length, FlashKdaCp::BT, ResidentTiles, CACHE_TILES);
    if (!tiles) return 0;
    const int tier = tiles + ResidentTiles > SmallLimit;
    auto& bank = extraBanks[tier];
    if (!bank.storage && extraBanks[1].storage) {
        currentExtra = extraBanks[1].storage;
        return 0;
    }
    if (!bank.storage) {
        ScanCache desc[ArenaGroups]{};
        const auto bytes = LayoutExtra(nullptr, tiles, desc);
        if (!bytes) return -4;
        if (cacheBudget && bytes + extraBanks[1-tier].bytes > cacheBudget) return 0;
        void* addr = nullptr;
        const int rc = aclrtMalloc(&addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (rc) return 0; // Optional capacity. Keep the bounded replay path.
        auto* memory = static_cast<uint8_t*>(addr);
        if (LayoutExtra(memory, tiles, desc) != bytes ||
            aclrtMemcpy(memory, bytes, desc, sizeof(desc), ACL_MEMCPY_HOST_TO_DEVICE)) {
            aclrtFree(addr);
            return -4;
        }
        bank = {memory, bytes};
    }
    currentExtra = bank.storage;
    return 0;
}

int ReleaseExtra()
{
    int rc = 0;
    for (auto& b : extraBanks) {
        if (b.storage) rc |= aclrtFree(b.storage);
        b = {};
    }
    currentExtra = nullptr;
    return rc;
}
} // namespace

// Fix all 24 private banks and all helper descriptors before any launch.
// The prefix bank starts at CACHE_TILES even for a short shape, just as
// for statically sized TileCache. Only actual active groups access it.
// Generate exactly the packed strict/inclusive masks and byte offsets
// used by Vector::TriangleOnce and LeafInverse16. One table upload per workspace.
struct PrepareTables {
    uint16_t masks[320]{};
    uint8_t pad[KdaPrepare::Arch22::InverseStepMask - sizeof(masks)]{};
    uint32_t steps[128]{};
    uint32_t gather[128]{};

    PrepareTables()
    {
        for (int b = 0; b < 4; ++b) {
            for (int row = 0; row < 16; ++row) {
                for (int col = 0; col <= b; ++col) {
                    const int pos = 8*b*(b+1) + row*(b+1) + col;
                    const int n = 16*(b-col) + row;
                    masks[pos] = n >= 16 ? 0xffff : (1U << n) - 1;
                    masks[160+pos] = n >= 15 ? 0xffff : (1U << (n+1)) - 1;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            steps[i] = (i / 8) * sizeof(float);
            const int leaf = i % 4;
            gather[i] = ((16*leaf + i/8)*64 + leaf*16)*sizeof(float);
        }
    }
};

static_assert(sizeof(PrepareTables) == KdaPrepare::Arch22::TableBytes);
static_assert(offsetof(PrepareTables, steps) == KdaPrepare::Arch22::InverseStepMask);
static_assert(offsetof(PrepareTables, gather) == KdaPrepare::Arch22::MaskBytes);
static_assert(offsetof(PrepareTables, pad) == KdaPrepare::Arch22::ZeroSelectMask);

static int InitPrepareTables(uint8_t *workspace, const PrepareTables &tables, const uint16_t *identity)
{
    namespace A = KdaPrepare::Arch22;
    int rc = aclrtMemcpy(workspace + A::GroupBytes, sizeof(tables), &tables,
                         sizeof(tables), ACL_MEMCPY_HOST_TO_DEVICE);
    constexpr size_t bytes = A::Rows * A::Rows * sizeof(uint16_t);
    for (int slot = 0; !rc && slot < 2; ++slot) {
        for (int lane = 0; !rc && lane < 2; ++lane) {
            auto dst = workspace + slot * A::SlotBytes + lane * A::LaneBytes + A::Eye;
            rc = aclrtMemcpy(dst, bytes, identity, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
    }
    return rc;
}

static int InitSessionBanks()
{
    constexpr int capacity = DIRECT_TOKENS / FlashKdaCp::BT;
    ScanCache views[ArenaGroups]{};
    uint8_t* aux[HELPERS]{};
    auto bytes = BindRegions(nullptr, ArenaGroups, CACHE_TILES, capacity, HELPERS, views, aux);
    if (!bytes || local) return -2;
    void* allocation = nullptr;
    int rc = aclrtMalloc(&allocation, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (rc) return rc;
    local = static_cast<uint8_t*>(allocation);
    localBytes = bytes;
    const PrepareTables tables;
    uint16_t identity[64*64]{};
    for (int row = 0; row < 64; ++row) identity[row * 65] = 0x3f80;
    if (BindRegions(local, ArenaGroups, CACHE_TILES, capacity, HELPERS, views, aux) != bytes) return -4;
    for (int i = 0; i < ArenaGroups; ++i) {
        rc = InitPrepareTables(views[i].prepare, tables, identity);
        if (rc) return rc;
        const size_t tail = session.ReverseRootBase();
        if (session.bytes > tail) {
            // Only the direction-private summary, flags and credits are distinct.
            // One worker visits its two directions serially and shares Prepare.
            ScanCache mirror = views[i];
            // MR slots use an end anchor. The receiver subtracts MR_BYTES before indexing.
            auto *end = arena + tail + ArenaGroups * sizeof(ScanGroup) + (i+1) * MR_BYTES;
            mirror.slots = reinterpret_cast<decltype(mirror.slots)>(reinterpret_cast<uintptr_t>(end));
            rc = aclrtMemcpy(arena + tail + i * sizeof(ScanGroup), sizeof(ScanCache), &mirror,
                             sizeof(ScanCache), ACL_MEMCPY_HOST_TO_DEVICE);
            if (rc) return rc;
        }
        fixedBanks[i] = views[i];
        rc = aclrtMemcpy(arena + i * sizeof(ScanGroup), sizeof(ScanCache), views + i,
                         sizeof(ScanCache), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
    for (int i = 0; i < HELPERS; ++i) {
        rc = InitPrepareTables(aux[i], tables, identity);
        if (rc) return rc;
        rc = aclrtMemcpy(arena + HelperOffset + i * sizeof(PrepHelper), sizeof(uint8_t*),
                         aux + i, sizeof(uint8_t*), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
    return 0;
}
#endif

// Sessions retain their banks until Close. The standalone transport
// benchmark keeps its original per-shape allocation mode.
extern "C" int kda_reserve_mix(int launch, int primary, int scan, int heads, int tokens, int longest, int single,
                                int outgoingTokens, uint64_t* result, PrepPolicy policy)
{
#ifdef FLA_CP_MIX
    if (primary <= 0 || launch > mixBudget) return -1;
    const int configured = launch - primary;
    if (configured < 0 || configured > HELPERS || (configured & 1) ||
        (configured && primary > HelperSlots * configured) ||
        // C1 dynamic workers may own disjoint segments of the same head.
        (heads < primary && scan != FLASH_KDA_CP_SLICE && scan != FLASH_KDA_CP_ZIGZAG_C1) ||
        heads > 128) return -1;
    if ((configured == 0) != (policy == PrepPolicy::None)) return -1;
#else
    if (primary != FLA_CP_BASE_BANKS || (heads != 32 && heads != 64 && heads != 96)) return -1;
    const int configured = HELPERS;
#endif
    if (!arena || scan < 1 || scan == 5 || scan > FLASH_KDA_CP_SLICE || (scan < FLASH_KDA_CP_ZIGZAG && !(session.mask & Route(scan))) || !result ||
        tokens < 1 ||
        longest < 1 || longest > tokens || (single != (tokens == longest))) return -1;
    int tiles = 1 + (longest - 1) / FlashKdaCp::BT;
    int main = tiles < CACHE_TILES ? tiles : CACHE_TILES;
    int capacity = tiles;
    int helpers = configured;
    if (scan == 4) {
        constexpr int perHead = DIRECT_TOKENS / (2 * FlashKdaCp::BT);
        capacity = 2 * (tiles < perHead ? tiles : perHead);
    } else if (scan >= 3) {
        if (capacity > DIRECT_TOKENS / FlashKdaCp::BT) capacity = DIRECT_TOKENS / FlashKdaCp::BT;
    } else if (tiles > CACHE_TILES) {
        capacity = DIRECT_TOKENS / FlashKdaCp::BT;
        if (!single || tokens < DIRECT_TOKENS) helpers = 0;
    } else if (single) {
        auto use = (scan == 2 || outgoingTokens) ? PrepUse::Summary : PrepUse::Entry;
        auto split = PlanPrepare(tokens, heads, primary, configured, use, true, policy);
        capacity += split.front / FlashKdaCp::BT;
        if (!split.tail) helpers = 0;
    } else {
        helpers = 0;
    }
    if (capacity <= 0 || capacity > DIRECT_TOKENS / FlashKdaCp::BT) return -1;
#ifdef FLA_CP_SESSION
    if (!local) return -2;
    const int rc = SelectExtra(scan == FLASH_KDA_CP_SCAN ? outgoingTokens : 0);
    if (rc) return rc;
    const auto bytes = localBytes + extraBanks[0].bytes + extraBanks[1].bytes;
#else
    ScanCache views[ArenaGroups]{};
    uint8_t* aux[HELPERS ? HELPERS : 1]{};
    const auto bytes = BindRegions(nullptr, primary, main, capacity, helpers, views, aux);
    if (!bytes) return -2;
    currentScan = 0;
    if (localBytes != bytes) {
        if (local && aclrtFree(local)) return -3;
        localBytes = 0;
        local = nullptr;
        void* next = nullptr;
        int rc = aclrtMalloc(&next, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (rc) return rc;
        local = static_cast<uint8_t*>(next);
        localBytes = bytes;
    }
    if (BindRegions(local, primary, main, capacity, helpers, views, aux) != bytes) return -4;
    for (int i = 0; i < primary; ++i) {
        int rc = aclrtMemcpy(arena + i * sizeof(ScanGroup), sizeof(ScanCache), views + i,
                             sizeof(ScanCache), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
    for (int i = 0; i < HELPERS; ++i) {
        int rc = aclrtMemcpy(arena + HelperOffset + i * sizeof(PrepHelper), sizeof(uint8_t*),
                             aux + i, sizeof(uint8_t*), ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc) return rc;
    }
#endif
    result[0] = bytes;
    result[1] = session.bytes;
    result[2] = session.heap;
    result[3] = ACLSHMEM_EXTRA_SIZE;
    result[4] = capacity;
    result[5] = helpers;
    result[6] = session.levels;
    result[7] = session.stride;
    currentPrimary = primary;
    currentAux = configured;
    currentSplit = policy;
    currentHeads = heads;
    currentTokens = tokens;
    currentScan = scan;
    return 0;
}

extern "C" int kda_reserve(int scan, int heads, int tokens, int longest, int single, int summary,
                            uint64_t* result)
{
    return kda_reserve_mix(FLA_CP_BASE_BANKS + HELPERS, FLA_CP_BASE_BANKS, scan, heads, tokens, longest, single, summary, result, PrepPolicy::Mixed);
}
