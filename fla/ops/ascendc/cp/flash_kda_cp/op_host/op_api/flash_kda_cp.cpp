// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "flash_kda_cp.h"
#include "plan.h"
#include "forward.h"

#include <algorithm>
#include <cstring>
#include "acl/acl.h"

extern "C" {
int kda_open(int rank, int world, const char *endpoint, int routes, int budget, aclrtStream stream);
int kda_agreed_budget();
void kda_cache_limit(uint64_t bytes);
int kda_reserve_mix(int launch, int primary, int scan, int heads, int tokens, int longest, int single,
                    int outgoingTokens, uint64_t *result, FlashKdaCp::PrepPolicy policy);
int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta, uint8_t *aLog,
                uint8_t *out, uint8_t *meta, bool multiRoot, bool ragged, unsigned extended, uint8_t *bias, uint8_t *initial, uint8_t *final);
int kda_close();
void *kda_error_line();
}

namespace {
using namespace FlashKdaCp::Host;
constexpr int ScanMask = 1;
constexpr int DirectMask = 4;
constexpr int SafeGate = 2;
constexpr size_t MetaBytes = FlashKdaCp::Contract::IoWord * sizeof(int32_t) +
                             sizeof(FlashKdaCp::Contract::ForwardIO);

// Each queued plan copy owns a pinned slot
// until an event *after* its launch and status copy has completed.
constexpr int Depth = 64;
constexpr int StatusBytes = 64;
constexpr int CopyBytes = (MetaBytes + 63) / 64 * 64;
constexpr int SlotBytes = CopyBytes + StatusBytes;
constexpr int Poisoned = -10;
// One collective per process, as required by the SHMEM transport.
// The caller serializes operations and keeps the same device and stream.
// A context is an immutable pair of device buffers owned by the caller.
// The caller retains the current pair until another context is bound,
// Prepare invalidates the binding, or Close drains the session. Never
// retain an executor descriptor or addresses of Q/K/V or other activations.
// Only bounded gates may use the legacy instantiations. Unbounded
// input needs the directed family even when its storage is BF16.
bool NeedsExtended(int mode, float bound, int tokens)
{
    return (mode & ExtendedMask) || !(mode & RawGate) || bound == 0 ||
           (!(mode & FlashKdaCp::Contract::Norm) && tokens <= FlashKdaCp::Contract::DirectScoreTokens);
}

struct Binding {
    uintptr_t globalId = 0, localId = 0;
    int hv, tokens, count, length, pre, post, front, preBack, postBack;
    bool extended, splitTurn;
    FlashKdaCp::Contract::Saves saves;
    int chunks;
    bool partialTurn = false;

    bool Matches(const FlashKdaCp::Host::ForwardArgs &x) const
    {
        return globalId == reinterpret_cast<uintptr_t>(x.global) &&
               localId == reinterpret_cast<uintptr_t>(x.local) &&
               hv == x.hv && tokens == x.tokens && count == x.count &&
               length == x.length && pre == x.pre && post == x.post &&
            front == x.front && preBack == x.preBack && postBack == x.postBack &&
               extended == NeedsExtended(x.mode, x.bound, x.tokens) && splitTurn == bool(x.mode & StateMask) &&
               saves == x.saves && chunks == x.chunks;
    }
};
struct Session {
    Binding binding{};
    int groups = 0;
    int protocol = FLASH_KDA_CP_AUTO;
    FlashKdaCpTopology topology{};
    int32_t pe[MaxRanks];
    int32_t host[MaxRanks];
    aclrtStream stream = nullptr;
    void *meta = nullptr;
    // The C API has no device edges. Keep an owned copy until stream drain.
    void *ownedEdges = nullptr;
    size_t edgeBytes = 0;
    void *tasks = nullptr;
    size_t taskBytes = 0;
    int heads = 0;
    int route = 0;
    Plan plan{};
    FlashKdaCpInfo info{};
    void *pinned = nullptr;
    aclrtEvent events[Depth]{};
    int first = 0, queued = 0, error = 0;
    bool dirty = true;

    uint8_t *Slot(int i) { return static_cast<uint8_t *>(pinned) + i * SlotBytes; }
    int Fail(int rc)
    {
        if (rc && !error) error = rc;
        return error;
    }
    int Poll(bool makeSpace)
    {
        if (error) return error;
        while (queued) {
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            int rc = aclrtQueryEventStatus(events[first], &status);
            if (rc) return Fail(rc);
            if (status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                if (!makeSpace || queued < Depth) break;
                // Bounded backpressure on the oldest slot only.
                rc = aclrtSynchronizeEventWithTimeout(events[first], 60000);
                if (rc) return Fail(rc);
            }
            if (*reinterpret_cast<int32_t *>(Slot(first) + CopyBytes)) return Fail(Poisoned);
            first = (first + 1) % Depth;
            --queued;
        }
        return 0;
    }
    int Release()
    {
        int rc = 0;
        for (auto event : events) if (event) rc |= aclrtDestroyEvent(event);
        if (pinned) rc |= aclrtFreeHost(pinned);
        if (tasks) rc |= aclrtFree(tasks);
        if (ownedEdges) rc |= aclrtFree(ownedEdges);
        if (meta) rc |= aclrtFree(meta);
        return rc;
    }
};
Session session{};

uint8_t *DevicePtr(const void *address)
{
    return static_cast<uint8_t *>(const_cast<void *>(address));
}
} // namespace

int FlashKdaCpOpen(const FlashKdaCpTopology *t, const char *endpoint, void *stream)
{
    int hosts;
    if (session.stream || !t || !stream || !endpoint || !*endpoint || !ValidTopology(*t, hosts)) {
        return -1;
    }
    const int mask = ScanMask | (hosts <= 2 ? DirectMask : 0);
    int32_t device = -1;
    int64_t cube = 0, vector = 0;
    if (aclrtGetDevice(&device) != ACL_SUCCESS ||
        aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube) != ACL_SUCCESS ||
        aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector) != ACL_SUCCESS) return -3;
    // The caller keeps the same stream and resource limits for this session on every rank.
    auto limit = [&](aclrtDevResLimitType type, int64_t physical) {
        uint32_t cap = 0;
        if (aclrtGetDeviceResLimit(device, type, &cap) == ACL_SUCCESS && cap)
            physical = std::min<int64_t>(physical, cap);
        if (aclrtGetStreamResLimit(stream, type, &cap) == ACL_SUCCESS && cap)
            physical = std::min<int64_t>(physical, cap);
        return physical;
    };
    const auto available = std::min(limit(ACL_RT_DEV_RES_CUBE_CORE, cube),
                                    limit(ACL_RT_DEV_RES_VECTOR_CORE, vector) / 2);
    session.groups = static_cast<int>(available);
    int rc = kda_open(t->rankToPe[t->rank], t->world, endpoint, mask, session.groups, stream);
    if (rc) return rc;
    session.groups = kda_agreed_budget();
    rc = aclrtMalloc(&session.meta, CopyBytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (!rc) rc = aclrtMallocHost(&session.pinned, Depth * SlotBytes);
    for (auto &event : session.events) {
        if (rc) break;
        rc = aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC);
    }
    if (rc) {
        session.Release();
        session = {};
        kda_close();
        return rc;
    }
    std::copy_n(t->rankToPe, t->world, session.pe);
    std::copy_n(t->hostByPe, t->world, session.host);
    session.topology = {t->world, t->rank, session.pe, session.host};
    session.stream = stream;
    return 0;
}

// Called only after a stream drain. O(S) storage, never O(S * heads).
// If the optional list cannot be allocated this rank processes whole heads
// in order. The peer mapping, group count and wire tickets stay identical.
static int SchedulePrivate(Plan &plan, const int32_t *local)
{
    using namespace FlashKdaCp::Contract;
    if (plan.meta[2] <= 1) return 0;
    std::vector<SegmentTask> order;
    int dependent = 0;
    try {
        order = SegmentOrder(plan, local, dependent);
    } catch (const std::bad_alloc &) {
        return 0;
    }
    if (dependent == plan.meta[2]) return 0;
    const size_t bytes = order.size() * sizeof(SegmentTask);
    if (bytes > session.taskBytes) {
        void *next = nullptr;
        if (aclrtMalloc(&next, bytes, ACL_MEM_MALLOC_NORMAL_ONLY)) return 0;
        if (session.tasks) aclrtFree(session.tasks);
        session.tasks = next;
        session.taskBytes = bytes;
    }
    int rc = aclrtMemcpy(session.tasks, session.taskBytes, order.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc) return rc;
    const uint64_t addr = reinterpret_cast<uintptr_t>(session.tasks);
    std::memcpy(plan.meta + TaskListWord, &addr, sizeof(addr));
    plan.meta[DependentCountWord] = dependent;
    return 0;
}

static int PreparePlan(const FlashKdaCpShape *shape, FlashKdaCpInfo *info, const ShardBinding *zig,
                       const void *deviceLocal = nullptr)
{
    session.binding = {};
    session.route = 0;
    if (!session.stream || !shape || !info) return -1;
    *info = {};
    if (session.error) return session.error;
    Plan plan;
    std::vector<int32_t> owned;
    try {
        if (!PlanSegments(session.topology, *shape, zig, plan, session.groups, owned)) return -1;
        if (plan.dynamic) {
            if (!deviceLocal) {
                const size_t bytes = owned.size() * sizeof(int32_t);
                if (bytes > session.edgeBytes) {
                    void *next = nullptr;
                    int rc = aclrtMalloc(&next, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
                    if (rc) return rc;
                    if (session.ownedEdges) aclrtFree(session.ownedEdges);
                    session.ownedEdges = next;
                    session.edgeBytes = bytes;
                }
                int rc = aclrtMemcpy(session.ownedEdges, session.edgeBytes, owned.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
                if (rc) return rc;
                deviceLocal = session.ownedEdges;
            }
            const int rc = SchedulePrivate(plan, zig ? zig->local : owned.data());
            if (rc) return rc;
            const uint64_t address = reinterpret_cast<uintptr_t>(deviceLocal);
            std::memcpy(plan.meta + FlashKdaCp::Contract::LocalEdgesWord, &address, sizeof(address));
        }
    } catch (...) {
        return -2;
    }
    const bool same = !plan.dynamic && !session.plan.dynamic && session.plan.words == plan.words &&
        session.plan.ragged == plan.ragged && session.plan.split == plan.split &&
        session.plan.launch == plan.launch && session.plan.primary == plan.primary && session.plan.route == plan.route &&
        session.plan.localFirst == plan.localFirst &&
        std::memcmp(session.plan.meta, plan.meta, plan.words * sizeof(int32_t)) == 0;
    if (!same) {
        uint64_t sizes[8]{};
        int rc = kda_reserve_mix(plan.launch, plan.primary, plan.route, shape->heads, shape->tokens, plan.longest,
                                 plan.meta[2] == 1, plan.CacheTokens(plan.launch), sizes, plan.split);
        if (rc) return rc;
        session.plan = plan;
        session.dirty = true;
        session.info = {plan.route, plan.localFirst, plan.launch, static_cast<int32_t>(sizes[5]), sizes[0], sizes[1]};
        // Multi-piece scans use the existing per-group session banks.
        // No additional Prepare scratch allocation is necessary.
        if (plan.route == FLASH_KDA_CP_SCAN && !plan.UsesMultiRoot() && plan.meta[2] > 1) {
            for (int i = 0; i < plan.meta[2]; ++i) {
                if (plan.meta[7 + 5 * i] != FlashKdaCp::ScanPiece::Owner) {
                    session.info.helpers = plan.launch - plan.primary;
                    break;
                }
            }
        }
    }
    *info = session.info;
    session.heads = shape->heads;
    session.route = plan.route;
    return 0;
}

int FlashKdaCpPrepare(const FlashKdaCpShape *shape, FlashKdaCpInfo *info)
{
    // A C rebind can invalidate caller-owned ACLNN edges or recycle our own.
    if (session.stream && session.plan.dynamic && aclrtSynchronizeStream(session.stream)) return -1;
    return PreparePlan(shape, info, nullptr);
}

namespace {
int Submit(const void *q, const void *k, const void *v, const void *g, const void *beta,
           const void *aLog, void *output, int group, int mode, float scale, float bound, const void *bias = nullptr,
           const void *initial = nullptr, void *final = nullptr,
           const FlashKdaCp::Contract::ForwardIO *io = nullptr)
{
    if (!session.route || ((mode & HasAlpha) && !aLog)) return -1;
    auto *meta = session.plan.meta;
    if (SetOptions(meta, group, mode, scale, bound)) session.dirty = true;
    int rc = session.Poll(true);
    if (rc) return rc;
    const int i = (session.first + session.queued) % Depth;
    auto *slot = session.Slot(i);
    if (session.dirty || io) {
        size_t bytes = session.plan.words * sizeof(int32_t);
        std::memcpy(slot, session.plan.meta, bytes);
        if (io) {
            // Pointers belong to this launch only, never to the reusable plan.
            constexpr size_t start = FlashKdaCp::Contract::IoWord * sizeof(int32_t);
            if (bytes > start) return -1;
            std::memset(reinterpret_cast<uint8_t*>(slot)+bytes, 0, start-bytes);
            std::memcpy(reinterpret_cast<uint8_t*>(slot) + start, io, sizeof(*io));
            bytes = start + sizeof(*io);
        }
        rc = aclrtMemcpyAsync(session.meta, CopyBytes, slot, bytes, ACL_MEMCPY_HOST_TO_DEVICE, session.stream);
        if (rc) return session.Fail(rc);
        session.dirty = false;
    }
    const bool typed = NeedsExtended(mode, bound, session.binding.tokens) || session.binding.partialTurn ||
                       (session.protocol && session.route == FLASH_KDA_CP_ZIGZAG);
    const unsigned family = session.plan.dynamic ? 3u : io ? 2u : unsigned(typed);
    rc = kda_forward(session.stream, session.heads, SafeGate, session.route, DevicePtr(q),
                       DevicePtr(k), DevicePtr(v), DevicePtr(g), DevicePtr(beta), DevicePtr(aLog),
                       DevicePtr(output), DevicePtr(session.meta), session.plan.UsesMultiRoot(), session.plan.ragged,
                       family, DevicePtr(bias), DevicePtr(initial), DevicePtr(final));
    if (rc) return session.Fail(rc);
    rc = aclrtMemcpyAsync(slot + CopyBytes, StatusBytes, kda_error_line(), StatusBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST, session.stream);
    if (!rc) rc = aclrtRecordEvent(session.events[i], session.stream);
    if (rc) return session.Fail(rc);
    ++session.queued;
    return 0;
}

} // namespace

int FlashKdaCpForward(const void *q, const void *k, const void *v, const void *g,
                      const void *beta, const void *aLog, void *output)
{
    return Submit(q, k, v, g, beta, aLog, output, 1, LegacyMode, 0.08838834764831845F, -5.0F);
}

namespace {
int BindContext(aclrtStream stream, const ForwardArgs &x)
{
    if (session.binding.Matches(x)) return 0;
    const int world = session.topology.world, rank = session.topology.rank;
    if (x.tokens < 1 || x.tokens > INT32_MAX - 64 || x.count < 2 ||
        x.count > int64_t(world)*x.tokens + 1 || x.length < 2 || x.length > x.tokens+1) return -1;
    // Drain the previous immutable context before releasing its device edges.
    std::vector<int64_t> globalEdges;
    std::vector<int32_t> localEdges;
    try {
        globalEdges.resize(x.count);
        localEdges.resize(x.length);
    } catch (...) {
        return -2;
    }
    auto *edges = globalEdges.data();
    auto *local = localEdges.data();
    const size_t globalBytes = sizeof(*edges)*x.count, localBytes = sizeof(*local)*x.length;
    if (aclrtSynchronizeStream(stream) ||
        aclrtMemcpy(edges, globalBytes, x.global, globalBytes, ACL_MEMCPY_DEVICE_TO_HOST) ||
        aclrtMemcpy(local, localBytes, x.local, localBytes, ACL_MEMCPY_DEVICE_TO_HOST)) return -1;
    const int64_t start = int64_t(rank) * x.tokens, stop = start + x.tokens;
    if (edges[0] || edges[x.count - 1] != int64_t(world) * x.tokens ||
        !std::is_sorted(edges, edges + x.count)) return -1;
    // Preserve the per-piece C64 rounding at an unaligned local turn.
    // All ranks derive this bit from the same global edges. It is part of
    // the immutable binding, independent of which rank owns the midpoint.
    bool partialTurn = false;
    if (x.front) {
        const int64_t mid = int64_t(world) * (x.tokens / 2);
        const auto *next = std::lower_bound(edges, edges+x.count, mid);
        if (next != edges && next != edges+x.count && *next > mid) {
            const auto startAt = std::max(mid - x.tokens/2, next[-1]);
            partialTurn = (mid - startAt) % 64 != 0;
        }
    }
    ShardBinding zig{local, x.length, x.front, {x.pre, x.preBack}, {x.post, x.postBack}, partialTurn || bool(x.mode & StateMask)};
    zig.saves = x.saves;
    zig.protocol = session.protocol;
    if (x.chunks) {
        int64_t chunks = 0;
        for (int i = 1; i < x.length; ++i)
            chunks += (int64_t(local[i]) - local[i-1] + 63) / 64;
        if (chunks != x.chunks) return -1;
    }
    if (!x.front) {
        const auto *first = std::upper_bound(edges, edges + x.count, start) - 1;
        const auto *end = std::lower_bound(edges, edges + x.count, stop);
        if (end - first + 1 != x.length || local[0] || local[x.length - 1] != x.tokens ||
            rank - *first / x.tokens != x.pre || (*end - 1) / x.tokens - rank != x.post) return -1;
        for (int j = 1; j < x.length - 1; ++j) if (local[j] != first[j] - start) return -1;
    }
    FlashKdaCpInfo info{};
    FlashKdaCpShape shape{x.hv, x.tokens, x.count, edges};
    int rc = PreparePlan(&shape, &info, (x.front || session.protocol || NeedsExtended(x.mode, x.bound, x.tokens)) ? &zig : nullptr, x.local);
    if (!rc) {
        session.binding = {reinterpret_cast<uintptr_t>(x.global), reinterpret_cast<uintptr_t>(x.local),
                           x.hv, x.tokens, x.count, x.length, x.pre, x.post, x.front, x.preBack, x.postBack,
                           NeedsExtended(x.mode, x.bound, x.tokens), bool(x.mode & StateMask), zig.saves, x.chunks, partialTurn};
    }
    return rc;
}
} // namespace

int FlashKdaCp::Host::RunForward(aclrtStream stream, const ForwardArgs &x)
{
    if (!stream || stream != session.stream) return -1;
    const int rc = BindContext(stream, x);
    if (rc) return rc;
    return Submit(x.q, x.k, x.v, x.g, x.beta, x.alpha, x.out, x.hv / x.h, x.mode, x.scale, x.bound, x.bias, x.initial, x.final,
                  (x.mode & FlashKdaCp::Contract::WithIO) ? &x.io : nullptr);
}

int FlashKdaCpCapabilities()
{
    return 0x330140;  // A3 tensor ABI revision 1, C64
}

int FlashKdaCpConfigure(int protocol, int maxCacheMiB)
{
    int hosts = 0;
    if (!session.stream || session.route || session.queued ||
        protocol < FLASH_KDA_CP_AUTO || protocol > FLASH_KDA_CP_HIERARCHICAL ||
        (maxCacheMiB && (maxCacheMiB < 64 || maxCacheMiB > 8192)) ||
        !ValidTopology(session.topology, hosts) ||
        (protocol == FLASH_KDA_CP_RELAY && hosts != 1)) return -1;
    session.protocol = protocol;
    kda_cache_limit(uint64_t(maxCacheMiB) << 20);
    return 0;
}

int FlashKdaCpCheck()
{
    return session.stream ? session.Poll(false) : -1;
}

int FlashKdaCpClose()
{
    if (!session.stream) return -1;
    int rc = aclrtSynchronizeStream(session.stream);
    if (!rc) rc = session.Poll(false);
    const int release = session.Release();
    const int close = kda_close();
    kda_cache_limit(0);
    session = {};
    return rc ? rc : (release ? release : close);
}
