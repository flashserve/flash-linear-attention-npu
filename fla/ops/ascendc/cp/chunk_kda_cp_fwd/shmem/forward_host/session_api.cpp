// SPDX-License-Identifier: BSD-3-Clause
#include "session_api.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include "acl/acl_rt.h"
#include "shmem.h"
#include "forward_window.h"

extern "C" {
int kcp_shmem_uid(uint8_t*, size_t);
int kcp_shmem_initialize_windows(const uint8_t*, size_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool);
uint8_t* kcp_shmem_allocate_forward(uint32_t, uint32_t, uint32_t);
int kcp_shmem_context_forward(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int64_t*);
int kcp_shmem_check_forward(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);
uint8_t* kcp_shmem_allocate_reverse(uint32_t, uint32_t);
int kcp_shmem_context_reverse(uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, int64_t*);
int kcp_shmem_check_reverse(uint8_t*, uint32_t, uint32_t, uint32_t);
void kcp_shmem_free_reverse(uint8_t*);
int kcp_shmem_finalize(uint8_t*);
int kcp_shmem_drain(aclrtStream);
}

namespace {
using namespace KcpShmem;
constexpr int kArgumentError = -100;
constexpr int kStateError = -101;
constexpr int kInternalError = -102;

struct Window {
    uint8_t* arena = nullptr;
    void* descriptor = nullptr;
    uint64_t words = 0;
    uint32_t epoch = 0;
};

struct Session {
    int64_t id;
    KcpHostConfig config;
    std::vector<int64_t> rankToPe;
    Window forward;
    Window reverse;
    std::optional<uint32_t> submission;
    bool sealed = false;
    bool drained = false;
};

std::mutex mutex;
std::condition_variable submissionFinished;
std::optional<Session> active;
int64_t nextId = 1;
bool poisoned = false;
thread_local char lastError[256] = {};

int Status(const char* phase, int status)
{
    if (status != 0) {
        std::snprintf(lastError, sizeof(lastError), "%s (status %d)", phase, status);
    }
    return status;
}

template<class Func>
int Call(Func body) noexcept
{
    lastError[0] = '\0';
    try {
        return body();
    } catch (const std::exception& error) {
        return Status(error.what(), kInternalError);
    } catch (...) {
        return Status("unexpected KCP Host error", kInternalError);
    }
}

Session* Find(int64_t id)
{
    return active && active->id == id ? &*active : nullptr;
}

bool CurrentDevice(int32_t expected)
{
    int32_t device = -1;
    return aclrtGetDevice(&device) == ACL_SUCCESS && device == expected;
}

int ValidateCreate(const KcpHostConfig* config, const int64_t* peers)
{
    if (active || poisoned || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        return Status("KCP SHMEM runtime is busy or needs a worker restart", kStateError);
    }
    if (!config || !peers || !config->stream || config->world < 2 ||
        config->world > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
        config->rank >= config->world || !config->heads || config->heads > 128 ||
        config->transport < 1 || config->transport > 3 || config->exchange_mode < kExchangeAllGather ||
        config->exchange_mode > kExchangeScan || config->reserve_reverse > 1 ||
        (config->reserve_reverse && config->exchange_mode != kExchangeAllGather) ||
        !CurrentDevice(config->device)) {
        return Status("invalid KCP session configuration or current device", kArgumentError);
    }
    std::vector<bool> seen(config->world, false);
    for (uint32_t rank = 0; rank < config->world; ++rank) {
        const auto pe = peers[rank];
        if (pe < 0 || pe >= config->world || seen[pe]) {
            return Status("KCP PE mapping must be a permutation", kArgumentError);
        }
        seen[pe] = true;
    }
    return 0;
}

int AllocateDescriptor(Window& window, size_t words)
{
    window.words = words;
    return Status("allocate communication descriptor",
        aclrtMalloc(&window.descriptor, words * sizeof(int64_t), ACL_MEM_MALLOC_NORMAL_ONLY));
}

int CopyDescriptor(const Window& window, const std::vector<int64_t>& words)
{
    const auto bytes = words.size() * sizeof(words[0]);
    return Status("copy communication descriptor",
        aclrtMemcpy(window.descriptor, bytes, words.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
}

extern "C" uint32_t kcp_host_abi_version(void) { return KCP_HOST_ABI_VERSION; }
extern "C" const char* kcp_host_last_error(void) { return lastError; }
extern "C" size_t kcp_host_uid_size(void) { return sizeof(aclshmemx_uniqueid_t); }

extern "C" int kcp_host_get_uid(uint8_t* uid, size_t size)
{
    if (!uid || size != kcp_host_uid_size()) {
        return Status("invalid SHMEM UID buffer", kArgumentError);
    }
    return Status("get SHMEM UID", kcp_shmem_uid(uid, size));
}

extern "C" int kcp_host_preflight(const KcpHostConfig* config, const int64_t* rankToPe)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        return ValidateCreate(config, rankToPe);
    });
}

extern "C" int kcp_host_create(const KcpHostConfig* config, const int64_t* rankToPe,
    const uint8_t* uid, size_t uidSize, int64_t* id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!uid || uidSize != kcp_host_uid_size() || !id || nextId == std::numeric_limits<int64_t>::max()) {
            return Status("invalid SHMEM UID or output handle", kArgumentError);
        }
        *id = 0;
        const auto valid = ValidateCreate(config, rankToPe);
        if (valid) {
            return valid;
        }
        active.emplace(Session{nextId++, *config, {rankToPe, rankToPe + config->world}});
        auto& session = *active;
        const auto& c = session.config;

        // Once any rank may have entered SHMEM, keep resources until the group
        // exits if initialization fails. Entering another collective is unsafe.
        poisoned = true;
        const auto pe = session.rankToPe[c.rank];
        auto rc = Status("initialize SHMEM", kcp_shmem_initialize_windows(
            uid, uidSize, pe, c.world, c.transport, c.heads, c.exchange_mode, c.reserve_reverse));
        if (rc) {
            return rc;
        }
        auto& window = session.forward;
        window.arena = kcp_shmem_allocate_forward(c.world, c.heads, c.exchange_mode);
        if (!window.arena) {
            return Status("allocate forward symmetric window", kInternalError);
        }
        std::vector<int64_t> words(kForwardWindowHeader + c.world);
        std::copy(session.rankToPe.begin(), session.rankToPe.end(), words.begin() + kForwardWindowHeader);
        rc = Status("initialize forward window", kcp_shmem_context_forward(
            window.arena, c.rank, c.world, pe, c.heads, c.exchange_mode, words.data()));
        if (!rc) rc = AllocateDescriptor(window, words.size());
        if (!rc) rc = CopyDescriptor(window, words);
        if (!rc) {
            poisoned = false;
            *id = session.id;
        }
        return rc;
    });
}

extern "C" int kcp_host_prepare_reverse(int64_t id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || s->sealed || s->submission || !s->config.reserve_reverse || !CurrentDevice(s->config.device)) {
            return Status("KCP reverse window requires an open AllGather session", kStateError);
        }
        auto& window = s->reverse;
        if (window.descriptor) {
            return 0;
        }
        s->sealed = true;
        poisoned = true;
        const auto& c = s->config;
        window.arena = kcp_shmem_allocate_reverse(c.world, c.heads);
        if (!window.arena) {
            return Status("allocate reverse symmetric window", kInternalError);
        }
        std::vector<int64_t> words(kForwardWindowHeader + c.world + 3);
        std::reverse_copy(s->rankToPe.begin(), s->rankToPe.end(), words.begin() + kForwardWindowHeader);
        auto rc = Status("initialize reverse window", kcp_shmem_context_reverse(
            window.arena, c.rank, c.world, s->rankToPe[c.rank], c.heads, words.data()));
        if (!rc) rc = AllocateDescriptor(window, words.size());
        if (!rc) rc = CopyDescriptor(window, words);
        if (!rc) {
            s->sealed = false;
            poisoned = false;
        }
        return rc;
    });
}

extern "C" int kcp_host_begin(int64_t id, uint32_t direction, int32_t device,
    uintptr_t stream, KcpHostSubmission* submission)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || s->sealed || s->submission || device != s->config.device || stream != s->config.stream ||
            direction > KCP_HOST_REVERSE || !submission) {
            return Status("KCP submission requires an open matching session, device and stream", kStateError);
        }
        const auto& window = direction == KCP_HOST_FORWARD ? s->forward : s->reverse;
        if (!window.descriptor || window.epoch >= std::numeric_limits<int32_t>::max()) {
            return Status("KCP direction is unprepared or has exhausted its epochs", kStateError);
        }
        s->submission = direction;
        *submission = {reinterpret_cast<uintptr_t>(window.descriptor), window.words, s->config.rank,
            s->config.world, s->config.heads, s->config.exchange_mode, window.epoch + 1};
        return 0;
    });
}

extern "C" void kcp_host_finish(int64_t id, uint32_t direction, int submitted)
{
    const std::lock_guard<std::mutex> lock(mutex);
    auto* s = Find(id);
    if (s && s->submission == direction) {
        if (submitted) {
            ++(direction == KCP_HOST_FORWARD ? s->forward.epoch : s->reverse.epoch);
        }
        s->submission.reset();
        submissionFinished.notify_all();
    }
}

extern "C" int kcp_host_seal(int64_t id)
{
    return Call([&] {
        std::unique_lock<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || poisoned || !CurrentDevice(s->config.device)) {
            return Status("invalid KCP session, failed collective setup or current device", kStateError);
        }
        s->sealed = true;
        const auto sealed = submissionFinished.wait_for(lock, std::chrono::seconds(15), [id] {
            auto* current = Find(id);
            return !current || !current->submission;
        });
        return sealed ? 0 : Status("timed out sealing KCP host submissions", kStateError);
    });
}

extern "C" int kcp_host_drain(int64_t id, int* completionStatus)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || s->submission || !completionStatus || !CurrentDevice(s->config.device)) {
            return Status("cannot drain KCP session on this device", kStateError);
        }
        *completionStatus = 0;
        const auto& c = s->config;
        const auto rc = Status("drain KCP stream", kcp_shmem_drain(reinterpret_cast<aclrtStream>(c.stream)));
        s->drained = s->sealed && rc == 0;
        if (rc) {
            return rc;
        }
        *completionStatus = kcp_shmem_check_forward(s->forward.arena, c.world, c.heads,
            c.exchange_mode, s->forward.epoch);
        if (!*completionStatus && s->reverse.epoch) {
            *completionStatus = kcp_shmem_check_reverse(s->reverse.arena, c.world, c.heads, s->reverse.epoch);
        }
        return 0;
    });
}

extern "C" int kcp_host_destroy(int64_t id)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !s->sealed || !s->drained || !CurrentDevice(s->config.device)) {
            return Status("KCP session must be sealed and drained before destroy", kStateError);
        }
        int rc = 0;
        for (auto* window : {&s->reverse, &s->forward}) {
            if (window->descriptor) {
                const auto freed = aclrtFree(window->descriptor);
                if (!rc) rc = freed;
            }
        }
        if (s->reverse.arena) kcp_shmem_free_reverse(s->reverse.arena);
        const auto finalized = kcp_shmem_finalize(s->forward.arena);
        active.reset();
        poisoned = finalized != 0 || rc != 0;
        return Status("destroy KCP session", finalized ? finalized : rc);
    });
}

extern "C" int kcp_host_read_context(int64_t id, uint32_t direction, int64_t* words, size_t count)
{
    return Call([&] {
        const std::lock_guard<std::mutex> lock(mutex);
        auto* s = Find(id);
        if (!s || !words || direction > KCP_HOST_REVERSE || !CurrentDevice(s->config.device)) {
            return Status("invalid KCP diagnostic request", kArgumentError);
        }
        const auto& window = direction == KCP_HOST_FORWARD ? s->forward : s->reverse;
        if (!window.descriptor || count != window.words) {
            return Status("invalid KCP diagnostic buffer", kArgumentError);
        }
        const auto bytes = count * sizeof(int64_t);
        return Status("read communication descriptor",
            aclrtMemcpy(words, bytes, window.descriptor, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    });
}
