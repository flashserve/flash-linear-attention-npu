// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "shmem_session_common.h"

#include <cstring>

#include "acl/acl_rt.h"
#include "shmem.h"

namespace {
constexpr uint32_t kBootstrapSeconds = 30;
}

extern "C" int kcp_shmem_uid(uint8_t* bytes, size_t capacity)
{
    if (capacity < sizeof(aclshmemx_uniqueid_t)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    aclshmemx_uniqueid_t uid{};
    const auto status = aclshmemx_get_uniqueid(&uid);
    if (status == ACLSHMEM_SUCCESS) {
        std::memset(bytes, 0, capacity);
        std::memcpy(bytes, &uid, sizeof(uid));
    }
    return status;
}

int KcpShmem::InitializeShmem(const uint8_t* bytes, size_t capacity,
    uint32_t pe, uint32_t world, uint32_t mode, uint64_t heapBytes)
{
    if (capacity < sizeof(aclshmemx_uniqueid_t)) {
        return ACLSHMEM_INVALID_VALUE;
    }
    aclshmemx_uniqueid_t uid{};
    std::memcpy(&uid, bytes, sizeof(uid));
    // The named and historical host libraries link the same SHMEM runtime.
    if (aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        return ACLSHMEM_INVALID_VALUE;
    }
    aclshmemx_init_attr_t attributes{};
    auto status = aclshmemx_set_attr_uniqueid_args(pe, world, heapBytes, &uid, &attributes);
    if (status != ACLSHMEM_SUCCESS) {
        return status;
    }
    const int version = (1 << 16) + sizeof(attributes);
    data_op_engine_type_t engine;
    switch (mode) {
        case 0: engine = ACLSHMEM_DATA_OP_UDMA; break;
        case 1: engine = ACLSHMEM_DATA_OP_MTE; break;
        case 2: engine = ACLSHMEM_DATA_OP_ROCE; break;
        case 3: engine = static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE); break;
        default: return ACLSHMEM_INVALID_VALUE;
    }
    attributes.option_attr = {version, engine, kBootstrapSeconds,
                              kBootstrapSeconds, kBootstrapSeconds};
    return aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attributes);
}

extern "C" int kcp_shmem_finalize(uint8_t* arena)
{
    if (arena != nullptr) {
        aclshmem_free(arena);
    }
    return aclshmem_finalize();
}

extern "C" int kcp_shmem_drain(aclrtStream stream)
{
    return aclrtSynchronizeStreamWithTimeout(stream, 15000);
}
