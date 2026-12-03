// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { KCP_HOST_ABI_VERSION = 1, KCP_HOST_FORWARD = 0, KCP_HOST_REVERSE = 1 };

typedef struct {
    int32_t device;
    uint32_t rank;
    uint32_t world;
    uint32_t heads;
    uint32_t transport;
    uint32_t exchange_mode;
    uint32_t reserve_reverse;
    uintptr_t stream;
} KcpHostConfig;

typedef struct {
    uintptr_t address;
    uint64_t words;
    uint32_t rank;
    uint32_t world;
    uint32_t heads;
    uint32_t exchange_mode;
    uint32_t epoch;
} KcpHostSubmission;

uint32_t kcp_host_abi_version(void);
const char* kcp_host_last_error(void);
size_t kcp_host_uid_size(void);
int kcp_host_get_uid(uint8_t* uid, size_t size);
int kcp_host_preflight(const KcpHostConfig* config, const int64_t* rank_to_pe);
/* All PEs call create with the same UID, geometry and PE map. The caller owns
 * the ACL device binding and keeps the stream alive through destroy. */
int kcp_host_create(const KcpHostConfig* config, const int64_t* rank_to_pe,
    const uint8_t* uid, size_t uid_size, int64_t* session);
/* Prepare the reverse arena on all PEs before the first reverse submission. */
int kcp_host_prepare_reverse(int64_t session);
/* Match every successful begin with finish. Commit the epoch only if the
 * launcher accepted the operation. The descriptor lives until destroy. */
int kcp_host_begin(int64_t session, uint32_t direction, int32_t device,
    uintptr_t stream, KcpHostSubmission* submission);
void kcp_host_finish(int64_t session, uint32_t direction, int submitted);
int kcp_host_seal(int64_t session);
/* A zero return means the stream drained. Check completion_status separately
 * for a kernel protocol error. The caller coordinates successful drains across
 * all PEs before entering collective destroy. */
int kcp_host_drain(int64_t session, int* completion_status);
int kcp_host_destroy(int64_t session);
int kcp_host_read_context(int64_t session, uint32_t direction, int64_t* words, size_t count);

#ifdef __cplusplus
}
#endif
