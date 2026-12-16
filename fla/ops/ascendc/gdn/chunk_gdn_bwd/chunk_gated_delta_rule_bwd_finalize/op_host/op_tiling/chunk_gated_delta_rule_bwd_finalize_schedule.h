#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_SCHEDULE_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_SCHEDULE_H
#include <cstdint>
namespace GDN::FinalizeSchedule {
// 0: generic/reordered metadata; >0: canonical equal-length sequences;
// -1: canonical packed chunks with all internal sequence boundaries aligned.
inline int64_t CanonicalChunkSchedule(
    const int64_t *cu, int64_t cuSize, const int64_t *pairs, int64_t pairSize,
    int64_t tokens, int64_t chunkSize)
{
    if (cu == nullptr || pairs == nullptr || cuSize < 2 || pairSize <= 0 ||
        pairSize % 2 != 0 || tokens <= 0 || chunkSize <= 0 || cu[0] != 0) {
        return 0;
    }
    const int64_t seqs = cuSize - 1;
    if (cu[seqs] != tokens) { return 0; }
    bool uniform = true;
    bool aligned = true;
    int64_t firstLength = 0;
    for (int64_t seq = 0; seq < seqs; ++seq) {
        if (cu[seq] < 0 || cu[seq] > tokens || cu[seq + 1] < cu[seq] ||
            cu[seq + 1] > tokens) { return 0; }
        const int64_t length = cu[seq + 1] - cu[seq];
        if (seq == 0) { firstLength = length; }
        uniform = uniform && length == firstLength;
        if (seq + 1 < seqs && cu[seq + 1] % chunkSize != 0) { aligned = false; }
    }
    if ((!uniform || firstLength <= 0) && !aligned) { return 0; }
    int64_t record = 0;
    const int64_t records = pairSize / 2;
    for (int64_t seq = 0; seq < seqs; ++seq) {
        const int64_t length = cu[seq + 1] - cu[seq];
        const int64_t chunks = length / chunkSize + (length % chunkSize != 0);
        if (chunks > records - record) { return 0; }
        for (int64_t local = 0; local < chunks; ++local, ++record) {
            if (pairs[2 * record] != seq || pairs[2 * record + 1] != local) { return 0; }
        }
    }
    if (record != records) { return 0; }
    if (uniform && firstLength > 0) {
        return firstLength / chunkSize + (firstLength % chunkSize != 0);
    }
    return aligned ? -1 : 0;
}
} // namespace GDN::FinalizeSchedule
#endif
