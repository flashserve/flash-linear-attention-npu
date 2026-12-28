// SPDX-License-Identifier: BSD-3-Clause
// Device Segment is copied by value. Do not alias int32_t storage as a struct.
int32_t *Descriptor(int32_t *meta, int index)
{
    return meta + Contract::SegmentBase + Contract::SegmentWords * index;
}

void StoreSegment(int32_t *dst, Segment segment)
{
    std::memcpy(dst, &segment, sizeof(segment));
}

// Directed SCAN uses part as a side, never as a private scheduling role.
// An unbroken turn extends the earlier piece in place. State I/O needs
// two distinct records joined locally, without a SHMEM transfer.
const int32_t *AppendDirected(int32_t *meta, Segment s, bool turn, bool split)
{
    auto &count = meta[2];
    if (turn) {
        auto *previous = Descriptor(meta, count - 1);
        s.part = Contract::FoldedPart;
        if (split) {
            previous[3] = s.from = Contract::LocalTurn;
        } else {
            s.start = previous[0];
            s.from = previous[2];
            StoreSegment(previous, s);
            return previous;
        }
    }
    auto *dst = Descriptor(meta, count++);
    StoreSegment(dst, s);
    return dst;
}
