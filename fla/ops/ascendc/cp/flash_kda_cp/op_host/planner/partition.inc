// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Global boundaries, dependencies and stable device visit order.
constexpr int Chunk = 64;
constexpr int MainTiles = 128;
constexpr int SpareTiles = 32;
constexpr int DirectTiles = MainTiles + SpareTiles;
constexpr int BankRows = SpareTiles * (3 * Chunk + Chunk / 2 + 2);

using Work = int64_t;
namespace W = TileWork;
static_assert(Chunk == W::Chunk);
constexpr int BankWork = 3 * W::D + 1 + 1; // W,U,Kg,Aqk,decay (rounded)

int Tiles(int length) { return length / Chunk + (length % Chunk != 0); }

struct Piece {
    int begin;
    int end;
    int first;
    int last;
    int Length() const { return end - begin; }
};
struct Chain {
    int first;
    int last;
    int index; // first piece in the first rank; subsequent pieces start at index zero
};
using Pieces = std::vector<Piece>;
struct Partition {
    std::vector<Pieces> parts;
    std::vector<Chain> chains;
    // Every rank has at most one run of private pieces. Each piece
    // retains its own tile rounding and state charge.
    std::array<Work, MaxRanks> privateScan{};
    bool aligned = true;
};

bool PartitionSequences(int world, const FlashKdaCpShape &shape, Partition &p)
{
    const int n = shape.tokens;
    const auto *edges = shape.cuSeqlens;
    const int count = shape.boundaryCount;
    const int64_t total = int64_t(world) * n;
    if (!edges || n < 1 || count < 2 || count > world * MaxSegments + 1 ||
        (shape.heads < 1 || shape.heads > 128) ||
        edges[0] != 0 || edges[count - 1] != total) {
        return false;
    }
    p.parts.resize(world);
    p.chains.reserve(count - 1);
    for (int i = 1; i < count; ++i) {
        if (edges[i] <= edges[i - 1] || edges[i] > total) return false;
        const int64_t lo = edges[i - 1];
        const int64_t hi = edges[i];
        const int first = static_cast<int>(lo / n);
        const int last = static_cast<int>((hi - 1) / n);
        p.chains.push_back({first, last, static_cast<int>(p.parts[first].size())});
        for (int r = first; r <= last; ++r) {
            if (p.parts[r].size() >= MaxSegments) return false;
            // Narrow only after intersecting with this rank's [base, base + n).
            const int64_t base = int64_t(r) * n;
            const int begin = static_cast<int>(std::max(lo, base) - base);
            const int end = static_cast<int>(std::min(hi, base + n) - base);
            p.parts[r].push_back({begin, end, first, last});
            if (first == last && end - begin < n) {
                p.privateScan[r] += Work(Tiles(end - begin)) * (W::Prepare + W::Direct) + 2 * W::State;
            }
            p.aligned &= (end - begin) % (2 * Chunk) == 0;
        }
    }
    return true;
}

// An independent outgoing piece may run before a terminal receive.
// Use this very same order for prediction and for the device descriptors.
const Piece &Ordered(const Pieces &parts, int rank, int i, int route, bool localFirst)
{
    const int count = static_cast<int>(parts.size());
    if (count > 1 && route != FLASH_KDA_CP_SCAN) {
        if (parts.back().last > rank) {
            i = i == 0 ? count - 1 : i - 1;
        } else if (localFirst && parts.front().first < rank) {
            i = (i + 1) % count;
        }
    }
    return parts[i];
}
