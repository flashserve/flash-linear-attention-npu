// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
// Fifth word of each scan segment. Stripe is a protocol tag, not a helper.
// Only segments without predecessor or successor may leave the owner.
namespace ScanPiece {
constexpr int Stripe = -1;
constexpr int Owner = 0;
constexpr int Auxiliary = 1;
constexpr int LocalTeam = 2;
} // namespace ScanPiece

// Three local levels over eight consecutive ranks. Up to 16 stripes
// need at most four inter-stripe distances. The descriptor follows the
// rank-local doubling links, even when one rank owns multiple pieces.
namespace MultiRootLayout {
constexpr int Width = 8;
constexpr int Levels = 4;
constexpr int Rank = 0;
constexpr int Stripes = 1;
constexpr int First = 2;
constexpr int Previous = First + Width;
constexpr int Active = Previous + 1;
constexpr int Forward = Active + 1;
constexpr int Carry = Forward + Levels;
constexpr int Receive = Carry + 1;
constexpr int Pe = Receive + 1;
constexpr int Before = Pe + Width;
constexpr int After = Before + Levels;
constexpr int Words = After + Levels;
constexpr int MatrixSlots = 5;
constexpr int Lanes = 4 * MatrixSlots + 2;
constexpr bool EligibleWorld(int world)
{
    // Shape-independent reservation. A session may alternate both scan keys.
    return world >= Width;
}
} // namespace MultiRootLayout

namespace ScanTail {
constexpr int MaxBanks = 4;
// Total useful prefix before the terminal state is needed. This bound
// includes the permanent bank. Replay of outgoing summaries is independent.
constexpr int PrefetchTokens = 16 * 1024;
// Additional tiles for the private, replay-free second window.
constexpr int ExtraTiles(int length, int block, int resident, int main)
{
    if (length <= resident * block || length > MaxBanks * main * block) return 0;
    return (length <= 2 * main * block ? 2 : MaxBanks) * main - resident;
}
} // namespace ScanTail
} // namespace FlashKdaCp
