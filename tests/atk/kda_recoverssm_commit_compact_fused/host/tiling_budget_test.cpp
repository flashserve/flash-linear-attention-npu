#include "kda_recoverssm_commit_compact_fused_tiling.h"

using namespace KdaRecoverssm;

// Synthetic available UB sizes exercise the same predicate used after GetCoreMemSize.
static_assert(CommitUbBytes(A2A3Rows, A2A3TokenTile) == 148480, "A2/A3 slot sizes changed");
static_assert(!HasCommitUb(150527, false) && HasCommitUb(150528, false), "A2/A3 UB boundary");
static_assert(CommitUbBytes(A5Rows, A5TokenTile) == 230400, "A5 slot sizes changed");
static_assert(!HasCommitUb(232447, true) && HasCommitUb(232448, true), "A5 UB boundary");

int main() { return 0; }
