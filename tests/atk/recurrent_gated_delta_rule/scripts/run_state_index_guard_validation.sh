#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# A device fault aborts only its own Python process. Keep every case isolated so
# one regression cannot reuse a poisoned context. Run all cases before reporting
# a failure so one crash does not hide the remaining results.
failed_cases=()
for case in \
  valid-mixed \
  accepted-over-length \
  accepted-zero \
  invalid-state-slot \
  legacy-layout \
  graph-replay
do
  if ! python3 "$SCRIPT_DIR/test_state_index_guards.py" --case "$case"; then
    failed_cases+=("$case")
  fi
done

if ((${#failed_cases[@]})); then
  printf 'FAILED cases (%d): %s\n' "${#failed_cases[@]}" "${failed_cases[*]}" >&2
  exit 1
fi
printf 'All state-index guard cases passed.\n'
