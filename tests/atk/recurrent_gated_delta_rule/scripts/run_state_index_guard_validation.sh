#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# A device fault aborts only its own Python process. Keep every case isolated so
# one regression cannot hide the remaining results or reuse a poisoned context.
for case in \
  valid-mixed \
  accepted-over-length \
  accepted-zero \
  invalid-state-slot \
  legacy-layout
do
  python3 "$SCRIPT_DIR/test_state_index_guards.py" --case "$case"
done
