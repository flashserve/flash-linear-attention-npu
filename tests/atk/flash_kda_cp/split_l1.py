# SPDX-License-Identifier: BSD-3-Clause
"""Split the frozen L1 ATK suite into uniform CP shards, without renumbering."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("--out", type=Path, default=Path("shards"))
    args = p.parse_args()
    rows = json.loads(args.cases.read_text(encoding="utf-8"))
    if [r["id"] for r in rows] != list(range(10000)):
        p.error("expected the complete ordered 10000-case suite")
    args.out.mkdir(parents=True, exist_ok=False)
    start = 0
    for cp, count, size in [(2, 9000, 250), (4, 800, 100), (8, 160, 80), (16, 40, 40)]:
        for first in range(start, start + count, size):
            part = rows[first:first+size]
            for row in part:
                c = json.loads(row["inputs"][2]["range_values"])
                if c["cp"] != cp or c["case_id"] != row["id"]:
                    p.error(f"inconsistent CP or case_id at {row['id']}")
            path = args.out / f"{first}.json"
            path.write_text(json.dumps(part), encoding="utf-8")
            print(cp, path)
        start += count


if __name__ == "__main__":
    main()