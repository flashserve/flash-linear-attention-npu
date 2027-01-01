# SPDX-License-Identifier: BSD-3-Clause
"""Summarize CP2 msprof directories with rank{0,1} and summary{0,1}.csv."""
import csv
import json
from pathlib import Path
import statistics
import sys


def samples(directory, rank):
    lines = (directory / f"rank{rank}").read_text(errors="replace").splitlines()
    assert any(line.startswith("validated") for line in lines), directory
    cases = [json.loads(line[7:]) for line in lines if line.startswith("SAMPLE ")]
    tasks = []
    extra = []
    with (directory / f"summary{rank}.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["Op Name"]
            duration = float(row["Task Duration(us)"])
            if "barrier_on_stream" in name:
                extra.clear()
            elif "FlashKdaCp" in name:
                assert duration > 0
                tasks.append((duration, sum(extra), len(extra)))
                extra.clear()
            elif "PublishBudget" not in name and "ReadBudget" not in name:
                extra.append(duration)
    assert len(tasks) == len(cases)*6, (len(tasks), len(cases))
    for i, case in enumerate(cases):
        yield case, tasks[6*i+1:6*i+6]


def summarize(job):
    ranks = [list(samples(Path(job), r)) for r in (0, 1)]
    assert len(ranks[0]) == len(ranks[1]) > 0
    for (a, left), (b, right) in zip(*ranks):
        assert a[:5] == b[:5] and len(a) == len(b)
        def slowest(metric):
            return round(statistics.median(max(metric(x), metric(y)) for x, y in zip(left, right)), 3)
        peak, outputs = (max(a[5], b[5]), max(a[6], b[6])) if len(a) == 8 else ("", "")
        yield [*a[:5], slowest(lambda t: t[0]), slowest(lambda t: t[1]),
               slowest(lambda t: t[0]+t[1]), max(t[2] for t in left+right), peak, outputs,
               max(a[-1], b[-1])]


def compare(old, new, output):
    baseline, candidate = list(summarize(old)), list(summarize(new))
    assert len({tuple(s[:5]) for s in baseline}) == len(baseline)
    assert {tuple(s[:5]) for s in baseline} <= {tuple(s[:5]) for s in candidate}
    with open(output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "T", "H", "HV", "partition", "case", "main_us", "extra_us",
                    "main_plus_extra_us", "extra_tasks", "peak_delta_bytes", "output_bytes", "rel_l2_vs_plain"])
        for label, data in (("R50", baseline), ("C64", candidate)):
            for row in data:
                w.writerow([label, *row])


if __name__ == "__main__":
    compare(*sys.argv[1:])