"""Expose one native Daily run as an early smoke step and a final build/upload step."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pipeline
from package_plan import atomic_write


def worker(state):
    def report(smoke):
        for branch in smoke:
            dest = state / "reports" / branch
            dest.mkdir(parents=True)
            for name in ("summary.md", "models.md", "results.json"):
                path = Path(os.environ["REPORTS"]) / branch / name
                if path.is_file():
                    shutil.copyfile(path, dest / name)
        atomic_write(state / "smoke.json", smoke)

    status = pipeline.run(report)
    atomic_write(state / "final.json", {"status": status})


def wait_for(state, result, offset=0):
    # The worker alone holds the lock. Never wait indefinitely for a dead process.
    with (state / "lock").open("rb") as lock, (state / "log").open("rb") as log:
        log.seek(offset)
        while not result.exists():
            shutil.copyfileobj(log, sys.stdout.buffer)
            sys.stdout.buffer.flush()
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.5)
                continue
            break
        shutil.copyfileobj(log, sys.stdout.buffer)
        if not result.exists():
            raise SystemExit(f"::error::Daily worker stopped before writing {result.name}")
        return json.loads(result.read_bytes()), log.tell()


def smoke_step():
    state = Path(tempfile.mkdtemp(prefix="daily-", dir=os.environ["RUNNER_TEMP"]))
    # Redirect all streams so the Actions step can finish. Keep runner tracking
    # enabled so job cancellation cleans up the worker and its children.
    with (state / "lock").open("wb") as lock, (state / "log").open("wb") as log:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.Popen([sys.executable, "-u", __file__, "worker", str(state)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         pass_fds=(lock.fileno(),))
    smoke, offset = wait_for(state, state / "smoke.json")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"state={state}", file=output)
        print(f"offset={offset}", file=output)
        print(f"planned={str(bool(smoke)).lower()}", file=output)
    return int(not all(smoke.values()))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        raise SystemExit(smoke_step())
    if sys.argv[1:] == ["finish"]:
        folder = Path(os.environ["DAILY_STATE"])
        final, _ = wait_for(folder, folder / "final.json", int(os.environ["DAILY_OFFSET"]))
        raise SystemExit(final["status"])
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(Path(sys.argv[2]))
    else:
        raise SystemExit("Expected smoke or finish")
