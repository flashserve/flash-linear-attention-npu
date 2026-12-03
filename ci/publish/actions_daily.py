"""Route one daily job per architecture and verify its published wheel bytes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from http.client import IncompleteRead
from urllib.parse import quote
from urllib.request import Request, urlopen

from daily_version import wheel_name
from verify_daily_public import DEFAULT_BASE, expected_rows, public_project

ARCH_LABEL = {"arm": "ARM64", "x86": "X64"}


def routes(config, runners=None):
    rows = []
    for arch, arch_label in ARCH_LABEL.items():
        primary = config[arch]["name"]
        if not primary or not config[arch]["user"] or primary in config["excluded"]:
            raise ValueError(f"Invalid primary runner configuration for {arch}")
        labels = ["self-hosted", "linux", arch_label, "fla-daily"]
        # With just the two primary machines we can route directly, without a PAT.
        slot = "fla-daily-primary"
        if runners is not None:
            eligible = []
            for runner in runners:
                registered = {item["name"].lower() for item in runner["labels"]}
                if (runner["status"] == "online" and runner["name"] not in config["excluded"]
                        and set(label.lower() for label in labels) <= registered):
                    eligible.append((runner["name"], registered))
            if not any(name == primary and slot in tags for name, tags in eligible):
                if any("fla-daily-standby" in tags for _, tags in eligible):
                    slot = "fla-daily-standby"
        rows.append({"arch": arch, "labels": labels + [slot]})
    return {"include": rows}


def build_jobs(config, arch, runner, account, role):
    if runner in config["excluded"]:
        raise ValueError("This runner is excluded from daily builds")
    if role == "fla-daily-standby":
        return 64
    primary = config[arch]
    if role != "fla-daily-primary" or (runner, account) != (primary["name"], primary["user"]):
        raise ValueError("Unexpected primary runner or service account")
    # Match nproc even when the runner is limited to a subset of the host CPUs.
    return int(subprocess.check_output(["nproc"], text=True).strip())


def inventory(token):
    runners = []
    for page in range(1, 101):
        url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runners?per_page=100&page={page}"
        req = Request(url, headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
        with urlopen(req, timeout=30) as response:
            batch = json.load(response)["runners"]
        runners.extend(batch)
        if len(batch) < 100:
            return runners
    raise ValueError("Runner inventory exceeds pagination limit")


def verify_hashes(plan, arch, root, timeout=3600):
    pending = {}
    for row in expected_rows(plan):
        if row["arch"] != arch:
            continue
        name = wheel_name(row["package"], row["branch"], row["date"], row["sha"], row["wheel_arch"])
        wheel = root / "out/daily" / row["branch"] / "wheels" / f"{row['soc']}-{arch}" / name
        receipt = json.loads(wheel.with_suffix(".cpu-install.json").read_text())
        with wheel.open("rb") as stream:
            digest = sha256(stream)
        if receipt.get("status") != "success" or digest != receipt.get("sha256"):
            raise ValueError(f"Missing matching install evidence: {name}")
        for subdir in ("", "latest/"):
            url = f"{DEFAULT_BASE}/{public_project(row['package'])}/{subdir}{quote(name)}"
            pending[url] = digest
    deadline = time.monotonic() + timeout
    while pending:
        for url, expected in list(pending.items()):
            try:
                with urlopen(url, timeout=60) as stream:
                    digest = sha256(stream)
            except (OSError, EOFError, IncompleteRead) as exc:
                print(f"Retry {url}: {exc}", file=sys.stderr, flush=True)
                continue
            if digest == expected:
                print(f"Verified {digest} {url}", flush=True)
                del pending[url]
        if pending:
            if time.monotonic() >= deadline:
                raise ValueError(f"Public SHA256 not verified: {list(pending)}")
            time.sleep(60)


def sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("matrix")
    jobs = sub.add_parser("jobs")
    jobs.add_argument("arch", choices=ARCH_LABEL)
    jobs.add_argument("role", choices=("fla-daily-primary", "fla-daily-standby"))
    verify = sub.add_parser("verify")
    verify.add_argument("plan", type=Path)
    verify.add_argument("arch", choices=ARCH_LABEL)
    verify.add_argument("state", type=Path)
    args = parser.parse_args()
    if args.command == "matrix":
        token = os.getenv("DAILY_RUNNERS_READ_TOKEN")
        config = json.loads(os.environ["DAILY_RUNNER_CONFIG"])
        matrix = routes(config, inventory(token) if token else None)
        print(json.dumps(matrix, separators=(",", ":")))
    elif args.command == "jobs":
        import pwd
        print(build_jobs(json.loads(os.environ["DAILY_RUNNER_CONFIG"]), args.arch,
                         os.environ["RUNNER_NAME"], pwd.getpwuid(os.geteuid()).pw_name, args.role))
    else:
        verify_hashes(json.loads(args.plan.read_text()), args.arch, args.state)
