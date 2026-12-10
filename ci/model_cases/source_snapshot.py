"""Create one immutable PR merge bundle and restore it on each model runner."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


SNAPSHOT_REF = "refs/heads/model-regression"


def git(repo, *args, env=None):
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "gc.auto=0", *map(str, args)],
        cwd=repo, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})},
        text=True, encoding="utf8", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=300,
    )
    if result.returncode:
        raise RuntimeError(f"Snapshot git {args[0]} failed: {result.stderr.strip()}\n{result.stdout.strip()}")
    return result.stdout.strip()


def require_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"Expected a full Git commit SHA, got {value!r}")
    return value


def verify(repo, target):
    sha, base, head = (require_sha(target[key]) for key in ("sha", "base_sha", "head_sha"))
    actual = git(repo, "show", "-s", "--format=%H %P", sha).split()
    if actual != [sha, base, head]:
        raise ValueError(f"Snapshot must have pinned base/head parents: {actual}")


def create(repository, target, bundle):
    if target["source"] != "pr":
        return target
    base, head = (require_sha(target[key]) for key in ("base_sha", "head_sha"))
    bundle = Path(bundle).resolve()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    # A fresh, non-shallow bare repository also supports old release branches
    # and fork heads. Never execute or check out PR code on the control runner.
    with tempfile.TemporaryDirectory(prefix="model-source-") as temporary:
        repo = Path(temporary)
        git(repo, "init", "--bare")
        git(repo, "fetch", "--no-tags", "--no-write-fetch-head", repository, base, head)
        tree = git(repo, "merge-tree", "--write-tree", base, head)
        require_sha(tree)  # Conflicts fail before any snapshot can be published.
        timestamp = max(int(git(repo, "show", "-s", "--format=%ct", sha)) for sha in (base, head))
        identity = {f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER")
                    for field, value in (("NAME", "Model regression"),
                                         ("EMAIL", "model-regression@example.invalid"),
                                         ("DATE", f"@{timestamp} +0000"))}
        sha = git(repo, "commit-tree", tree, "-p", base, "-p", head,
                  "-m", f"Model regression snapshot: {base} + {head}", env=identity)
        result = {**target, "sha": sha}
        verify(repo, result)
        git(repo, "update-ref", SNAPSHOT_REF, sha)
        # Self-contained history lets both NPU runners restore without fetching
        # moving GitHub refs, including after the target branch has advanced.
        git(repo, "bundle", "create", bundle, SNAPSHOT_REF)
    return result


def restore(target, bundle, checkout):
    if target["source"] != "pr":
        raise ValueError("Only PR targets use a merge bundle")
    sha = require_sha(target["sha"])
    bundle = Path(bundle).resolve(strict=True)
    checkout = Path(checkout).resolve()
    checkout.mkdir()  # Refuse to reuse a previous task's checkout.
    git(checkout, "init")
    git(checkout, "bundle", "verify", bundle)
    git(checkout, "fetch", "--no-tags", bundle, SNAPSHOT_REF)
    if git(checkout, "rev-parse", "FETCH_HEAD") != sha:
        raise ValueError("Bundle commit does not match the prepared snapshot SHA")
    verify(checkout, target)
    git(checkout, "-c", f"core.hooksPath={os.devnull}", "checkout", "--detach", sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "restore"))
    parser.add_argument("--target", required=True, help="Pinned target JSON from the control job")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--repository", help="Source repository URL (create only)")
    parser.add_argument("--checkout", type=Path, help="New DUT checkout directory (restore only)")
    args = parser.parse_args()
    target = json.loads(args.target)
    if args.action == "restore":
        if args.checkout is None:
            parser.error("restore requires --checkout")
        restore(target, args.bundle, args.checkout)
    else:
        if target["source"] == "pr" and not args.repository:
            parser.error("PR create requires --repository")
        target = create(args.repository, target, args.bundle)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as stream:
            stream.write(f"sha={target['sha']}\ntarget={json.dumps(target, separators=(',', ':'))}\n")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as stream:
            stream.write("## 待测源码快照\n\n```json\n" + json.dumps(target, indent=2) + "\n```\n")


if __name__ == "__main__":
    main()
