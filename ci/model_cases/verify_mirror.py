"""Compare the wheels used by the NPU jobs with the public mirror on a hosted runner."""
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from package import resolve, verify_stream, WheelPending


def installed_specs(root, rows, build, version, channel):
    specs = []
    for row in rows:
        tier = row["platform"]
        reports = list(root.glob(f"model-cases-{tier}-*/model-cases/package.json"))
        if len(reports) != 1:
            raise ValueError(f"{tier}: expected exactly one installation report")
        installed = json.loads(reports[0].read_bytes())
        staged = json.loads((reports[0].parents[1] / "resolved-package.json").read_bytes())
        expected = dict(source="local", build=build, platform=tier, architecture=row["cpu"],
                        version=version, channel=channel, package=f"flash-linear-attention-npu-{tier}")
        if (not installed.get("imported_path") or not installed.get("opp_path")
                or not re.fullmatch(r"[0-9a-f]{40}", installed["build_sha"])
                or not re.fullmatch(r"[0-9a-f]{64}", installed["sha256"])
                or any(installed.get(k) != v for k, v in expected.items())
                or any(staged.get(k) != installed[k] for k in (*expected, "filename", "build_sha", "bytes", "sha256"))):
            raise ValueError(f"{tier}: inconsistent local wheel identity or missing import evidence")
        specs.append(installed)
    if len({s["build_sha"] for s in specs}) != 1:
        raise ValueError("All local wheels must come from one build commit")
    return specs


def verify(spec):
    # Never fetch a URL supplied by an artifact or workflow input.
    remote = resolve(spec["platform"], spec["version"], spec["channel"], spec["architecture"])
    if remote["filename"] != spec["filename"]:
        raise ValueError(f"Mirror filename mismatch: {remote['filename']} vs {spec['filename']}")
    with urlopen(remote["url"], timeout=120) as response:
        verify_stream(response, spec)
    return remote["url"]


def compare(specs, timeout=3600):
    deadline = time.monotonic() + timeout
    pending = list(specs)
    while pending:
        for spec in pending.copy():
            try:
                url = verify(spec)
            except HTTPError as exc:
                if exc.code not in (404, 408, 429) and exc.code < 500:
                    raise
                reason = f"HTTP {exc.code}"
            except (WheelPending, URLError, TimeoutError, ConnectionError) as exc:
                reason = str(exc)
            else:
                pending.remove(spec)
                print(f"Verified {url} SHA256={spec['sha256']}", flush=True)
                yield spec, url
                continue
            print(f"Pending {spec['filename']}: {reason}", flush=True)
        if pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Mirror verification timed out: " + ", ".join(s["filename"] for s in pending))
            time.sleep(min(60, remaining))


def main():
    specs = installed_specs(Path("model-results"), json.loads(os.environ["MODEL_MATRIX"])["include"],
                            os.environ["CI_MODEL_LOCAL_BUILD"], os.environ["CI_MODEL_PACKAGE_VERSION"],
                            os.environ["CI_MODEL_CHANNEL"])
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as output:
        print(f"## 镜像包核验\n\n构建提交 `{specs[0]['build_sha']}`\n", file=output)
        try:
            for spec, url in compare(specs):
                print(f"- {spec['platform'].upper()} [{spec['filename']}]({url}) SHA256 一致 "
                      f"`{spec['sha256']}`", file=output)
        except Exception as exc:
            print(f"\n核验失败，{exc}", file=output)
            raise


if __name__ == "__main__":
    main()
