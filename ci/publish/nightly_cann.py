"""Pin public CANN packages once, then prepare each native Daily image without publishing credentials."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from wheel_contract import ARCH_TO_WHEEL, cann_version

OBS = "https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com"
OPS = {"arm": "910b-ops", "x86": "950-ops"}
DOCKERFILE = Path(__file__).with_name("Dockerfile.nightly")


def prefix(machine):
    return f"version_combo_snapshot/latest/run/{machine}-linux/"


def packages(arch):
    machine = ARCH_TO_WHEEL[arch]
    folder = prefix(machine)
    query = urllib.parse.urlencode({"prefix": folder, "delimiter": "/", "max-keys": 1000})
    with urllib.request.urlopen(f"{OBS}/?{query}", timeout=20) as response:
        doc = ET.parse(response)
    if doc.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Incomplete CANN listing for {machine}")
    pattern = re.compile(re.escape(folder) + rf"Ascend-cann-(toolkit|{OPS[arch]})_"
                         rf"([0-9]+\.[0-9]+\.[0-9]+)_linux-{machine}\.run")
    versions = {}
    for item in doc.findall("{*}Contents"):
        match = pattern.fullmatch(item.findtext("{*}Key", ""))
        if match:
            kind, version = match.groups()
            etag = item.findtext("{*}ETag", "")
            size = int(item.findtext("{*}Size", "0"))
            if size <= 0 or not re.fullmatch(r'"[0-9a-fA-F]{32}(?:-[0-9]+)?"', etag):
                raise ValueError(f"Invalid CANN metadata for {match[0]}")
            versions.setdefault(version, {})[kind] = dict(etag=etag, size=size)
    return versions


def resolve_snapshot():
    # Never dispatch an older version while the latest is only partially published.
    for attempt in range(3):
        try:
            available = {arch: packages(arch) for arch in OPS}
            versions = set().union(*available.values())
            if not versions:
                raise ValueError("Empty CANN snapshot")
            version = max(versions, key=lambda v: tuple(map(int, v.split("."))))
            selected = {arch: items.get(version, {}) for arch, items in available.items()}
            for arch, items in selected.items():
                if set(items) != {"toolkit", OPS[arch]}:
                    raise ValueError(f"Incomplete CANN {version} for {arch}: {sorted(items)}")
            return dict(version=version, packages=selected)
        except (OSError, ValueError, ET.ParseError) as error:
            if attempt == 2:
                raise
            print(f"Retrying CANN snapshot: {error}", file=sys.stderr)
            time.sleep(20)


def download(path, arch, kind, version, item):
    machine = ARCH_TO_WHEEL[arch]
    name = f"Ascend-cann-{kind}_{version}_linux-{machine}.run"
    request = urllib.request.Request(f"{OBS}/{prefix(machine)}{name}", headers={"If-Match": item["etag"]})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as output:
        if response.status != 200 or response.headers.get("ETag") != item["etag"]:
            raise ValueError(f"CANN snapshot changed: {name}")
        for block in iter(lambda: response.read(1024 * 1024), b""):
            output.write(block)
            digest.update(block)
        if output.tell() != item["size"]:
            raise ValueError(f"Wrong CANN package size: {name}")
    print(f"{digest.hexdigest()}  {name}", file=sys.stderr)


def matching_image(tag, fingerprint):
    result = subprocess.run(["docker", "image", "inspect", "--format",
                             '{{.Id}} {{index .Config.Labels "fla.cann.snapshot"}}', tag],
                            text=True, capture_output=True)
    fields = result.stdout.split() if result.returncode == 0 else []
    return fields[0] if fields[1:] == [fingerprint] else None


def prepare(plan, arch, base):
    version = cann_version(plan)
    base_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", base],
                                      text=True).strip()
    if plan["channel"] == "release":
        return base_id, version

    items = plan["cann"]["packages"][arch]
    recipe = DOCKERFILE.read_bytes()
    key = json.dumps([base_id, arch, version, items], sort_keys=True).encode()
    fingerprint = hashlib.sha256(recipe + key).hexdigest()
    # One rolling tag per native runner. Downstream jobs only consume the immutable image ID.
    tag = f"fla-npu-nightly:{arch}"
    cached = matching_image(tag, fingerprint)
    if cached:
        return cached, version

    with tempfile.TemporaryDirectory(prefix="fla-cann-") as tmp:
        context = Path(tmp)
        (context / "Dockerfile").write_bytes(recipe)
        for kind in ("toolkit", OPS[arch]):
            download(context / f"{kind}.run", arch, kind, version, items[kind])
        # BuildKit resolves FROM itself, outside the runner's account-specific image aliases.
        parent = f"fla-npu-nightly:base-{arch}"
        subprocess.run(["docker", "image", "tag", base_id, parent], check=True, stdout=sys.stderr)
        subprocess.run(["docker", "build", "--pull=false", "--build-arg", f"BASE_IMAGE={parent}",
                        "--label", f"fla.cann.snapshot={fingerprint}", "-t", tag, tmp],
                       check=True, stdout=sys.stderr, env=dict(os.environ, DOCKER_BUILDKIT="1"))
    image = matching_image(tag, fingerprint)
    if not image:
        raise RuntimeError(f"Built image {tag} does not match CANN {version} snapshot {fingerprint}")
    return image, version


def main(plan, arch, base):
    image, version = prepare(plan, arch, base)
    if plan["channel"] == "daily":
        # The Python inspection overrides ENTRYPOINT. Exercise the wheel builder's real launch too.
        subprocess.run(["docker", "run", "--rm", "--network", "none", "--user", "0:0", "-e", "HOME=/tmp",
                        image, "bash", "-lc",
                        '[[ "$ASCEND_HOME_PATH" -ef /usr/local/Ascend/cann ]] || '
                        '{ echo "Unexpected ASCEND_HOME_PATH=$ASCEND_HOME_PATH" >&2; exit 1; }; '
                        'command -v bisheng'], check=True, stdout=sys.stderr)
    print(image, version)


if __name__ == "__main__":
    main(json.loads(os.environ["PLAN_JSON"]), sys.argv[1], sys.argv[2])
