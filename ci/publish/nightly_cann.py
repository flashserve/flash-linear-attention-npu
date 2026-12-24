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
CANN_VERSION = "9.3.0"
OPS = {"arm": "910b-ops", "x86": "950-ops"}
DOCKERFILE = Path(__file__).with_name("Dockerfile.nightly")


def prefix(machine):
    return f"version_combo_snapshot/{CANN_VERSION}/latest/run/{machine}-linux/"


def package_key(machine, kind):
    return f"{prefix(machine)}Ascend-cann-{kind}_{CANN_VERSION}_linux-{machine}.run"


def packages(arch):
    machine = ARCH_TO_WHEEL[arch]
    folder = prefix(machine)
    query = urllib.parse.urlencode({"prefix": folder, "delimiter": "/", "max-keys": 1000})
    with urllib.request.urlopen(f"{OBS}/?{query}", timeout=20) as response:
        doc = ET.parse(response)
    if doc.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Incomplete CANN listing for {machine}")
    expected = {package_key(machine, kind): kind for kind in ("toolkit", OPS[arch])}
    items = {}
    for item in doc.findall("{*}Contents"):
        key = item.findtext("{*}Key", "")
        if key not in expected:
            continue
        etag = item.findtext("{*}ETag", "")
        size = int(item.findtext("{*}Size", "0"))
        if size <= 0 or not re.fullmatch(r'"[0-9a-fA-F]{32}(?:-[0-9]+)?"', etag):
            raise ValueError(f"Invalid CANN metadata for {key}")
        items[expected[key]] = dict(etag=etag, size=size)
    if len(items) != len(expected):
        raise ValueError(f"Incomplete CANN {CANN_VERSION} for {arch} in {folder}: found {sorted(items)}")
    return items


def resolve_snapshot():
    # The two native directories can be updated at different times.
    for attempt in range(3):
        try:
            return dict(version=CANN_VERSION, packages={arch: packages(arch) for arch in OPS})
        except (OSError, ValueError, ET.ParseError) as error:
            if attempt == 2:
                raise
            print(f"Retrying CANN snapshot: {error}", file=sys.stderr)
            time.sleep(20)


def download(path, arch, kind, item):
    name = package_key(ARCH_TO_WHEEL[arch], kind)
    request = urllib.request.Request(f"{OBS}/{name}", headers={"If-Match": item["etag"]})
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


def snapshot_image(tag):
    result = subprocess.run(["docker", "image", "inspect", "--format",
                             '{{.Id}} {{with .Config.Labels}}{{index . "fla.cann.snapshot"}}{{end}}', tag],
                            text=True, capture_output=True)
    if result.returncode:
        return None, None
    fields = result.stdout.split()
    if len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{64}", fields[1]):
        raise RuntimeError(f"Missing Daily snapshot label on {tag}")
    return fields[0], fields[1]


def verify_image(image, arch, version, *, daily):
    # Exercise the build entrypoint as well as the independent Python toolchain gate.
    if daily:
        subprocess.run(["docker", "run", "--rm", "--network", "none", "--user", "0:0", "-e", "HOME=/tmp",
                        image, "bash", "-lc",
                        '[[ "$ASCEND_HOME_PATH" -ef /usr/local/Ascend/cann ]] || '
                        '{ echo "Unexpected ASCEND_HOME_PATH=$ASCEND_HOME_PATH" >&2; exit 1; }; '
                        'command -v bisheng'], check=True, stdout=sys.stderr)
    flags = ["--daily"] if daily else []
    with Path(__file__).with_name("build_env.py").open("rb") as script:
        subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", "--entrypoint", "python3",
                        image, "-", "inspect", ARCH_TO_WHEEL[arch], version, *flags],
                       stdin=script, check=True, stdout=sys.stderr)


def cleanup(*args):
    # Housekeeping must neither hide a build error nor corrupt the shell's image selection.
    try:
        return subprocess.check_output(["docker", *args], text=True, timeout=120).strip()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"::warning::Daily cleanup skipped: {error}", file=sys.stderr)
        return ""


def retire_images(arch, previous, current, base_id):
    # Retry untagged Daily builds that were still in use during a previous rotation.
    stale = cleanup("image", "ls", "--no-trunc", "--quiet", "--filter", "dangling=true",
                    "--filter", f"label=fla.cann.daily={arch}")
    for image in (set(stale.split()) | {previous}) - {None, current, base_id}:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            continue
        tags = cleanup("image", "inspect", "--format", "{{json .RepoTags}}", image)
        if tags in ("null", "[]"):
            # No force: Docker protects images referenced by running or stopped containers.
            cleanup("image", "rm", "--no-prune", image)
    # Only expire the marked install step. Never fall back to an unfiltered prune.
    cleanup("buildx", "prune", "--force", "--filter", "description~=fla-npu-daily-cann-install",
            "--filter", "until=48h")


def prepare(plan, arch, base):
    version = cann_version(plan)
    base_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", base],
                                      text=True).strip()
    if plan["channel"] == "release":
        verify_image(base_id, arch, version, daily=False)
        return base_id, version
    if version != CANN_VERSION:
        raise ValueError(f"Daily CANN version {version} does not match the {CANN_VERSION} snapshot source")

    items = plan["cann"]["packages"][arch]
    recipe = DOCKERFILE.read_bytes()
    key = json.dumps([base_id, OBS, prefix(ARCH_TO_WHEEL[arch]), items], sort_keys=True).encode()
    fingerprint = hashlib.sha256(recipe + key).hexdigest()
    # prepare_runner.sh holds the native runner lock through verification and promotion.
    tag = f"fla-npu-nightly:{arch}"
    previous, existing = snapshot_image(tag)
    if existing == fingerprint:
        verify_image(previous, arch, version, daily=True)
        retire_images(arch, previous, previous, base_id)
        return previous, version

    with tempfile.TemporaryDirectory(prefix="fla-cann-") as tmp:
        context = Path(tmp)
        (context / "Dockerfile").write_bytes(recipe)
        for kind in ("toolkit", OPS[arch]):
            download(context / f"{kind}.run", arch, kind, items[kind])
        # BuildKit resolves FROM itself, outside the runner's account-specific image aliases.
        parent = f"fla-npu-nightly:base-{arch}"
        subprocess.run(["docker", "image", "tag", base_id, parent], check=True, stdout=sys.stderr)
        candidate = f"fla-npu-nightly:{arch}-{context.name}"
        try:
            subprocess.run(["docker", "build", "--pull=false", "--build-arg", f"BASE_IMAGE={parent}",
                            "--label", f"fla.cann.snapshot={fingerprint}", "--label", f"fla.cann.daily={arch}",
                            "-t", candidate, tmp],
                           check=True, stdout=sys.stderr, env=dict(os.environ, DOCKER_BUILDKIT="1"))
            image, actual = snapshot_image(candidate)
            if actual != fingerprint:
                raise RuntimeError(f"Built image {candidate} does not match CANN {version} snapshot {fingerprint}")
            verify_image(image, arch, version, daily=True)
            subprocess.run(["docker", "image", "tag", image, tag], check=True, stdout=sys.stderr)
        finally:
            cleanup("image", "rm", "--no-prune", candidate)
    retire_images(arch, previous, image, base_id)
    return image, version


def main(plan, arch, base):
    image, version = prepare(plan, arch, base)
    print(image, version)


if __name__ == "__main__":
    main(json.loads(os.environ["PLAN_JSON"]), sys.argv[1], sys.argv[2])
