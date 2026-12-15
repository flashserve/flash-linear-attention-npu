"""Resolve and install a validated local or published FLA wheel."""
import argparse
from email.parser import BytesParser
import hashlib
from html.parser import HTMLParser
from importlib import metadata, util
import json
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import urlopen
import zipfile

try:
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version
except ImportError:
    from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
    from pip._vendor.packaging.version import Version

MIRROR = "https://mirrors.huaweicloud.com/ascend/repos/pypi/"


def validate_version(version, channel):
    pattern = (r"\d+\.\d+\.\d+" if channel == "release" else
               r"\d+(?:\.\d+){0,2}\.dev\d{8}\+(?:main\.)?[0-9a-f]{7,40}")
    if channel not in ("nightly", "release") or not re.fullmatch(pattern, version):
        raise ValueError("Supply a complete published version (daily requires date and commit), not latest or a range")
    Version(version)
    return version


class WheelPending(ValueError):
    """The requested file is not listed yet."""


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href" and v)


def select_wheel(html, index, tier, version, arch):
    if tier not in ("a2", "a5") or arch not in ("aarch64", "x86_64"):
        raise ValueError("Unsupported model platform or CPU architecture")
    name = f"flash-linear-attention-npu-{tier}"
    parser = Links()
    parser.feed(html)
    matches = set()
    for link in parser.links:
        url = urljoin(index, link)
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != urlsplit(MIRROR).netloc:
            continue
        if not parts.path.startswith(urlsplit(index).path):
            continue
        filename = unquote(parts.path.rsplit("/", 1)[-1])
        if not filename.endswith(".whl"):
            continue
        try:
            package, found, _, tags = parse_wheel_filename(filename)
        except ValueError:
            continue
        if package == name and found == Version(version) and any(t.platform.endswith("_" + arch) for t in tags):
            matches.add((url.split("#", 1)[0], filename))
    if not matches:
        raise WheelPending(f"Waiting for {name}=={version} for {arch}")
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}=={version} wheel for {arch}; found {len(matches)}")
    url, filename = matches.pop()
    return dict(platform=tier, architecture=arch, package=name, version=version, url=url, filename=filename)


def resolve(tier, version, channel, arch):
    validate_version(version, channel)
    index = MIRROR + ("nightly/" if channel == "nightly" else "") + f"flash-linear-attention-npu-{tier}/"
    with urlopen(index, timeout=60) as response:
        html = response.read().decode("utf-8")
    return dict(select_wheel(html, index, tier, version, arch), channel=channel)


def check_wheel(path, spec):
    with zipfile.ZipFile(path) as archive:
        files = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(files) != 1:
            raise ValueError("Wheel must contain one distribution metadata record")
        meta = BytesParser().parsebytes(archive.read(files[0]))
        if canonicalize_name(meta["Name"]) != spec["package"] or Version(meta["Version"]) != Version(spec["version"]):
            raise ValueError("Wheel metadata does not match the requested package and version")


def validate_build(build):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", build):
        raise ValueError("Supply a build directory name under CI_ROOT/oneoffs")


def local_spec(tier, version, channel, arch, build, directory):
    """Stage one validated wheel. Never mount the build tree in the test container."""
    validate_version(version, channel)
    validate_build(build)
    root = Path(os.environ["CI_ROOT"]).resolve(strict=True) / "oneoffs" / build
    receipt = root / "validated-release.json"
    if receipt.resolve(strict=True) != receipt:
        raise ValueError("Build receipt cannot use symlinks")
    data = json.loads(receipt.read_bytes())
    cpu = {"aarch64": "arm", "x86_64": "x86"}[arch]
    soc = {"a2": "ascend910b", "a5": "ascend950"}[tier]
    if (data["status"] != "success" or data["version"] != version or data["arch"] != cpu
            or not re.fullmatch(r"[0-9a-f]{40}", data["head_sha"])):
        raise ValueError("Unvalidated build or unexpected version, architecture or commit")
    if channel == "nightly" and not data["head_sha"].startswith(version.split("+")[1].split(".")[-1]):
        raise ValueError("Build commit does not match the daily version")
    matches = [w for w in data["wheels"] if w["soc"] == soc and w["arch"] == cpu]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one local wheel for {tier}/{arch}")
    wheel = matches[0]
    path = Path(wheel["path"])
    if (path.name != wheel["name"] or root not in path.parents or ".." in path.parts
            or path.resolve(strict=True) != path or not path.is_file()):
        raise ValueError("Wheel must be a regular file inside the selected build")
    package, found, _, tags = parse_wheel_filename(path.name)
    if (package != f"flash-linear-attention-npu-{tier}" or found != Version(version)
            or not any(t.platform.endswith("_" + arch) for t in tags)):
        raise ValueError("Wrong local wheel distribution, version or CPU architecture")
    installation = wheel["installation"]
    if (installation["status"] != "success" or installation["sha256"] != wheel["sha256"]
            or installation["wheel"] != path.name):
        raise ValueError("Missing validated installation for the selected wheel")
    spec = dict(platform=tier, architecture=arch, package=package, version=version, channel=channel,
                filename=path.name, source="local", build=build, build_sha=data["head_sha"],
                sha256=wheel["sha256"], bytes=wheel["size"])
    staged = directory / path.name
    with path.open("rb") as src, staged.open("xb") as dest:
        shutil.copyfileobj(src, dest)
    with staged.open("rb") as stream:
        verify_stream(stream, spec)
    check_wheel(staged, spec)
    return spec


def verify_stream(stream, spec):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(8 * 1024 * 1024):
        digest.update(block)
        size += len(block)
    if digest.hexdigest() != spec["sha256"] or size != spec["bytes"]:
        raise ValueError(f"Wheel SHA256/size mismatch: expected {spec['sha256']} ({spec['bytes']} bytes), "
                         f"got {digest.hexdigest()} ({size} bytes)")


def tested_release(receipt, tier, version, arch):
    """Use the successful model job's identity, never an index lookup, for ATK."""
    validate_version(version, "release")
    data = json.loads(receipt.read_bytes())
    expected = dict(platform=tier, version=version, architecture=arch, channel="release",
                    package=f"flash-linear-attention-npu-{tier}")
    filename = data["filename"]
    name, found, _, tags = parse_wheel_filename(filename)
    if (any(data.get(k) != v for k, v in expected.items())
            or not data.get("imported_path") or not data.get("opp_path")
            or not re.fullmatch("[0-9a-f]{64}", data["sha256"]) or data["bytes"] <= 0
            or Path(filename).name != filename or name != expected["package"] or found != Version(version)
            or not any(t.platform.endswith("_" + arch) for t in tags)):
        raise ValueError("Release ATK requires the exact wheel installed by the model job")
    # Paths and runtime fields are collected again inside the new container.
    return {**expected, **{k: data[k] for k in ("filename", "bytes", "sha256", "source", "build",
                                                "build_sha", "url") if k in data}}


def install(spec, report, target, staged=None, retain_dir=None):
    # The caller runs in a disposable CI container, never a shared host environment.
    with tempfile.TemporaryDirectory(prefix="fla-model-wheel-") as tmp:
        wheel = Path(tmp) / spec["filename"]
        if staged:
            shutil.copyfile(staged.parent / wheel.name, wheel)
            with wheel.open("rb") as stream:
                verify_stream(stream, spec)
        else:
            sha = hashlib.sha256()
            with urlopen(spec["url"], timeout=120) as response, wheel.open("wb") as stream:
                while block := response.read(8 * 1024 * 1024):
                    sha.update(block)
                    stream.write(block)
            report.update(sha256=sha.hexdigest(), bytes=wheel.stat().st_size)
        check_wheel(wheel, spec)
        if retain_dir and not staged and spec["channel"] == "release":
            # Local wheels are already staged there. Never upload binaries as reports.
            with wheel.open("rb") as src, (retain_dir / wheel.name).open("xb") as dest:
                shutil.copyfileobj(src, dest)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--target", str(target), str(wheel)], check=True)
    if Version(metadata.version(spec["package"])) != Version(spec["version"]):
        raise ValueError("Installed version differs from the requested version")
    package = util.find_spec("fla_npu")
    if package is None or not package.origin:
        raise ValueError("Installed fla_npu is not importable")
    expected = metadata.distribution(spec["package"]).locate_file("fla_npu/__init__.py").resolve()
    if expected != target.resolve() / "fla_npu/__init__.py" or Path(package.origin).resolve() != expected:
        raise ValueError(f"A source checkout shadows the installed wheel: {package.origin}")
    report["package_path"] = str(expected.parent)
    report["python"] = sys.version
    report["runtime"] = {p: metadata.version(p) for p in ("torch", "torch-npu", "numpy", "atk")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a2", "a5"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--channel", choices=("nightly", "release"), required=True)
    parser.add_argument("--arch", choices=("aarch64", "x86_64"), default=platform.machine())
    parser.add_argument("--report", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local-build")
    source.add_argument("--staged", type=Path)
    source.add_argument("--tested-release", type=Path)
    parser.add_argument("--retain-dir", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--install", action="store_true", help="Only inside a disposable test container")
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.local_build:
        report = local_spec(args.platform, args.version, args.channel, args.arch, args.local_build, args.report.parent)
    elif args.tested_release:
        if args.channel != "release":
            parser.error("Full ATK requires a release wheel")
        report = tested_release(args.tested_release, args.platform, args.version, args.arch)
    elif args.staged:
        report = json.loads(args.staged.read_bytes())
        if (report["source"] != "local" or report["platform"] != args.platform or report["version"] != args.version
                or report["channel"] != args.channel or report["architecture"] != args.arch
                or report["package"] != f"flash-linear-attention-npu-{args.platform}"
                or Path(report["filename"]).name != report["filename"]):
            raise ValueError("Staged wheel does not match this job")
    else:
        report = resolve(args.platform, args.version, args.channel, args.arch)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.install:
        if not args.target or args.local_build:
            parser.error("Install requires a private target and a staged or published wheel")
        install(report.copy(), report, args.target, args.staged or args.tested_release, args.retain_dir)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
