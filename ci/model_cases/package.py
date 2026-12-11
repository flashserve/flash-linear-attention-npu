"""Resolve and install an exact published FLA wheel, without compiling the DUT."""
import argparse
from email.parser import BytesParser
import hashlib
from html.parser import HTMLParser
from importlib import metadata, util
import json
import platform
from pathlib import Path
import re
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
    pattern = (r"\d+\.\d+\.\d+(?:\.post\d+)?" if channel == "release" else
               r"\d+(?:\.\d+){0,2}\.dev\d{8}\+(?:main\.)?[0-9a-f]{7,40}")
    if channel not in ("nightly", "release") or not re.fullmatch(pattern, version):
        raise ValueError("Supply a complete published version (daily requires date and commit), not latest or a range")
    Version(version)
    return version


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


def install(spec, report):
    # The caller runs in a disposable CI container, never a shared host environment.
    with tempfile.TemporaryDirectory(prefix="fla-model-wheel-") as tmp:
        wheel = Path(tmp) / spec["filename"]
        sha = hashlib.sha256()
        with urlopen(spec["url"], timeout=120) as response, wheel.open("wb") as stream:
            while block := response.read(8 * 1024 * 1024):
                sha.update(block)
                stream.write(block)
        check_wheel(wheel, spec)
        report.update(spec, sha256=sha.hexdigest(), bytes=wheel.stat().st_size)
        names = ["flash-linear-attention-npu", *[f"flash-linear-attention-npu-{p}" for p in ("a2", "a3", "a5")]]
        old = []
        for name in names:
            try:
                metadata.version(name)
                old.append(name)
            except metadata.PackageNotFoundError:
                pass
        if old:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *old], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--force-reinstall", str(wheel)], check=True)
    if Version(metadata.version(spec["package"])) != Version(spec["version"]):
        raise ValueError("Installed version differs from the requested version")
    package = util.find_spec("fla_npu")
    if package is None or not package.origin:
        raise ValueError("Installed fla_npu is not importable")
    expected = metadata.distribution(spec["package"]).locate_file("fla_npu/__init__.py").resolve()
    if Path(package.origin).resolve() != expected:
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
    parser.add_argument("--install", action="store_true", help="Only inside a disposable test container")
    args = parser.parse_args()
    report = resolve(args.platform, args.version, args.channel, args.arch)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.install:
        install(report.copy(), report)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
