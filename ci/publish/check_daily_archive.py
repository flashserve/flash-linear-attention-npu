"""Manual check of the FLA Daily archive paths. Never write to the packages bucket."""
import base64
import hashlib
from html.parser import HTMLParser
import os
import re
import secrets
import sys
import time
import urllib.request
from urllib.parse import urljoin

from obs import ObsClient, PutObjectHeader

import obs_publish as obs


STAGING = "ascend-ci-artifacts-staging"
ENDPOINT = "https://obs.cn-southwest-2.myhuaweicloud.com"
PROJECT = "flash-linear-attention-npu"
PREFIX = f"{obs.NIGHTLY_PREFIX}/{PROJECT}"
PUBLIC = f"https://ascend.devcloud.huaweicloud.com/artifactory/ascend-pypi/nightly/{PROJECT}/"


def listing(client, bucket, prefix):
    status, _, items = obs.list_all(client, bucket, prefix)
    if not obs.is_ok(status):
        raise RuntimeError(f"LIST {prefix} failed (HTTP {status})")
    return items


def require_ok(response, operation):
    status, _ = obs.resp_status(response)
    if not obs.is_ok(status):
        raise RuntimeError(f"{operation} failed (HTTP {status})")


class Index(HTMLParser):
    def __init__(self, name):
        super().__init__()
        self.url = PUBLIC + name
        self.found = False

    def handle_starttag(self, tag, attrs):
        if tag == "a" and urljoin(PUBLIC, dict(attrs).get("href") or "") == self.url:
            self.found = True


def check_public(name, data):
    pending = {"index": PUBLIC, "download": PUBLIC + name}
    deadline = time.monotonic() + 600
    while pending and time.monotonic() < deadline:
        for target, url in list(pending.items()):
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    if target == "index":
                        index = Index(name)
                        index.feed(response.read().decode("utf-8", "replace"))
                        if not index.found:
                            continue
                    elif response.read(len(data) + 1) != data:
                        raise RuntimeError(f"Unexpected DevCloud content: {url}")
            except OSError as error:
                print(f"Waiting for {target}:", getattr(error, "code", type(error).__name__))
                continue
            print(f"Verified DevCloud {target}: {url}")
            del pending[target]
        if pending:
            time.sleep(30)
    if pending:
        raise TimeoutError(f"DevCloud unconfirmed after 10 minutes: {', '.join(pending)}")


def set_output(key, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"{key}={value}", file=output)


def remove_probe(client, key, expected):
    current = listing(client, STAGING, key).get(key)
    if current is None:
        return
    if current != expected:
        raise RuntimeError(f"Refusing to delete changed object: {key}")
    require_ok(client.deleteObject(STAGING, key), "DELETE")
    if key in listing(client, STAGING, key):
        raise RuntimeError(f"Probe still present: {key}")


def put_probe(client, key, data, headers, expected):
    for attempt in range(4):
        try:
            response = client.putContent(STAGING, key, content=data, headers=headers)
            status, _ = obs.resp_status(response)
            if obs.is_ok(status):
                return
            if status not in (-1, 408, 429) and status < 500:
                require_ok(response, "PUT")
        except OSError as error:
            print("Upload interrupted:", type(error).__name__)
        set_output("uncertain", "true")
        time.sleep(30)
        current = listing(client, STAGING, key).get(key)
        if current == expected:
            return
        if current is not None:
            raise RuntimeError(f"Refusing to overwrite changed object: {key}")
        print(f"Upload not confirmed after attempt {attempt + 1}")
    raise RuntimeError(f"Upload failed after 3 retries: {key}")


def probe(client, cleanup):
    run = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    stem = f"fla-archive-check-{run}-"
    name = os.environ["PROBE"] if cleanup else stem + secrets.token_hex(12) + ".txt"
    if not re.fullmatch(re.escape(stem) + r"[0-9a-f]{24}\.txt", name):
        raise ValueError("Unexpected staging probe name")
    key = f"{PREFIX}/{name}"
    data = (name + "\n").encode()
    md5 = hashlib.md5(data, usedforsecurity=False)
    expected = obs.RemoteObject(len(data), md5.hexdigest())
    if cleanup:
        remove_probe(client, key, expected)
        if os.getenv("UNCERTAIN") == "true":
            time.sleep(30)
            remove_probe(client, key, expected)
        print("Verified probe removal:", key)
        return

    if key in listing(client, STAGING, key):
        raise RuntimeError("Refusing to overwrite an existing object")
    set_output("probe", name)
    print(f"Checking obs://{STAGING}/{key}")
    headers = PutObjectHeader(contentLength=len(data), contentType="text/plain",
                              md5=base64.b64encode(md5.digest()).decode())
    put_probe(client, key, data, headers, expected)
    if listing(client, STAGING, key).get(key) != expected:
        raise RuntimeError(f"Size or ETag mismatch: {key}")
    print("Verified staging size and ETag")
    check_public(name, data)


def main(mode):
    if mode not in {"staging", "cleanup", "packages"}:
        raise ValueError("Unknown verification mode")
    ak, sk = os.environ["OBS_AK"], os.environ["OBS_SK"]
    if not ak or not sk:
        raise ValueError(f"Missing {mode} credentials")
    obs.quiet_obs_logger()
    client = ObsClient(access_key_id=ak, secret_access_key=sk, timeout=15,
                       server=obs.DEFAULT_ENDPOINT if mode == "packages" else ENDPOINT,
                       ssl_verify="/etc/ssl/certs/ca-certificates.crt")
    try:
        if mode == "packages":
            failures = []
            for soc in ("a2", "a3", "a5"):
                for suffix in ("", "latest/"):
                    path = f"{PREFIX}-{soc}/{suffix}"
                    try:
                        items = listing(client, obs.DEFAULT_BUCKET, path)
                        print(f"LIST {path} OK ({len(items)} objects)")
                    except RuntimeError as error:
                        print(f"::error::{error}")
                        failures.append(path)
            if failures:
                raise RuntimeError(f"Failed to list {len(failures)}/6 paths")
        else:
            probe(client, cleanup=mode == "cleanup")
    finally:
        client.close()


if __name__ == "__main__":
    main(sys.argv[1])
