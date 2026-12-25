"""Manual check of the FLA Daily archive paths. Never write to the packages bucket."""
import base64
import hashlib
import os
import re
import secrets
import sys
import time
import urllib.request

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
    current = listing(client, STAGING, key).get(key)
    if cleanup:
        if current is None:
            print("Probe already absent:", key)
            return
        if current != expected:
            raise RuntimeError(f"Refusing to delete changed object: {key}")
        require_ok(client.deleteObject(STAGING, key), "DELETE")
        if key in listing(client, STAGING, key):
            raise RuntimeError(f"Probe still present: {key}")
        print("Verified probe removal:", key)
        return

    if current is not None:
        raise RuntimeError("Refusing to overwrite an existing object")
    # Let the always() step handle timeouts, including a lost PUT response.
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"probe={name}", file=output)
    print(f"Checking obs://{STAGING}/{key}")
    headers = PutObjectHeader(contentLength=len(data), contentType="text/plain",
                              md5=base64.b64encode(md5.digest()).decode())
    require_ok(client.putContent(STAGING, key, content=data, headers=headers), "PUT")
    if listing(client, STAGING, key).get(key) != expected:
        raise RuntimeError(f"Size or ETag mismatch: {key}")
    print("Verified staging size and ETag")
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(PUBLIC, timeout=10) as index:
                if name.encode() in index.read(4 * 1024 * 1024):
                    with urllib.request.urlopen(PUBLIC + name, timeout=10) as response:
                        if response.read(len(data) + 1) == data:
                            print("Verified DevCloud index and content:", PUBLIC + name)
                            return
        except OSError as error:
            print("Waiting for DevCloud:", getattr(error, "code", type(error).__name__))
        time.sleep(15)
    raise TimeoutError("Staging verified, DevCloud visibility unconfirmed after 10 minutes")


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
            for soc in ("a2", "a3", "a5"):
                for suffix in ("", "latest/"):
                    path = f"{PREFIX}-{soc}/{suffix}"
                    items = listing(client, obs.DEFAULT_BUCKET, path)
                    print(f"LIST {path} OK ({len(items)} objects)")
        else:
            probe(client, cleanup=mode == "cleanup")
    finally:
        client.close()


if __name__ == "__main__":
    main(sys.argv[1])
