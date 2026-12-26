"""Upload one checked wheel to exactly one archive destination."""
import base64
import hashlib
import time
from contextlib import ExitStack, closing

import obs_publish as obs
from package_plan import stale_latest_keys

STAGING_BUCKET = "ascend-ci-artifacts-staging"
STAGING_ENDPOINT = "https://obs.cn-southwest-2.myhuaweicloud.com"
STAGING_PREFIX = f"{obs.NIGHTLY_PREFIX}/flash-linear-attention-npu"


def build_destinations(channel, branch):
    if channel == "release":
        return ("release",)
    if channel != "daily":
        raise ValueError(f"Unknown package channel: {channel}")
    return ("staging",) if branch == "main" else ("staging", "latest")


def listing(client, bucket, prefix):
    status, message, objects = obs.list_all(client, bucket, prefix)
    if not obs.is_ok(status):
        raise RuntimeError(f"OBS listing failed: {prefix}: {status} {message}")
    return objects


def ensure_object(client, bucket, wheel, key, identity, *, retries):
    from obs import PutObjectHeader

    if listing(client, bucket, key).get(key) == identity:
        return "verified-existing"
    md5 = base64.b64encode(bytes.fromhex(identity.etag)).decode("ascii")
    headers = PutObjectHeader(md5=md5, contentLength=identity.size)
    for attempt in range(retries + 1):
        try:
            response = client.putFile(bucket, key, str(wheel), headers=headers)
            status, message = obs.resp_status(response)
        except OSError as error:
            status, message = -1, type(error).__name__
        if obs.is_ok(status):
            if listing(client, bucket, key).get(key) != identity:
                raise RuntimeError(f"OBS size/ETag verification failed: {key}")
            return "uploaded"
        if not retries or (status not in (-1, 408, 429) and status < 500):
            break
        # A timed-out PUT may have committed. Recheck before repeating the same PUT.
        print(f"::warning::Rechecking {key} after PUT attempt {attempt + 1} (HTTP {status})")
        time.sleep(30)
        if listing(client, bucket, key).get(key) == identity:
            return "uploaded"
    raise RuntimeError(f"OBS PUT failed: {key}: {status} {message}")


def obsolete(client, prefix, name):
    items = listing(client, obs.DEFAULT_BUCKET, prefix + "/")
    stale = stale_latest_keys(items, prefix, [name])
    if len(stale) > 200:
        raise RuntimeError(f"Too many obsolete latest objects under {prefix}")
    return items, stale


def publish(client, wheel, info, destination, *, packages_client=None):
    channel = info["channel"]
    if destination not in build_destinations(channel, info["branch"]) and not (
            destination == "history" and channel == "daily" and info["branch"] != "main"):
        raise ValueError(f"Invalid destination for {channel}: {destination}")
    # Only a single PUT gives the MD5 ETag used as the source-side receipt.
    if wheel.stat().st_size > obs.MULTIPART_THRESHOLD:
        raise ValueError(f"Cannot verify a multipart wheel using MD5: {wheel.name}")
    digest = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with wheel.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            sha.update(block)
    if sha.hexdigest() != info["sha256"]:
        raise ValueError(f"Wheel changed after validation: {wheel.name}")
    identity = obs.RemoteObject(wheel.stat().st_size, digest.hexdigest())
    bucket = obs.DEFAULT_BUCKET
    base = obs.PREFIX_ROOT if channel == "release" else obs.NIGHTLY_PREFIX
    prefix = f"{base}/{info['package'].replace('_', '-')}"
    if destination == "staging":
        bucket, prefix = STAGING_BUCKET, STAGING_PREFIX
    elif destination == "latest":
        prefix += "/latest"
        obsolete(client, prefix, wheel.name)

    key = f"{prefix}/{wheel.name}"
    if destination == "staging" and listing(packages_client, obs.DEFAULT_BUCKET, key).get(key) == identity:
        # The published flat directory can retain a wheel after staging has been drained.
        result = "verified-published"
    else:
        result = ensure_object(client, bucket, wheel, key, identity, retries=3 if channel == "daily" else 0)
    if destination == "latest":
        # Never delete an old version until its replacement is verified in this listing.
        items, stale = obsolete(client, prefix, wheel.name)
        if items.get(key) != identity:
            raise RuntimeError(f"Daily latest changed before cleanup: {key}")
        for old in stale:
            status, message = obs.resp_status(client.deleteObject(bucket, old))
            if not obs.is_ok(status):
                raise RuntimeError(f"Could not remove {old}: {status} {message}")
    return dict(info, size=identity.size, md5=identity.etag, objects={key: result})


def upload(wheel, info, access_key, secret_key, destination, *, packages=None):
    if not access_key or not secret_key:
        raise RuntimeError(f"Missing OBS credentials for {destination}")
    endpoint = STAGING_ENDPOINT if destination == "staging" else obs.DEFAULT_ENDPOINT
    options = {} if destination == "release" else {"ssl_verify": "/etc/ssl/certs/ca-certificates.crt"}
    with ExitStack() as clients:
        packages_client = None
        if destination == "staging":
            if not packages or not all(packages):
                raise RuntimeError("Missing OBS credentials for packages")
            # PACKAGES only reads the DevCloud flat prefix. Never use the mirrors writer here.
            reader = obs.build_client(obs.DEFAULT_ENDPOINT, *packages, **options)
            packages_client = clients.enter_context(closing(reader))
        client = clients.enter_context(closing(obs.build_client(endpoint, access_key, secret_key, **options)))
        receipt = publish(client, wheel, info, destination, packages_client=packages_client)
        for key, result in receipt["objects"].items():
            print(f"OBS {destination} {result} {key} sha256={info['sha256']}", flush=True)
        return receipt
