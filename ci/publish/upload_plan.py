"""Publish one validated native wheel to OBS."""
import base64
import hashlib

from package_plan import stale_latest_keys
import obs_publish as obs
from regression import should_run_atk


def uses_latest(branch):
    return branch != "main" and should_run_atk("daily", branch)


def obs_prefix(channel, package):
    base = obs.NIGHTLY_PREFIX if channel == "daily" else obs.PREFIX_ROOT
    return f"{base}/{package.replace('_', '-')}"


def list_project(client, bucket, prefix):
    status, message, objects = obs.list_all(client, bucket, prefix + "/")
    if not obs.is_ok(status):
        raise RuntimeError(f"OBS listing failed: {prefix}: {status} {message}")
    return objects


def stat_object(client, key):
    status, message, objects = obs.list_all(client, obs.DEFAULT_BUCKET, key, page_size=10)
    if not obs.is_ok(status):
        raise RuntimeError(f"OBS listing failed: {key}: {status} {message}")
    return objects.get(key)


def ensure_object(client, wheel, key, identity, *, run_id=None):
    existing = stat_object(client, key)
    if existing == identity:
        return "verified-existing"
    if run_id and existing is not None:
        raise RuntimeError(f"Refusing to overwrite an existing Daily candidate: {key}")

    from obs import PutObjectHeader
    md5 = base64.b64encode(bytes.fromhex(identity.etag)).decode("ascii")
    headers = PutObjectHeader(md5=md5, contentLength=identity.size)
    metadata = {"fla-run": run_id} if run_id else None
    response = client.putFile(obs.DEFAULT_BUCKET, key, str(wheel), headers=headers, metadata=metadata)
    status, message = obs.resp_status(response)
    if not obs.is_ok(status) or stat_object(client, key) != identity:
        raise RuntimeError(f"OBS PUT or size/ETag verification failed: {key}: {status} {message}")
    return "uploaded"


def publish(client, wheel, info):
    channel = info["channel"]
    prefix = obs_prefix(channel, info["package"])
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
    parent = f"{prefix}/{wheel.name}"
    results = {parent: ensure_object(client, wheel, parent, identity)}
    if channel == "daily" and uses_latest(info["branch"]):
        # Both architectures publish now. Keep the previous latest until the cross-runner verdict.
        if not info.get("build_id"):
            raise ValueError("Missing Daily run attempt for latest")
        latest = prefix + "/latest"
        stale_latest_keys(list_project(client, obs.DEFAULT_BUCKET, latest), latest, [wheel.name])
        key = f"{latest}/{wheel.name}"
        results[key] = ensure_object(client, wheel, key, identity, run_id=info["build_id"])
    return dict(info, size=identity.size, md5=identity.etag, objects=results)


def upload(wheel, info, access_key, secret_key):
    if not access_key or not secret_key:
        raise RuntimeError("Missing OBS credentials")
    client = obs.build_client(obs.DEFAULT_ENDPOINT, access_key, secret_key)
    try:
        receipt = publish(client, wheel, info)
        print(f"OBS verified {wheel.name} sha256={info['sha256']}", flush=True)
        return receipt
    finally:
        client.close()
