"""Publish the exact three native wheels from one Actions plan to OBS."""
import base64
import hashlib
import json
import os
from pathlib import Path

from package_plan import atomic_write, stale_latest_keys
from wheel_contract import planned_wheels
import obs_publish as obs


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


def ensure_object(client, wheel, key, identity, channel):
    existing = stat_object(client, key)
    if existing == identity:
        return "verified-existing"
    if existing is not None and channel == "release":
        raise RuntimeError(f"Release key already contains different or unverifiable bytes: {key}")

    from obs import PutObjectHeader
    md5 = base64.b64encode(bytes.fromhex(identity.etag)).decode("ascii")
    headers = PutObjectHeader(md5=md5, contentLength=identity.size)
    response = client.putFile(obs.DEFAULT_BUCKET, key, str(wheel), headers=headers)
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
    keys = [f"{prefix}/{wheel.name}"]
    if channel == "daily":
        latest = prefix + "/latest"
        stale_latest_keys(list_project(client, obs.DEFAULT_BUCKET, latest), latest, [wheel.name])
        keys.append(f"{latest}/{wheel.name}")
    results = {key: ensure_object(client, wheel, key, identity, channel) for key in keys}
    if channel == "daily":
        # Check both destinations again before retiring older versions of this slot.
        listing = list_project(client, obs.DEFAULT_BUCKET, latest)
        if listing.get(keys[1]) != identity or stat_object(client, keys[0]) != identity:
            raise RuntimeError("OBS objects changed before latest cleanup")
        stale = stale_latest_keys(listing, latest, [wheel.name])
        if len(stale) > 200:
            raise RuntimeError("Too many obsolete latest objects")
        for key in stale:
            status, message = obs.resp_status(client.deleteObject(obs.DEFAULT_BUCKET, key))
            if not obs.is_ok(status):
                raise RuntimeError(f"Could not retire {key}: {status} {message}")
    return dict(info, size=identity.size, md5=identity.etag, objects=results)


def main():
    env = os.environ
    reports = Path(env["REPORTS"])
    wheels = planned_wheels(Path(env["FLA_PKG_RUN_ROOT"]), json.loads(env["PLAN_JSON"]),
                            env["DAILY_BRANCH"], env["DAILY_ARCH"], env["FLA_DAILY_RUN_ID"])
    if not env.get("OBS_ACCESS_KEY") or not env.get("OBS_SECRET_KEY"):
        raise RuntimeError("Missing OBS credentials")
    client = obs.build_client(obs.DEFAULT_ENDPOINT, env["OBS_ACCESS_KEY"], env["OBS_SECRET_KEY"])
    receipts = []
    try:
        for wheel, info in wheels:
            receipts.append(publish(client, wheel, info))
            atomic_write(reports / "upload.json", {"verified": receipts})
            print(f"OBS verified {wheel.name} sha256={info['sha256']}", flush=True)
    finally:
        (reports / "upload.md").write_text(
            f"### OBS 源端校验 · {len(receipts)}/{len(wheels)} 个 wheel 通过\n", encoding="utf-8")
        client.close()


if __name__ == "__main__":
    main()
