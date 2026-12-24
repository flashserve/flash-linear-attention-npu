"""Cache smoke-approved wheels on their native runners. OBS holds only small transaction markers."""
import base64
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import obs_publish as obs


def listing(client, prefix):
    status, message, objects = obs.list_all(client, obs.DEFAULT_BUCKET, prefix, page_size=10)
    if not obs.is_ok(status):
        raise RuntimeError(f"OBS listing failed: {prefix}: {status} {message}")
    return objects


def stat_object(client, key):
    return listing(client, key).get(key)


def require_ok(response, key):
    status, message = obs.resp_status(response)
    if not obs.is_ok(status):
        raise RuntimeError(f"OBS operation failed: {key}: {status} {message}")


def remove(client, key):
    require_ok(client.deleteObject(obs.DEFAULT_BUCKET, key), key)
    print(f"Removed {key}")


def put_verified(client, wheel, key, identity):
    from obs import PutObjectHeader
    md5 = base64.b64encode(bytes.fromhex(identity.etag)).decode("ascii")
    headers = PutObjectHeader(md5=md5, contentLength=identity.size)
    response = client.putFile(obs.DEFAULT_BUCKET, key, str(wheel), headers=headers)
    status, message = obs.resp_status(response)
    if not obs.is_ok(status) or stat_object(client, key) != identity:
        raise RuntimeError(f"OBS PUT or size/ETag verification failed: {key}: {status} {message}")


def approved_path(key):
    # Names include the project, version branch, build date, SHA and native architecture.
    name = key.rsplit("/", 1)[1]
    if not re.fullmatch(r"[a-zA-Z0-9_+.\-]+\.whl", name):
        raise ValueError(f"Invalid wheel name: {name}")
    return Path(os.environ["FLA_PKG_RUN_ROOT"]) / "latest-approved" / name


def verify_file(path, identity, sha256=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != identity.size:
        raise RuntimeError(f"Missing or invalid local wheel, keeping latest unchanged: {path}")
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != identity.etag or (sha256 and sha.hexdigest() != sha256):
        raise RuntimeError(f"Local wheel checksum mismatch: {path}")


def retain(key, wheel, identity, sha256):
    # The build directory is replaced on each run. Publish a separate verified copy atomically.
    dest = approved_path(key)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if wheel.is_symlink():
        raise ValueError(f"Unexpected wheel symlink: {wheel}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        temp = Path(stage) / dest.name
        shutil.copyfile(wheel, temp)
        verify_file(temp, identity, sha256)
        temp.replace(dest)


# LIST reveals the size and ETag, so reading the marker body needs no GetObject permission.
_PENDING = b"pending"
_APPROVED = b"approved"


def marker_identity(data):
    return obs.RemoteObject(len(data), hashlib.md5(data, usedforsecurity=False).hexdigest())


def mark(client, path, data):
    require_ok(client.putContent(obs.DEFAULT_BUCKET, path, data), path)
    if stat_object(client, path) != marker_identity(data):
        raise RuntimeError(f"Could not verify Daily state: {path}")


_RECORD = re.compile(r"(\d+-\d+)\.(\d+)\.([0-9a-f]{32})\.(?:new|(\d+)\.([0-9a-f]{32}))\.txn")


def record_prefix(key):
    if "/latest/" not in key:
        raise ValueError(f"Not a latest object: {key}")
    return key.replace("/latest/", "/rollback/") + ".pending/"


def attempt(run_id):
    if not re.fullmatch(r"\d+-\d+", run_id):
        raise ValueError(f"Invalid Daily attempt: {run_id}")
    return tuple(map(int, run_id.split("-")))


@dataclass(frozen=True)
class Pending:
    path: str
    candidate: obs.RemoteObject
    previous: obs.RemoteObject | None
    approved: bool = False


def pending(client, key, run_id):
    prefix = record_prefix(key)
    records = listing(client, prefix)
    if not records:
        return None
    if len(records) != 1:
        raise RuntimeError(f"Conflicting Daily transactions for {key}")
    path, saved = next(iter(records.items()))
    match = _RECORD.fullmatch(path.removeprefix(prefix))
    if not match or attempt(match[1]) > attempt(run_id):
        raise RuntimeError(f"Invalid or newer Daily transaction: {path}")
    candidate = obs.RemoteObject(int(match[2]), match[3])
    previous = obs.RemoteObject(int(match[4]), match[5]) if match[4] else None
    if saved not in (marker_identity(_PENDING), marker_identity(_APPROVED)):
        raise RuntimeError(f"Damaged Daily transaction: {path}")
    return Pending(path, candidate, previous, saved == marker_identity(_APPROVED))


def prepare(client, key, identity, run_id):
    """Return False for a previously verified wheel that can be reused."""
    attempt(run_id)
    # A retry can have the same filename and different bytes. Always recover the
    # last good content before deciding whether this build can replace it.
    resolve(client, key, run_id)
    previous = stat_object(client, key)
    if previous == identity:
        return False
    old = f"{previous.size}.{previous.etag}" if previous else "new"
    name = f"{run_id}.{identity.size}.{identity.etag}.{old}.txn"
    if not _RECORD.fullmatch(name):
        raise ValueError(f"Unsupported Daily object identity: {key}")
    path = record_prefix(key) + name
    if previous:
        verify_file(approved_path(key), previous)
    mark(client, path, _PENDING)
    if pending(client, key, run_id) != Pending(path, identity, previous) or stat_object(client, key) != previous:
        raise RuntimeError(f"Daily state or previous object changed: {key}")
    return True


def resolve_once(client, key, run_id, approval):
    saved = pending(client, key, run_id)
    if not saved and not approval:
        return
    current = stat_object(client, key)
    if approval:
        wheel, identity, sha256 = approval
        if current != identity or (saved and saved.candidate != identity):
            raise RuntimeError(f"Daily candidate changed: {key}")
        # Persist approval before local promotion or marker cleanup can fail.
        if saved and not saved.approved:
            mark(client, saved.path, _APPROVED)
        retain(key, wheel, identity, sha256)
    elif saved.approved:
        # Only the cleanup was interrupted. Never undo a successful smoke result.
        if current != saved.candidate:
            raise RuntimeError(f"Approved Daily object changed: {key}")
    elif current != saved.previous:
        if current is not None and current != saved.candidate:
            raise RuntimeError(f"Refusing to replace unrelated content: {key}")
        if saved.previous:
            wheel = approved_path(key)
            verify_file(wheel, saved.previous)
            put_verified(client, wheel, key, saved.previous)
        else:
            remove(client, key)
        if stat_object(client, key) != saved.previous:
            raise RuntimeError(f"Daily rollback verification failed: {key}")
    if saved:
        remove(client, saved.path)


def resolve(client, key, run_id, *, approval=None):
    # Re-read both objects after ambiguous failures, including a lost DELETE response.
    for retry in range(4):
        try:
            resolve_once(client, key, run_id, approval)
            return
        except Exception:
            if retry == 3:
                raise
            print(f"::warning::Retry {retry + 1}/3 for Daily latest {key}")
            time.sleep(2 ** retry)
