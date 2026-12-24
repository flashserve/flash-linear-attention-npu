"""Durable undo records for the serialized Daily latest publisher."""
from dataclasses import dataclass
import hashlib
import re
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


def copy_verified(client, source, target, identity):
    from obs import CopyObjectHeader
    headers = CopyObjectHeader(if_match=identity.etag)
    bucket = obs.DEFAULT_BUCKET
    require_ok(client.copyObject(bucket, source, bucket, target, headers=headers), target)
    if stat_object(client, target) != identity:
        raise RuntimeError(f"OBS copy verification failed: {target}")


# LIST exposes the object name, size and ETag even on runners without HEAD permission.
# Record the intended replacement before PUT so a lost runner report is recoverable.
_MARKER = b"new"
_EMPTY = obs.RemoteObject(len(_MARKER), hashlib.md5(_MARKER, usedforsecurity=False).hexdigest())
_RECORD = re.compile(r"(\d+-\d+)\.(\d+)\.([0-9a-f]{32})\.(?:new|(\d+)\.([0-9a-f]{32}))\.bak")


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


def pending(client, key, run_id):
    prefix = record_prefix(key)
    records = listing(client, prefix)
    if not records:
        return None
    if len(records) != 1:
        raise RuntimeError(f"Conflicting Daily backups for {key}")
    path, saved = next(iter(records.items()))
    match = _RECORD.fullmatch(path.removeprefix(prefix))
    if not match or attempt(match[1]) > attempt(run_id):
        raise RuntimeError(f"Invalid or newer Daily backup: {path}")
    candidate = obs.RemoteObject(int(match[2]), match[3])
    previous = obs.RemoteObject(int(match[4]), match[5]) if match[4] else None
    if saved != (previous or _EMPTY):
        raise RuntimeError(f"Damaged Daily backup: {path}")
    return Pending(path, candidate, previous)


def prepare(client, key, identity, run_id):
    """Return False for a previously verified wheel that can be reused."""
    attempt(run_id)
    # A retry can have the same filename and different bytes. Always recover the
    # last good content before deciding whether this build needs its own backup.
    resolve(client, key, run_id, passed=False)
    previous = stat_object(client, key)
    if previous == identity:
        return False
    old = f"{previous.size}.{previous.etag}" if previous else "new"
    name = f"{run_id}.{identity.size}.{identity.etag}.{old}.bak"
    if not _RECORD.fullmatch(name):
        raise ValueError(f"Unsupported Daily object identity: {key}")
    path = record_prefix(key) + name
    if previous:
        copy_verified(client, key, path, previous)
    else:
        require_ok(client.putContent(obs.DEFAULT_BUCKET, path, _MARKER), path)
    if pending(client, key, run_id) != Pending(path, identity, previous) or stat_object(client, key) != previous:
        raise RuntimeError(f"Daily backup or previous object changed: {key}")
    return True


def resolve_once(client, key, run_id, passed):
    saved = pending(client, key, run_id)
    if not saved:
        return
    current = stat_object(client, key)
    if passed:
        if current != saved.candidate:
            raise RuntimeError(f"Daily candidate changed: {key}")
    elif current != saved.previous:
        if current is not None and current != saved.candidate:
            raise RuntimeError(f"Refusing to replace unrelated content: {key}")
        if saved.previous:
            copy_verified(client, saved.path, key, saved.previous)
        else:
            remove(client, key)
        if stat_object(client, key) != saved.previous:
            raise RuntimeError(f"Daily rollback verification failed: {key}")
    remove(client, saved.path)


def resolve(client, key, run_id, *, passed):
    # Re-read both objects after ambiguous failures, including a lost DELETE response.
    for retry in range(4):
        try:
            resolve_once(client, key, run_id, passed)
            return
        except Exception:
            if retry == 3:
                raise
            print(f"::warning::Retry {retry + 1}/3 for Daily latest {key}")
            time.sleep(2 ** retry)
