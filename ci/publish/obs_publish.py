"""OBS client and object inventory for the shared publisher."""
import logging
from dataclasses import dataclass

DEFAULT_BUCKET = "ascend-artifcat-packages"
DEFAULT_ENDPOINT = "https://obs.cn-north-4.myhuaweicloud.com"
PREFIX_ROOT = "pypi/packages/ascend/repos/pypi"
NIGHTLY_PREFIX = f"{PREFIX_ROOT}/nightly"
MULTIPART_THRESHOLD = 4 * 1024**3
PAGE_SIZE = 1000


@dataclass(frozen=True)
class RemoteObject:
    size: int
    etag: str = ""


def resp_status(resp) -> tuple[int, str]:
    """OBS SDK 多数错误返回带 status 的 resp，少数直接抛异常（由调用方兜住）。"""
    if resp is None:
        return -1, "no response object"
    status = int(getattr(resp, "status", -1))
    msg = getattr(resp, "errorMessage", None) or getattr(resp, "reason", "") or ""
    code = getattr(resp, "errorCode", None)
    if code:
        msg = f"{code}: {msg}"
    return status, str(msg)


def is_ok(status: int) -> bool:
    """只有 2xx 算成功；SDK 的 -1 表示本地异常（DNS/TLS/超时），绝不能当成功。"""
    return 200 <= status < 300


def quiet_obs_logger() -> None:
    """抑制 SDK 的 'OBS_LOGGER'（默认把完整 traceback 打到 stderr，干扰输出）。"""
    lg = logging.getLogger("OBS_LOGGER")
    lg.propagate = False
    lg.handlers.clear()
    lg.addHandler(logging.NullHandler())
    lg.setLevel(logging.CRITICAL)


def build_client(endpoint, ak, sk, **options):
    from obs import ObsClient

    quiet_obs_logger()
    client = ObsClient(access_key_id=ak, secret_access_key=sk, server=endpoint, timeout=30, **options)
    quiet_obs_logger()
    return client


def list_all(client, bucket: str, prefix: str, page_size: int = PAGE_SIZE,
             max_total: int = 200000) -> tuple[int, str, dict[str, RemoteObject]]:
    """Read object sizes and ETags from the same paginated listing."""
    found: dict[str, RemoteObject] = {}
    marker = None
    while True:
        try:
            resp = client.listObjects(bucket, prefix=prefix, max_keys=page_size, marker=marker)
            status, msg = resp_status(resp)
        except Exception as exc:
            return -1, f"{type(exc).__name__}: {exc}", found
        if not is_ok(status):
            return status, msg, found

        body = getattr(resp, "body", None)
        contents = list(getattr(body, "contents", None) or [])
        for obj in contents:
            key = getattr(obj, "key", "")
            if key:
                etag = (getattr(obj, "etag", None) or "").strip('"').lower()
                found[key] = RemoteObject(int(getattr(obj, "size", 0) or 0), etag)

        truncated = getattr(body, "isTruncated", None)
        if isinstance(truncated, str):
            truncated = truncated.lower() == "true"
        next_marker = getattr(body, "nextMarker", None)
        if not truncated:
            return 200, "", found
        if not contents or len(found) >= max_total:
            raise RuntimeError("Incomplete OBS listing")
        previous = marker
        marker = next_marker or getattr(contents[-1], "key", None)
        if not marker or marker == previous:
            raise RuntimeError("Invalid OBS pagination marker")
