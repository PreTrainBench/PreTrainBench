"""Minimal HTTP client for the cluster API (standard library only)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator


class ClusterError(RuntimeError):
    """A request was rejected by the cluster (the message says why)."""


class _Client:
    def __init__(self) -> None:
        self.base = os.environ.get("CLUSTER_API_URL", "").rstrip("/")
        self.token = os.environ.get("CLUSTER_TOKEN", "")
        if not self.base or not self.token:
            raise ClusterError("CLUSTER_API_URL and CLUSTER_TOKEN must be set")

    def _request(self, method: str, path: str, body: Any = None, query: dict | None = None, timeout: float = 90):
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        return urllib.request.urlopen(req, timeout=timeout)

    def call(self, method: str, path: str, body: Any = None, query: dict | None = None,
             timeout: float = 90, retries: int = 4) -> Any:
        """JSON request with retries on connection problems and server errors. Every
        request that changes state carries an idempotency key, so retrying is safe."""
        delay = 1.0
        for attempt in range(retries + 1):
            try:
                with self._request(method, path, body, query, timeout) as resp:
                    return json.loads(resp.read() or b"null")
            except urllib.error.HTTPError as e:
                message = _error_message(e)
                if e.code < 500 or attempt == retries:
                    raise ClusterError(message) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == retries:
                    raise ClusterError(f"cannot reach the cluster API: {e}") from None
            time.sleep(delay)
            delay = min(delay * 2, 15)

    def stream(self, method: str, path: str, body: Any, timeout: float) -> Iterator[dict]:
        try:
            resp = self._request(method, path, body, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise ClusterError(_error_message(e)) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ClusterError(f"cannot reach the cluster API: {e}") from None
        with resp:
            for line in resp:
                line = line.strip()
                if line:
                    yield json.loads(line)


def _error_message(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read()).get("error") or f"HTTP {e.code}"
    except Exception:  # noqa: BLE001
        return f"HTTP {e.code}"


_client: _Client | None = None


def client() -> _Client:
    global _client
    if _client is None:
        _client = _Client()
    return _client


def sync_workspace() -> None:
    """Commit local writes to the shared volume so a job started now sees them. Only `sync` on
    the mount path does this here (os.sync() does not); without it, a file written in the
    last few seconds is often missing or outdated in the new job."""
    try:
        subprocess.run(["sync", "/workspace"], capture_output=True, timeout=600)
    except Exception:  # noqa: BLE001 - the job is still started; background commits follow within seconds
        pass
