"""Minimal MCP client for the Google Colab API MCP server.

Lets us offload heavy jobs (full-size real-dataset validation) to a Colab Pro
runtime: create/locate a runtime, run Python via execute_code, and move files
via the runtime's connectionInfo proxy.

Auth: access token from `gcloud auth print-access-token` (user must have run
`gcloud auth login` once). Tokens live ~1h; a fresh one is fetched on demand.

Usage (from repo root):
    from benchmark.real_data.colab_mcp import ColabMCP
    mcp = ColabMCP()
    mcp.initialize()
    specs = mcp.call("list_runtime_specs", {})
    rt = mcp.call("create_runtime", {...})
    out = mcp.call("execute_code", {"session": sess, "code": "print(1+1)", "executionId": str(uuid4())})
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.parse
import urllib.request
from typing import Any

ENDPOINT = "https://colaboratory.googleapis.com/mcp"
PROTOCOL_VERSION = "2025-06-18"
QUOTA_PROJECT = os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT", "agentharn")
_TOKEN_CACHE: dict[str, Any] = {"token": None, "fetched": 0.0}


def _gcloud_command() -> list[str]:
    """Locate gcloud across Windows install modes and PATH."""
    candidates = [
        ["gcloud"],
        [r"C:\Users\hp\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"],
        [r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"],
    ]
    for cmd in candidates:
        try:
            probe = subprocess.run(
                [*cmd, "--version"], capture_output=True, text=True,
                shell=(len(cmd) == 1), timeout=60,
            )
            if probe.returncode == 0:
                return cmd
        except (OSError, subprocess.TimeoutExpired):
            continue
    raise RuntimeError("gcloud CLI not found on PATH or known install locations")


_GLAZY: list[str] | None = None


_ADC_FILE = os.path.join(
    os.environ.get("APPDATA", os.path.expanduser("~/.config")), "gcloud",
    "application_default_credentials.json",
)


def _adc_access_token() -> str | None:
    """Refresh an access token from gcloud ADC (application-default) credentials.

    ADC login with --scopes=...colaboratory produces a refresh token we can
    mint scoped access tokens from directly (pure stdlib).
    """
    if not os.path.exists(_ADC_FILE):
        return None
    with open(_ADC_FILE, "r", encoding="utf-8") as f:
        creds = json.load(f)
    if creds.get("type") != "authorized_user":
        return None
    body = urllib.parse.urlencode(
        {
            "client_id": creds["client_id"],
            "client_secret": creds["client_secret"],
            "refresh_token": creds["refresh_token"],
            "grant_type": "refresh_token",
        }
    ).encode()
    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token", data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        tok = json.load(resp)
    return tok.get("access_token")


def get_access_token(max_age_seconds: float = 3000.0) -> str:
    """Return an access token: ADC refresh first, gcloud CLI fallback. Cached ~50 min."""
    now = time.time()
    if _TOKEN_CACHE["token"] and now - _TOKEN_CACHE["fetched"] < max_age_seconds:
        return _TOKEN_CACHE["token"]
    token = None
    try:
        token = _adc_access_token()
        if token:
            _TOKEN_CACHE["source"] = "adc"
    except Exception:  # noqa: BLE001 — fall through to gcloud
        token = None
    if not token:
        global _GLAZY
        if _GLAZY is None:
            _GLAZY = _gcloud_command()
        out = subprocess.run(
            [*_GLAZY, "auth", "print-access-token"],
            capture_output=True, text=True, shell=(len(_GLAZY) == 1), timeout=60,
        )
        token = (out.stdout or "").strip()
        if not token:
            raise RuntimeError(f"gcloud token fetch failed: {(out.stderr or '').strip()}")
        _TOKEN_CACHE["source"] = "gcloud"
    _TOKEN_CACHE["token"] = token
    _TOKEN_CACHE["fetched"] = now
    return token


class ColabMCP:
    """Tiny Streamable-HTTP MCP client for colaboratory.googleapis.com."""

    def __init__(self, endpoint: str = ENDPOINT) -> None:
        self.endpoint = endpoint
        self.session_id: str | None = None
        self._id = 0

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {get_access_token()}",
            "X-Goog-User-Project": QUOTA_PROJECT,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=660) as resp:
            ctype = resp.headers.get("Content-Type", "")
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            raw = resp.read().decode("utf-8", errors="replace")
        if "text/event-stream" in ctype:
            # parse SSE: last data: line holding JSON
            data_lines = [
                line[len("data:"):].strip()
                for line in raw.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                return {}
            return json.loads(data_lines[-1])
        return json.loads(raw) if raw.strip() else {}

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            body["params"] = params
        result = self._post(body)
        if result.get("error"):
            raise RuntimeError(f"MCP {method} error: {result['error']}")
        return result.get("result", result)

    def notify_initialized(self) -> None:
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def initialize(self) -> dict[str, Any]:
        res = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "agentml-studio", "version": "1.0"},
            },
        )
        server_ver = (res.get("protocolVersion") or PROTOCOL_VERSION)
        if server_ver != PROTOCOL_VERSION:
            # retry once with the server's version
            self.session_id = None
            res = self._request(
                "initialize",
                {
                    "protocolVersion": server_ver,
                    "capabilities": {},
                    "clientInfo": {"name": "agentml-studio", "version": "1.0"},
                },
            )
        self.notify_initialized()
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        return self._request("tools/list", {}).get("tools", [])

    def call(self, tool: str, args: dict[str, Any] | None = None) -> Any:
        res = self._request("tools/call", {"name": tool, "arguments": args or {}})
        if res.get("isError"):
            raise RuntimeError(f"tool {tool} returned error: {json.dumps(res)[:500]}")
        content = res.get("content", [])
        texts = [c.get("text", "") for c in content if c.get("type") == "text"]
        joined = "\n".join(t for t in texts if t)
        if not joined:
            return res
        try:
            return json.loads(joined)
        except (json.JSONDecodeError, ValueError):
            return joined

    def execute_code(self, session: str, code: str, max_wait_minutes: float = 60.0) -> Any:
        """execute_code with the documented DEADLINE_EXCEEDED re-attach pattern.

        Identical call (same session + executionId) re-attaches to a still-running
        execution instead of re-running it.
        """
        import uuid as _uuid

        args = {"session": session, "code": code, "executionId": str(_uuid.uuid4())}
        deadline = time.time() + max_wait_minutes * 60
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                return self.call("execute_code", args)
            except Exception as e:  # noqa: BLE001 — re-attach on timeouts
                msg = str(e)
                last_err = e
                if any(
                    k in msg
                    for k in ("DEADLINE_EXCEEDED", "timed out", "timeout", "504", "502", "503", "UNAVAILABLE")
                ):
                    time.sleep(15)
                    continue
                raise
        raise RuntimeError(f"execute_code did not finish in {max_wait_minutes} min: {last_err}")


class ColabFiles:
    """File transfer to/from a runtime via connectionInfo (no token bytes in context)."""

    def __init__(self, connection_info: dict[str, Any]) -> None:
        self.url: str = connection_info["url"].rstrip("/")
        self.token: str = connection_info["token"]

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {"X-Colab-Runtime-Proxy-Token": self.token}
        if extra:
            h.update(extra)
        return h

    def upload_text(self, path: str, content: str) -> None:
        body = json.dumps({"type": "file", "format": "text", "content": content}).encode()
        req = urllib.request.Request(
            f"{self.url}/api/contents/{path.lstrip('/')}",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            resp.read()

    def upload_bytes(self, path: str, data: bytes, chunk_mb: int = 40) -> None:
        """Upload binary in <50MB chunks to the same path."""
        limit = chunk_mb * 1024 * 1024
        chunks = [data[i : i + limit] for i in range(0, len(data), limit)] or [b""]
        import base64

        for idx, chunk in enumerate(chunks, start=1):
            body = json.dumps(
                {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(chunk).decode(),
                    "chunk": idx if len(chunks) > 1 else -1,
                }
            ).encode()
            req = urllib.request.Request(
                f"{self.url}/api/contents/{path.lstrip('/')}",
                data=body,
                headers=self._headers({"Content-Type": "application/json"}),
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                resp.read()

    def download(self, path: str, local_path: str) -> str:
        quoted = urllib.parse.quote(path.lstrip("/"), safe="/")
        req = urllib.request.Request(
            f"{self.url}/files/{quoted}", headers=self._headers()
        )
        with urllib.request.urlopen(req, timeout=600) as resp, open(local_path, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        return local_path


def zip_repo(local_zip: str, exclude_dirs: tuple[str, ...] = (
    "benchmark/real_data", ".pytest_cache", "__pycache__", ".git",
)) -> str:
    """Zip the harness repo (pure-Python parts) for upload to a runtime.

    benchmark/real_data top-level .py/.json files ARE included (the Colab job
    needs runner.py + the validation JSONs); only the heavy per-domain download
    subfolders are excluded.
    """
    import re
    import zipfile

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    deep_real_data = re.compile(r"^benchmark/real_data/.+/.+")
    with zipfile.ZipFile(local_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(root):
            rel = os.path.relpath(dirpath, root).replace("\\", "/")
            if rel == "benchmark/real_data":
                # keep top-level files, prune heavy subfolders
                dirnames[:] = []
            elif any(rel == ex or rel.startswith(ex + "/") for ex in exclude_dirs):
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in (".pytest_cache", "__pycache__", ".git")]
            for fn in filenames:
                full_rel = os.path.relpath(os.path.join(dirpath, fn), root).replace("\\", "/")
                if deep_real_data.match(full_rel):
                    continue
                if fn.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, fn)
                zf.write(full, full_rel)
    return local_zip


if __name__ == "__main__":
    mcp = ColabMCP()
    info = mcp.initialize()
    print("initialized:", json.dumps(info)[:200])
    names = [t.get("name") for t in mcp.list_tools()]
    print("tools:", names)
