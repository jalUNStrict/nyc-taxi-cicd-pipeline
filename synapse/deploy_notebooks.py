"""Deploy and verify Synapse notebooks via Azure Synapse Data Plane REST API (2020-12-01).

Converts local Jupyter `.ipynb` notebooks into official Synapse `NotebookResource`
payloads while preserving cells, Spark code, parameters, cell tags, kernel/Synapse
metadata, Big Data Pool reference, and session properties.

Uses Python standard library only so it runs directly on GitHub Actions runners after
`azure/login` without requiring extra dependency installation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.deploy_common import is_transient_error, parse_retry_after, write_module_status  # noqa: E402

SYNAPSE_DIR = Path(__file__).resolve().parent
SYNAPSE_API_VERSION = "2020-12-01"
SYNAPSE_RESOURCE_URI = "https://dev.azuresynapse.net"
DEFAULT_WORKSPACE_NAME = os.getenv("SYNAPSE_WORKSPACE", "syn-nyctaxi-ea")
DEFAULT_SPARK_POOL = os.getenv("SYNAPSE_SPARK_POOL", "sparknyctaxi")

REQUIRED_NOTEBOOK_NAMES = (
    "NB_NYCTAXI_BRONZE_GATE",
    "NB_NYCTAXI_SILVER",
    "NB_NYCTAXI_GOLD",
    "NB_NYCTAXI_COMMIT_CURSOR",
)

DEFAULT_SESSION_PROPERTIES: dict[str, Any] = {
    "driverMemory": "28g",
    "driverCores": 4,
    "executorMemory": "28g",
    "executorCores": 4,
    "numExecutors": 2,
}


@dataclass
class HttpResponse:
    status_code: int
    headers: dict[str, str]
    text: str

    def json(self) -> Any:
        return json.loads(self.text) if self.text.strip() else {}


def _http_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: int = 60,
) -> HttpResponse:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    req = urllib.request.Request(url=url, data=data, method=method.upper())
    for key, val in (headers or {}).items():
        req.add_header(key, val)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            body_text = resp.read().decode("utf-8", errors="replace")
            return HttpResponse(status_code=resp.status, headers=resp_headers, text=body_text)
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body_text = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return HttpResponse(status_code=exc.code, headers=resp_headers, text=body_text)


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 60) -> HttpResponse:
    return _http_request("GET", url, headers=headers, timeout=timeout)


def _http_put(
    url: str,
    headers: dict[str, str] | None = None,
    json: dict[str, Any] | None = None,
    timeout: int = 60,
) -> HttpResponse:
    return _http_request("PUT", url, headers=headers, json_body=json, timeout=timeout)


def _normalize_source_text(source: str | list[str] | None) -> str:
    if source is None:
        return ""
    if isinstance(source, list):
        text = "".join(str(line) for line in source)
    else:
        text = str(source)
    return text.replace("\r\n", "\n").rstrip("\n")


def _extract_description(nb: dict[str, Any], notebook_name: str) -> str:
    props = nb.get("properties") if isinstance(nb.get("properties"), dict) else {}
    if props.get("description"):
        return str(props["description"])
    for cell in nb.get("cells") or []:
        if cell.get("cell_type") == "markdown":
            lines = [
                ln.strip("# ").strip()
                for ln in _normalize_source_text(cell.get("source")).splitlines()
                if ln.strip()
            ]
            if lines:
                return " - ".join(lines[:2])[:240]
    return f"NYC Taxi Synapse notebook {notebook_name}"


def _convert_cell(raw_cell: dict[str, Any], notebook_name: str, index: int) -> dict[str, Any]:
    cell_type = raw_cell.get("cell_type")
    if cell_type not in ("code", "markdown", "raw"):
        raise ValueError(f"{notebook_name}: cell[{index}] has unsupported cell_type={cell_type!r}")

    source = raw_cell.get("source", [])
    if isinstance(source, str):
        source_lines = source.replace("\r\n", "\n").splitlines(keepends=True)
    elif isinstance(source, list):
        source_lines = [str(line).replace("\r\n", "\n") for line in source]
    else:
        raise ValueError(f"{notebook_name}: cell[{index}] has invalid source type {type(source).__name__}")

    if cell_type == "code":
        compile(_normalize_source_text(source_lines), f"{notebook_name}.ipynb#cell-{index}", "exec")

    converted: dict[str, Any] = {
        "cell_type": cell_type,
        "metadata": copy.deepcopy(raw_cell.get("metadata") or {}),
        "source": source_lines,
    }
    if "attachments" in raw_cell:
        converted["attachments"] = copy.deepcopy(raw_cell["attachments"])
    if cell_type == "code":
        converted["execution_count"] = raw_cell.get("execution_count")
        converted["outputs"] = copy.deepcopy(raw_cell.get("outputs") or [])
    return converted


def ipynb_to_synapse_notebook_resource(
    nb_path: Path,
    spark_pool: str = DEFAULT_SPARK_POOL,
    session_properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a local Jupyter `.ipynb` file into a Synapse `NotebookResource` payload."""
    if not nb_path.exists():
        raise FileNotFoundError(f"Synapse notebook file not found: {nb_path}")
    notebook_name = nb_path.stem
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"{nb_path}: notebook must contain a non-empty 'cells' list.")

    raw_meta = copy.deepcopy(nb.get("metadata") or {})
    meta_session = raw_meta.get("synapse_session_properties") or raw_meta.get("sessionProperties")
    effective_session = copy.deepcopy(
        session_properties
        or (meta_session if isinstance(meta_session, dict) else None)
        or DEFAULT_SESSION_PROPERTIES
    )
    existing_pool = raw_meta.get("bigDataPool")
    if isinstance(existing_pool, dict) and existing_pool.get("referenceName"):
        pool_ref = copy.deepcopy(existing_pool)
    else:
        pool_ref = {"referenceName": spark_pool, "type": "BigDataPoolReference"}

    converted_cells = [_convert_cell(cell, notebook_name, idx) for idx, cell in enumerate(cells)]
    return {
        "name": notebook_name,
        "properties": {
            "description": _extract_description(nb, notebook_name),
            "nbformat": int(nb.get("nbformat", 4)),
            "nbformat_minor": int(nb.get("nbformat_minor", 4)),
            "bigDataPool": pool_ref,
            "sessionProperties": effective_session,
            "metadata": raw_meta,
            "cells": converted_cells,
        },
    }


def normalize_notebook_cells(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize cells from local `.ipynb` or Synapse `NotebookResource` for comparison."""
    normalized: list[dict[str, Any]] = []
    for cell in cells:
        meta = cell.get("metadata") if isinstance(cell.get("metadata"), dict) else {}
        tags = sorted(str(t) for t in (meta.get("tags") or []))
        normalized.append(
            {
                "cell_type": cell.get("cell_type"),
                "tags": tags,
                "source": _normalize_source_text(cell.get("source")),
            }
        )
    return normalized


def acquire_synapse_bearer_token() -> str:
    """Acquire an Entra ID bearer token for Synapse Data Plane via Azure CLI without printing it."""
    raw_cmd = os.getenv("AZ_CLI_BIN", "az")
    az_cmd = shutil.which(raw_cmd) or raw_cmd
    proc = subprocess.run(
        [
            az_cmd,
            "account",
            "get-access-token",
            "--resource",
            SYNAPSE_RESOURCE_URI,
            "--query",
            "accessToken",
            "-o",
            "tsv",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            "Failed to acquire Synapse Data Plane access token via Azure CLI "
            f"(exit={proc.returncode}): {proc.stderr.strip()[:300]}"
        )
    return proc.stdout.strip()


def _get_header_ci(headers: dict[str, str], key: str) -> str | None:
    target = key.lower()
    for k, v in (headers or {}).items():
        if k.lower() == target:
            return v
    return None


def _sanitize_error_detail(raw_text: str, max_len: int = 240) -> str:
    """Extract compact sanitized error text without leaking bearer tokens or secrets."""
    text = (raw_text or "").strip()
    if not text:
        return "empty response body"
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                text = str(err_obj["message"])
            elif parsed.get("message"):
                text = str(parsed["message"])
            elif parsed.get("Message"):
                text = str(parsed["Message"])
    except json.JSONDecodeError:
        pass
    text = re.sub(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", "Bearer [REDACTED]", text, flags=re.IGNORECASE)
    text = " ".join(text.split())
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def format_synapse_http_error(operation: str, resp: HttpResponse) -> str:
    """Build actionable, secret-safe Synapse Data Plane HTTP diagnostic message."""
    status = int(resp.status_code)
    headers = resp.headers or {}

    if status == 401:
        hint = (
            "HTTP 401 Unauthorized: token Microsoft Entra tidak valid/kedaluwarsa atau audience "
            f"bukan '{SYNAPSE_RESOURCE_URI}'."
        )
    elif status == 403:
        hint = (
            "HTTP 403 Forbidden: periksa peran Synapse RBAC (mis. Synapse Artifact Publisher / "
            "Artifact User), scope workspace, dan izin akses."
        )
    elif status == 404:
        hint = "HTTP 404 Not Found: endpoint workspace Synapse atau notebook resource tidak ditemukan."
    elif status == 409:
        hint = (
            "HTTP 409 Conflict: terjadi konflik pembaruan atau operasi concurrent sedang berjalan "
            "di workspace Synapse."
        )
    elif status == 429:
        retry_after = _get_header_ci(headers, "Retry-After")
        retry_note = f" Retry-After={retry_after}s." if retry_after else ""
        hint = f"HTTP 429 Too Many Requests: throttling dari Azure Synapse API.{retry_note}"
    elif 500 <= status < 600:
        hint = f"HTTP {status} Server Error: layanan Azure Synapse sedang mengalami gangguan internal."
    else:
        hint = f"HTTP {status}: permintaan ke Azure Synapse gagal."

    req_id = (
        _get_header_ci(headers, "x-ms-request-id")
        or _get_header_ci(headers, "x-ms-correlation-request-id")
        or _get_header_ci(headers, "request-id")
        or _get_header_ci(headers, "x-ms-client-request-id")
    )
    req_part = f" request_id={req_id};" if req_id else ""
    detail = _sanitize_error_detail(resp.text)
    return f"{operation} failed -> {hint}{req_part} detail={detail}"


def _poll_synapse_lro(
    operation_url: str,
    headers: dict[str, str],
    http_get: Callable[..., Any],
    timeout_seconds: int = 180,
    poll_interval_seconds: float = 2.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        resp = http_get(operation_url, headers=headers, timeout=30)
        if resp.status_code >= 400:
            raise RuntimeError(format_synapse_http_error("Synapse LRO status check", resp))
        body = resp.json() if resp.text.strip() else {}
        status = str(body.get("status") or body.get("state") or "").strip().lower()
        if status in {"failed", "canceled", "cancelled"}:
            raise RuntimeError(f"Synapse notebook operation {status}: {_sanitize_error_detail(resp.text)}")
        if resp.status_code == 200 and (not status or status in {"succeeded", "complete", "completed"}):
            return
        if resp.status_code != 202 and status in {"succeeded", "complete", "completed"}:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Synapse notebook operation: {operation_url}")
        retry_after_raw = _get_header_ci(resp.headers, "Retry-After")
        delay = poll_interval_seconds
        if retry_after_raw and retry_after_raw.isdigit():
            delay = min(max(poll_interval_seconds, float(retry_after_raw)), 5.0)
        time.sleep(delay)


def _call_with_retry(
    op: Callable[[], HttpResponse],
    *,
    max_attempts: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 20.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> HttpResponse:
    """Retry HTTP 429/5xx or transient network exceptions; fail immediately on 400/401/403/404."""
    last_resp: HttpResponse | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = op()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt >= max_attempts or not is_transient_error(message=str(exc)):
                raise
            sleep_fn(min(base_delay * (2 ** (attempt - 1)), max_delay))
            continue

        if resp.status_code < 400:
            return resp
        last_resp = resp
        if attempt >= max_attempts or not is_transient_error(status_code=resp.status_code, message=resp.text):
            return resp
        retry_after_raw = _get_header_ci(resp.headers, "Retry-After")
        delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
        if retry_after_raw and retry_after_raw.isdigit():
            delay = min(max(delay, float(retry_after_raw)), 30.0)
        else:
            delay = max(delay, parse_retry_after(resp.text))
        sleep_fn(delay)

    assert last_resp is not None
    return last_resp


def _notebooks_match(local_payload: dict[str, Any], remote_doc: dict[str, Any], spark_pool: str) -> bool:
    remote_props = remote_doc.get("properties") or {}
    remote_cells = remote_props.get("cells") or []
    if not remote_cells:
        return False
    if (remote_props.get("bigDataPool") or {}).get("referenceName") != spark_pool:
        return False
    local_props = local_payload["properties"]
    if (remote_props.get("sessionProperties") or {}) != (local_props.get("sessionProperties") or {}):
        return False
    return normalize_notebook_cells(remote_cells) == normalize_notebook_cells(local_props["cells"])


def deploy_notebooks(
    workspace_name: str = DEFAULT_WORKSPACE_NAME,
    spark_pool: str = DEFAULT_SPARK_POOL,
    notebook_dir: Path = SYNAPSE_DIR,
    notebook_names: Iterable[str] = REQUIRED_NOTEBOOK_NAMES,
    token_provider: Callable[[], str] = acquire_synapse_bearer_token,
    http_put: Callable[..., Any] = _http_put,
    http_get: Callable[..., Any] = _http_get,
    only_if_changed: bool = False,
    force: bool = False,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Deploy required Synapse notebooks via Create or Update REST API (idempotent when only_if_changed=True)."""
    token = token_provider()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    base_url = f"https://{workspace_name}.dev.azuresynapse.net"
    names = list(notebook_names)

    remote_index: set[str] = set()
    if only_if_changed and not force:
        list_resp = _call_with_retry(
            lambda: http_get(f"{base_url}/notebooks?api-version={SYNAPSE_API_VERSION}", headers=headers, timeout=60),
            max_attempts=max_attempts,
            sleep_fn=sleep_fn,
        )
        if list_resp.status_code != 200:
            raise RuntimeError(format_synapse_http_error(f"List Synapse notebooks in '{workspace_name}'", list_resp))
        remote_index = {str(item.get("name")) for item in (list_resp.json().get("value") or [])}

    results: list[dict[str, Any]] = []
    for name in names:
        payload = ipynb_to_synapse_notebook_resource(
            notebook_dir / f"{name}.ipynb",
            spark_pool=spark_pool,
        )
        if only_if_changed and not force and name in remote_index:
            get_resp = _call_with_retry(
                lambda n=name: http_get(
                    f"{base_url}/notebooks/{n}?api-version={SYNAPSE_API_VERSION}",
                    headers={"Authorization": headers["Authorization"]},
                    timeout=60,
                ),
                max_attempts=max_attempts,
                sleep_fn=sleep_fn,
            )
            if get_resp.status_code == 200 and _notebooks_match(payload, get_resp.json(), spark_pool):
                remote_doc = get_resp.json()
                results.append(
                    {
                        "name": name,
                        "action": "unchanged",
                        "status_code": 200,
                        "etag": remote_doc.get("etag"),
                        "spark_pool": spark_pool,
                        "cell_count": len(payload["properties"]["cells"]),
                    }
                )
                continue

        url = f"{base_url}/notebooks/{name}?api-version={SYNAPSE_API_VERSION}"
        resp = _call_with_retry(
            lambda u=url, p=payload: http_put(u, headers=headers, json=p, timeout=60),
            max_attempts=max_attempts,
            sleep_fn=sleep_fn,
        )
        if resp.status_code not in (200, 201, 202):
            raise RuntimeError(format_synapse_http_error(f"Deploy Synapse notebook '{name}'", resp))
        op_url = (
            _get_header_ci(resp.headers, "Operation-Location")
            or _get_header_ci(resp.headers, "Azure-AsyncOperation")
            or _get_header_ci(resp.headers, "Location")
        )
        if resp.status_code == 202 and op_url:
            _poll_synapse_lro(op_url, headers={"Authorization": headers["Authorization"]}, http_get=http_get)
        results.append(
            {
                "name": name,
                "action": "deployed",
                "status_code": resp.status_code,
                "spark_pool": payload["properties"]["bigDataPool"]["referenceName"],
                "cell_count": len(payload["properties"]["cells"]),
            }
        )
    return results


def verify_deployed_notebooks(
    workspace_name: str = DEFAULT_WORKSPACE_NAME,
    spark_pool: str = DEFAULT_SPARK_POOL,
    notebook_dir: Path = SYNAPSE_DIR,
    notebook_names: Iterable[str] = REQUIRED_NOTEBOOK_NAMES,
    token_provider: Callable[[], str] = acquire_synapse_bearer_token,
    http_get: Callable[..., Any] = _http_get,
) -> list[dict[str, Any]]:
    """Verify live Synapse notebooks exist, are non-empty, reference Spark pool, and match repo."""
    token = token_provider()
    headers = {"Authorization": f"Bearer {token}"}
    base_url = f"https://{workspace_name}.dev.azuresynapse.net"

    list_resp = _call_with_retry(
        lambda: http_get(f"{base_url}/notebooks?api-version={SYNAPSE_API_VERSION}", headers=headers, timeout=60)
    )
    if list_resp.status_code != 200:
        raise RuntimeError(format_synapse_http_error(f"List Synapse notebooks in '{workspace_name}'", list_resp))
    remote_names = {item.get("name") for item in (list_resp.json().get("value") or [])}
    missing = [name for name in notebook_names if name not in remote_names]
    if missing:
        raise RuntimeError(f"Missing deployed Synapse notebooks in workspace '{workspace_name}': {missing}")

    verified: list[dict[str, Any]] = []
    for name in notebook_names:
        local_payload = ipynb_to_synapse_notebook_resource(notebook_dir / f"{name}.ipynb", spark_pool=spark_pool)
        get_resp = _call_with_retry(
            lambda n=name: http_get(
                f"{base_url}/notebooks/{n}?api-version={SYNAPSE_API_VERSION}",
                headers=headers,
                timeout=60,
            )
        )
        if get_resp.status_code != 200:
            raise RuntimeError(format_synapse_http_error(f"Fetch Synapse notebook '{name}'", get_resp))
        remote_doc = get_resp.json()
        remote_props = remote_doc.get("properties") or {}
        remote_cells = remote_props.get("cells") or []
        if not remote_cells:
            raise RuntimeError(f"Remote Synapse notebook '{name}' has empty cells.")

        remote_pool = (remote_props.get("bigDataPool") or {}).get("referenceName")
        if remote_pool != spark_pool:
            raise RuntimeError(
                f"Remote Synapse notebook '{name}' bigDataPool mismatch: expected '{spark_pool}', got {remote_pool!r}"
            )

        local_norm = normalize_notebook_cells(local_payload["properties"]["cells"])
        remote_norm = normalize_notebook_cells(remote_cells)
        if remote_norm != local_norm:
            raise RuntimeError(f"Remote Synapse notebook '{name}' cell content/tags differ from repository.")

        verified.append(
            {
                "name": name,
                "spark_pool": remote_pool,
                "etag": remote_doc.get("etag"),
                "cell_count": len(remote_cells),
                "verified": True,
            }
        )
    return verified


def dry_run_notebooks(
    spark_pool: str = DEFAULT_SPARK_POOL,
    notebook_dir: Path = SYNAPSE_DIR,
    notebook_names: Iterable[str] = REQUIRED_NOTEBOOK_NAMES,
    output_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert and validate all 4 Synapse NotebookResource payloads locally without Azure calls."""
    summaries: list[dict[str, Any]] = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    for name in notebook_names:
        payload = ipynb_to_synapse_notebook_resource(notebook_dir / f"{name}.ipynb", spark_pool=spark_pool)
        if output_dir is not None:
            (output_dir / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summaries.append(
            {
                "name": name,
                "spark_pool": payload["properties"]["bigDataPool"]["referenceName"],
                "cell_count": len(payload["properties"]["cells"]),
                "nbformat": f"{payload['properties']['nbformat']}.{payload['properties']['nbformat_minor']}",
            }
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy or verify Synapse notebooks from local .ipynb sources.")
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE_NAME, help="Synapse workspace name.")
    parser.add_argument("--spark-pool", default=DEFAULT_SPARK_POOL, help="Target Synapse Spark pool name.")
    parser.add_argument("--notebook-dir", type=Path, default=SYNAPSE_DIR, help="Directory holding .ipynb files.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate payloads locally without calling Azure.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional dir to write dry-run JSON payloads.")
    parser.add_argument("--deploy", action="store_true", help="Deploy notebooks via Synapse Data Plane REST API.")
    parser.add_argument(
        "--deploy-if-changed",
        action="store_true",
        help="Check live Synapse notebooks first and deploy only missing or modified notebooks.",
    )
    parser.add_argument("--force", action="store_true", help="Force re-PUT even when notebook already matches.")
    parser.add_argument("--verify", action="store_true", help="Verify deployed notebooks match repository.")
    parser.add_argument("--status-file", type=Path, default=None, help="Optional JSON status output path.")
    parser.add_argument("--commit-sha", default=os.getenv("GITHUB_SHA", ""), help="Commit SHA recorded in status.")
    args = parser.parse_args(argv)

    if not (args.dry_run or args.deploy or args.deploy_if_changed or args.verify):
        parser.error("Specify at least one of --dry-run, --deploy, --deploy-if-changed, or --verify.")

    if args.dry_run:
        res = dry_run_notebooks(
            spark_pool=args.spark_pool,
            notebook_dir=args.notebook_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps({"dry_run": res}, indent=2))
        return 0

    deployed: list[dict[str, Any]] = []
    verified: list[dict[str, Any]] = []
    try:
        if args.deploy or args.deploy_if_changed:
            deployed = deploy_notebooks(
                workspace_name=args.workspace,
                spark_pool=args.spark_pool,
                notebook_dir=args.notebook_dir,
                only_if_changed=bool(args.deploy_if_changed),
                force=bool(args.force),
            )
            print(json.dumps({"deployed": deployed}, indent=2))

        if args.verify:
            verified = verify_deployed_notebooks(
                workspace_name=args.workspace,
                spark_pool=args.spark_pool,
                notebook_dir=args.notebook_dir,
            )
            print(json.dumps({"verified": verified}, indent=2))

        if args.status_file:
            write_module_status(
                args.status_file,
                module="synapse",
                commit_sha=args.commit_sha,
                status="succeeded",
                succeeded_resources=[d["name"] for d in deployed if d.get("action") != "unchanged"],
                unchanged_resources=[d["name"] for d in deployed if d.get("action") == "unchanged"],
                versions={v["name"]: {"etag": v.get("etag"), "cells": v.get("cell_count")} for v in verified},
                verification={"passed": bool(verified or not args.verify), "notebooks": verified},
            )
    except Exception as exc:
        if args.status_file:
            write_module_status(
                args.status_file,
                module="synapse",
                commit_sha=args.commit_sha,
                status="failed",
                succeeded_resources=[d["name"] for d in deployed if d.get("action") != "unchanged"],
                unchanged_resources=[d["name"] for d in deployed if d.get("action") == "unchanged"],
                failed_resources=[n for n in REQUIRED_NOTEBOOK_NAMES if n not in {d["name"] for d in deployed}],
                error=str(exc),
            )
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
