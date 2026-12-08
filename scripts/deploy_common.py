"""Shared orchestration utilities for modular, idempotent Azure deployments.

Provides:
- Selective module resolution & dependency-aware execution planning
- Transient error classification (retry HTTP 429/5xx only; fail fast on 400/401/403/CLI errors)
- Bounded retry wrapper for Python callables and CLI subprocesses
- Content hashing & ADF/AML normalized comparison helpers
- Per-module JSON status emission & unified deployment manifest aggregation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ALL_MODULES: tuple[str, ...] = ("azureml", "synapse", "azure_function", "web_ui", "adf")

MODULE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "azureml": (),
    "synapse": (),
    "azure_function": (),
    "web_ui": ("azure_function",),
    "adf": ("synapse", "azureml"),
}

_TRANSIENT_PATTERNS = (
    re.compile(r"\b429\b"),
    re.compile(r"\b50[0234]\b"),
    re.compile(r"Too\s*Many\s*Requests", re.IGNORECASE),
    re.compile(r"Service\s*Unavailable", re.IGNORECASE),
    re.compile(r"Gateway\s*Timeout", re.IGNORECASE),
    re.compile(r"Internal\s*Server\s*Error", re.IGNORECASE),
    re.compile(r"timed\s*out|timeout\s*expired", re.IGNORECASE),
    re.compile(r"Connection\s*(?:reset|aborted|refused)", re.IGNORECASE),
    re.compile(r"Temporary\s+failure\s+in\s+name\s+resolution", re.IGNORECASE),
    re.compile(r"RemoteDisconnected", re.IGNORECASE),
)

_NON_RETRYABLE_PATTERNS = (
    re.compile(r"\b(?:400|401|403|404)\b"),
    re.compile(r"BadRequest|AuthorizationFailed|Forbidden|Unauthorized", re.IGNORECASE),
    re.compile(r"ValidationError|InvalidArgument|BadArgument", re.IGNORECASE),
    re.compile(r"unrecognized\s+arguments|is\s+misspelled\s+or\s+not\s+recognized", re.IGNORECASE),
    re.compile(r"field\s+\"code\"\s+is\s+immutable|UpdateComponentFailed", re.IGNORECASE),
)


def is_transient_error(status_code: int | None = None, message: str = "", exit_code: int | None = None) -> bool:
    """Return True only for transient HTTP 429/5xx or network faults; fail fast on config/auth errors."""
    if status_code is not None:
        if status_code == 429 or 500 <= status_code < 600:
            return True
        if 400 <= status_code < 500:
            return False

    if exit_code == 2:
        return False

    text = message or ""
    if any(pat.search(text) for pat in _NON_RETRYABLE_PATTERNS):
        return False
    return any(pat.search(text) for pat in _TRANSIENT_PATTERNS)


def parse_retry_after(message: str, default: float = 0.0, cap: float = 30.0) -> float:
    match = re.search(r"Retry-After[:=\s]+(\d+)", message or "", re.IGNORECASE)
    if not match:
        return default
    return min(float(match.group(1)), cap)


def run_cli_with_retry(
    cmd: Sequence[str],
    *,
    max_attempts: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 20.0,
    timeout: int = 600,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI command with bounded retry ONLY on transient 429/5xx errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, max_attempts + 1):
        proc = runner(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc
        last_proc = proc
        combined = f"{proc.stderr or ''}\n{proc.stdout or ''}"
        if attempt >= max_attempts or not is_transient_error(message=combined, exit_code=proc.returncode):
            return proc
        delay = max(min(base_delay * (2 ** (attempt - 1)), max_delay), parse_retry_after(combined))
        sleep_fn(delay)

    assert last_proc is not None
    return last_proc


def resolve_selected_modules(
    raw_modules: str | None = "all",
    changed_files: Iterable[str] | None = None,
    has_baseline_deploy: bool = False,
    force_redeploy: bool = False,
) -> dict[str, Any]:
    """Resolve which modules must run, supporting `all`, comma-separated subsets, and change detection."""
    raw = (raw_modules or "all").strip().lower()
    if raw == "all":
        requested = set(ALL_MODULES)
        mode = "full"
    else:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        invalid = [p for p in parts if p not in ALL_MODULES]
        if invalid or not parts:
            raise ValueError(f"Unsupported module(s) {invalid!r}; valid modules: {', '.join(ALL_MODULES)}")
        requested = set(parts)
        mode = "selective"

    # Change-aware skipping only activates in automatic full mode when we have a verified baseline SHA.
    skipped_by_diff: list[str] = []
    if mode == "full" and has_baseline_deploy and not force_redeploy and changed_files is not None:
        files = [f.replace("\\", "/").lstrip("./") for f in changed_files if f.strip()]
        touches_all = any(
            f in {".github/workflows/deploy.yml", "requirements.txt", "requirements-ci.txt"}
            or f.startswith("scripts/")
            or f.startswith("src/")
            for f in files
        )
        if not touches_all:
            module_matchers: dict[str, tuple[str, ...]] = {
                "azureml": ("azureml/", "ml/", ".amlignore"),
                "synapse": ("synapse/",),
                "azure_function": ("azure_function/",),
                "web_ui": ("web_ui/", "azure_function/"),
                "adf": ("adf/",),
            }
            changed_modules = {
                mod
                for mod, prefixes in module_matchers.items()
                if any(f == prefix.rstrip("/") or f.startswith(prefix) for f in files for prefix in prefixes)
            }
            for mod in ALL_MODULES:
                if mod not in changed_modules:
                    skipped_by_diff.append(mod)
            requested = changed_modules
            if not requested:
                mode = "noop"

    return {
        "mode": mode,
        "requested": {mod: (mod in requested) for mod in ALL_MODULES},
        "requested_list": [mod for mod in ALL_MODULES if mod in requested],
        "skipped_by_diff": skipped_by_diff,
        "preflight_dependencies": {
            mod: [dep for dep in MODULE_DEPENDENCIES[mod] if dep not in requested]
            for mod in ALL_MODULES
            if mod in requested
        },
    }


def compute_paths_sha256(paths: Iterable[Path]) -> str:
    """Compute deterministic SHA-256 over a sorted list of files (normalizing CRLF -> LF)."""
    hasher = hashlib.sha256()
    for path in sorted((Path(p) for p in paths), key=lambda p: p.as_posix()):
        if path.is_file():
            hasher.update(path.as_posix().encode("utf-8"))
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            hasher.update(hashlib.sha256(raw).digest())
    return hasher.hexdigest()


def build_component_content_hashes(repo_root: Path) -> dict[str, str]:
    """Compute immutable content hashes for each of the 4 Azure ML components + shared ML code."""
    shared_ml = list((repo_root / "ml").glob("*.py")) + [
        repo_root / "azureml" / "environment" / "env.yml",
        repo_root / "azureml" / "environment" / "conda.yml",
    ]
    components = {
        "nyctaxi_prepare_timeseries": repo_root / "azureml" / "components" / "prepare_timeseries",
        "nyctaxi_train_gru": repo_root / "azureml" / "components" / "train_gru",
        "nyctaxi_evaluate_register": repo_root / "azureml" / "components" / "evaluate_register",
        "nyctaxi_generate_forecast": repo_root / "azureml" / "components" / "generate_forecast",
    }
    return {
        name: compute_paths_sha256(
            [*shared_ml, comp_dir / "component.yml", comp_dir / "run.py"]
        )
        for name, comp_dir in components.items()
    }


def canonical_json_equal(local_obj: Any, remote_obj: Any) -> bool:
    """Compare normalized JSON structures while ignoring transient ARM/Synapse server metadata."""
    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: _strip(v)
                for k, v in sorted(node.items())
                if k not in {"etag", "id", "resourceGroup", "systemData", "provisioningState", "runtimeState"}
            }
        if isinstance(node, list):
            return [_strip(item) for item in node]
        return node

    return _strip(local_obj) == _strip(remote_obj)


def write_module_status(
    output_path: Path,
    *,
    module: str,
    commit_sha: str,
    status: str,
    succeeded_resources: list[str] | None = None,
    unchanged_resources: list[str] | None = None,
    failed_resources: list[str] | None = None,
    versions: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Write structured module deployment status JSON."""
    payload = {
        "module": module,
        "commit_sha": commit_sha,
        "status": status,
        "succeeded_resources": list(succeeded_resources or []),
        "unchanged_resources": list(unchanged_resources or []),
        "failed_resources": list(failed_resources or []),
        "versions": dict(versions or {}),
        "verification": dict(verification or {}),
        "error": error,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def aggregate_deployment_manifest(
    *,
    build_manifest_path: Path,
    status_files: Iterable[Path],
    output_manifest_path: Path,
    deploy_run_id: str,
    deploy_mode: str,
    target_commit_sha: str,
    job_results: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str, bool]:
    """Aggregate build manifest + per-module statuses into deployment-manifest.json and Markdown summary."""
    base = json.loads(build_manifest_path.read_text(encoding="utf-8"))
    modules_by_name: dict[str, dict[str, Any]] = {}
    promote_info: dict[str, Any] | None = None
    for sf in status_files:
        if sf.exists():
            data = json.loads(sf.read_text(encoding="utf-8"))
            mod_name = str(data.get("module"))
            if mod_name == "promote_azureml":
                promote_info = data
            else:
                modules_by_name[mod_name] = data

    # Merge promote_azureml status/versions into azureml module entry.
    if promote_info and "azureml" in modules_by_name:
        aml = modules_by_name["azureml"]
        aml.setdefault("succeeded_resources", []).extend(promote_info.get("succeeded_resources") or [])
        aml.setdefault("failed_resources", []).extend(promote_info.get("failed_resources") or [])
        aml.setdefault("versions", {}).update(promote_info.get("versions") or {})
        if promote_info.get("status") == "failed":
            aml["status"] = "failed"
            aml["error"] = promote_info.get("error") or aml.get("error")
        elif promote_info.get("verification"):
            aml.setdefault("verification", {}).update(promote_info["verification"])

    # Backfill failures directly from GitHub Actions job results if a job died before emitting status JSON.
    job_to_module = {
        "deploy_azureml": "azureml",
        "promote_azureml": "azureml",
        "deploy_synapse": "synapse",
        "deploy_function": "azure_function",
        "deploy_webui": "web_ui",
        "deploy_adf": "adf",
    }
    for job_name, result in (job_results or {}).items():
        mod = job_to_module.get(job_name)
        if mod and result == "failure":
            entry = modules_by_name.setdefault(mod, {"module": mod, "status": "failed"})
            entry["status"] = "failed"
            if not entry.get("failed_resources"):
                entry["failed_resources"] = [mod]
            if not entry.get("error"):
                entry["error"] = f"Job '{job_name}' failed in GitHub Actions."

    failed_modules = [
        name for name in ALL_MODULES if modules_by_name.get(name, {}).get("status") == "failed"
    ]
    overall_status = "failed" if failed_modules else "succeeded"

    base["deployment"] = {
        "status": overall_status,
        "mode": deploy_mode,
        "commit_sha": target_commit_sha or base.get("source_commit_sha"),
        "github_run_id": deploy_run_id,
        "failed_modules": failed_modules,
        "modules": {mod: modules_by_name.get(mod, {"module": mod, "status": "skipped"}) for mod in ALL_MODULES},
        "azureml_environment": "nyctaxi-gru-cpu-env:2",
        "azureml_endpoint": "nyctaxi-daily-forecast-batch",
        "azureml_compute": "cpu-cluster-nyctaxi",
        "synapse_workspace": os.getenv("SYNAPSE_WORKSPACE", "syn-nyctaxi-ea"),
        "synapse_spark_pool": os.getenv("SYNAPSE_SPARK_POOL", "sparknyctaxi"),
        "azureml_scale_to_zero": {
            "min_instances": 0,
            "idle_time_before_scale_down_seconds": 120,
        },
    }
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps(base, indent=2), encoding="utf-8")

    lines = [
        f"## Modular Deployment Report (`{overall_status.upper()}`)",
        "",
        f"- **Commit SHA:** `{base['deployment']['commit_sha']}`",
        f"- **Mode:** `{deploy_mode}`",
        f"- **Run ID:** `{deploy_run_id}`",
        "",
        "| Module | Status | Deployed | Unchanged | Failed | Verification |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for mod in ALL_MODULES:
        info = base["deployment"]["modules"][mod]
        ver = (
            "ok"
            if info.get("verification", {}).get("passed")
            else ("skipped" if info.get("status") == "skipped" else "failed/pending")
        )
        lines.append(
            f"| `{mod}` | `{info.get('status')}` | {len(info.get('succeeded_resources', []))} | "
            f"{len(info.get('unchanged_resources', []))} | {len(info.get('failed_resources', []))} | `{ver}` |"
        )
    if failed_modules:
        failed_csv = ",".join(failed_modules)
        lines.extend(
            [
                "",
                "### Re-run Only Failed Modules (Selective Resume)",
                "```bash",
                f"gh workflow run deploy.yml --ref main -f modules={failed_csv} "
                f"-f target_commit_sha={base['deployment']['commit_sha']}",
                "```",
            ]
        )
    return base, "\n".join(lines), bool(failed_modules)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modular Azure deployment helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan-modules", help="Resolve requested modules and dependency preflight map.")
    p_plan.add_argument("--modules", default="all")
    p_plan.add_argument("--changed-files-file", type=Path, default=None)
    p_plan.add_argument("--has-baseline", action="store_true")
    p_plan.add_argument("--force-redeploy", action="store_true")

    p_cli = sub.add_parser("cli-run", help="Run a CLI command with bounded 429/5xx retry.")
    p_cli.add_argument("--max-attempts", type=int, default=3)
    p_cli.add_argument("--timeout", type=int, default=600)
    p_cli.add_argument("args", nargs=argparse.REMAINDER)

    p_hash = sub.add_parser("component-hashes", help="Print component content SHA-256 JSON.")
    p_hash.add_argument("--repo-root", type=Path, default=Path("."))

    p_cmp = sub.add_parser("json-equal", help="Exit 0 if unwrapped local JSON properties match remote JSON.")
    p_cmp.add_argument("--local", type=Path, required=True)
    p_cmp.add_argument("--remote", type=Path, required=True)

    p_agg = sub.add_parser("aggregate-manifest", help="Merge build manifest and per-module statuses.")
    p_agg.add_argument("--build-manifest", type=Path, required=True)
    p_agg.add_argument("--status-dir", type=Path, required=True)
    p_agg.add_argument("--output-manifest", type=Path, required=True)
    p_agg.add_argument("--summary-file", type=Path, default=None)
    p_agg.add_argument("--deploy-run-id", default=os.getenv("GITHUB_RUN_ID", "local"))
    p_agg.add_argument("--deploy-mode", default="full")
    p_agg.add_argument("--target-commit-sha", default="")
    p_agg.add_argument("--job-results-json", default="{}")

    args = parser.parse_args(argv)
    if args.cmd == "plan-modules":
        changed = (
            args.changed_files_file.read_text(encoding="utf-8").splitlines()
            if args.changed_files_file and args.changed_files_file.exists()
            else None
        )
        plan = resolve_selected_modules(
            args.modules,
            changed_files=changed,
            has_baseline_deploy=args.has_baseline,
            force_redeploy=args.force_redeploy,
        )
        print(json.dumps(plan, indent=2))
        return 0

    if args.cmd == "cli-run":
        cmd = list(args.args)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("cli-run requires a command after --")
        proc = run_cli_with_retry(cmd, max_attempts=args.max_attempts, timeout=args.timeout)
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        return proc.returncode

    if args.cmd == "component-hashes":
        print(json.dumps(build_component_content_hashes(args.repo_root), indent=2))
        return 0

    if args.cmd == "json-equal":
        local_data = json.loads(args.local.read_text(encoding="utf-8"))
        remote_raw = json.loads(args.remote.read_text(encoding="utf-8"))
        remote_props = remote_raw.get("properties", remote_raw)
        return 0 if canonical_json_equal(local_data, remote_props) else 1

    if args.cmd == "aggregate-manifest":
        files = sorted(args.status_dir.rglob("*.json"))
        job_results = json.loads(args.job_results_json or "{}")
        _, md, has_failures = aggregate_deployment_manifest(
            build_manifest_path=args.build_manifest,
            status_files=files,
            output_manifest_path=args.output_manifest,
            deploy_run_id=args.deploy_run_id,
            deploy_mode=args.deploy_mode,
            target_commit_sha=args.target_commit_sha,
            job_results=job_results,
        )
        if args.summary_file:
            with args.summary_file.open("a", encoding="utf-8") as fh:
                fh.write(md + "\n")
        print(md)
        return 1 if has_failures else 0

    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
