"""Unit tests for the CI pip-audit runner and workflow resilience contract."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / ".github" / "scripts" / "run_pip_audit.py"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_pip_audit", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_workflow_pip_audit_contract() -> None:
    ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = ci["jobs"]["lint-and-test"]["steps"]
    audit_step = next(s for s in steps if s.get("name") == "Dependency vulnerability audit")
    run_script = audit_step["run"]

    assert ".github/scripts/run_pip_audit.py" in run_script
    assert "--timeout 60" in run_script
    assert "--max-attempts 3" in run_script
    for req_file in (
        "requirements.txt",
        "requirements-dev.txt",
        "ml/requirements-ml.txt",
        "azure_function/requirements.txt",
    ):
        assert req_file in run_script

    assert "--ignore-vuln" not in run_script
    assert "--vulnerability-service" not in run_script
    assert "|| true" not in run_script

    runner = _load_runner()
    cmd = runner.build_pip_audit_command(".venv/bin/python", "requirements.txt", timeout=60)
    assert cmd == [
        ".venv/bin/python",
        "-m",
        "pip_audit",
        "-r",
        "requirements.txt",
        "--disable-pip",
        "--timeout",
        "60",
    ]


@pytest.mark.parametrize(
    "network_stderr",
    [
        "urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='pypi.org', port=443): Read timed out.",
        "requests.exceptions.ReadTimeout: HTTPSConnectionPool(host='pypi.org', port=443): Read timed out.",
        "requests.exceptions.ConnectTimeout: HTTPSConnectionPool(host='pypi.org', port=443): Max retries exceeded.",
        "TimeoutError: _ssl.c:994: The handshake operation timed out",
        "requests.exceptions.ConnectionError: RemoteDisconnected('Remote end closed connection without response')",
    ],
)
def test_transient_network_failure_retries_full_audit_and_succeeds(
    tmp_path: Path,
    network_stderr: str,
) -> None:
    runner = _load_runner()
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("pytest==8.0.0\n", encoding="utf-8")

    calls: list[list[str]] = []
    sleeps: list[float] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        calls.append(list(cmd))
        if len(calls) < 3:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="No known vulnerabilities found\n",
                stderr=network_stderr,
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="No known vulnerabilities found\n", stderr="")

    rc = runner.audit_requirements_file(
        ".venv/bin/python",
        str(req_file),
        timeout=60,
        max_attempts=3,
        base_delay=5.0,
        runner=fake_run,
        sleep_fn=sleeps.append,
    )

    assert rc == 0
    assert len(calls) == 3
    expected_cmd = [
        ".venv/bin/python",
        "-m",
        "pip_audit",
        "-r",
        str(req_file),
        "--disable-pip",
        "--timeout",
        "60",
    ]
    assert all(c == expected_cmd for c in calls)
    assert sleeps == [5.0, 10.0]


def test_exhausted_network_retries_fail_ci(tmp_path: Path) -> None:
    runner = _load_runner()
    req_file = tmp_path / "ml_requirements.txt"
    req_file.write_text("torch==2.6.0\n", encoding="utf-8")

    calls: list[list[str]] = []
    sleeps: list[float] = []

    def always_timeout(cmd, capture_output=True, text=True, check=False):
        calls.append(list(cmd))
        timeout_msg = (
            "requests.exceptions.ReadTimeout: "
            "HTTPSConnectionPool(host='pypi.org', port=443): Read timed out. (read timeout=60)"
        )
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr=timeout_msg,
        )

    rc = runner.audit_requirements_file(
        ".venv/bin/python",
        str(req_file),
        timeout=60,
        max_attempts=3,
        base_delay=5.0,
        runner=always_timeout,
        sleep_fn=sleeps.append,
    )

    assert rc == 1
    assert len(calls) == 3
    assert sleeps == [5.0, 10.0]


def test_known_vulnerability_fails_immediately_without_retry(tmp_path: Path) -> None:
    runner = _load_runner()
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("urllib3==1.26.0\n", encoding="utf-8")

    calls: list[list[str]] = []
    sleeps: list[float] = []

    def vuln_found(cmd, capture_output=True, text=True, check=False):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="Found 2 known vulnerabilities in 1 package\nurllib3 1.26.0 GHSA-xxxx\n",
        )

    rc = runner.audit_requirements_file(
        ".venv/bin/python",
        str(req_file),
        timeout=60,
        max_attempts=3,
        base_delay=5.0,
        runner=vuln_found,
        sleep_fn=sleeps.append,
    )

    assert rc == 1
    assert len(calls) == 1
    assert sleeps == []


def test_unbounded_retry_attempts_rejected(tmp_path: Path) -> None:
    runner = _load_runner()
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("pytest==8.0.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="max_attempts"):
        runner.audit_requirements_file(".venv/bin/python", str(req_file), max_attempts=4)


def test_main_fails_when_any_requirements_file_fails(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    req1 = tmp_path / "req1.txt"
    req2 = tmp_path / "req2.txt"
    req1.write_text("pytest==8.0.0\n", encoding="utf-8")
    req2.write_text("bad==1.0.0\n", encoding="utf-8")

    visited: list[str] = []

    def fake_audit(python_exe, requirements_file, **kwargs):
        visited.append(requirements_file)
        return 0 if requirements_file == str(req1) else 1

    monkeypatch.setattr(runner, "audit_requirements_file", fake_audit)
    rc = runner.main(["--python", ".venv/bin/python", "-r", str(req1), "-r", str(req2)])
    assert rc == 1
    assert visited == [str(req1), str(req2)]
