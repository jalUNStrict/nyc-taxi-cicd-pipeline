"""Run pip-audit with an explicit socket timeout and bounded retries for transient PyPI errors.

Vulnerability findings and non-network failures always fail immediately with a
non-zero exit code. Only transient HTTPS/TLS/socket errors (ReadTimeout,
ConnectTimeout, SSL handshake timeouts, and temporary PyPI connection resets)
trigger a bounded full re-run of the affected requirements audit.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_ATTEMPTS = 3
MAX_ALLOWED_ATTEMPTS = 3
DEFAULT_BASE_DELAY_SECONDS = 5.0

_VULNERABILITY_PATTERNS = (
    re.compile(r"Found\s+\d+\s+known\s+vulnerabilit", re.IGNORECASE),
)

_TRANSIENT_NETWORK_PATTERNS = (
    re.compile(r"ReadTimeoutError|requests\.exceptions\.ReadTimeout", re.IGNORECASE),
    re.compile(r"ConnectTimeoutError|requests\.exceptions\.ConnectTimeout", re.IGNORECASE),
    re.compile(r"The handshake operation timed out", re.IGNORECASE),
    re.compile(r"SSLError|ssl\.SSLEOFError", re.IGNORECASE),
    re.compile(r"HTTPSConnectionPool\([^)]+\):\s*(?:Read|Connect|Max retries)", re.IGNORECASE),
    re.compile(r"(?:read|connect|connection|socket|ssl)\s*timeout", re.IGNORECASE),
    re.compile(r"read timed out|connect timed out|timed out", re.IGNORECASE),
    re.compile(r"ConnectionError|ConnectionResetError|ConnectionAbortedError|ConnectionRefusedError", re.IGNORECASE),
    re.compile(r"RemoteDisconnected|NameResolutionError|Temporary failure in name resolution", re.IGNORECASE),
    re.compile(r"\b(?:429|502|503|504)\b"),
)


def is_vulnerability_failure(output: str) -> bool:
    """Return True when pip-audit output indicates known vulnerabilities were found."""
    text = output or ""
    return any(pattern.search(text) for pattern in _VULNERABILITY_PATTERNS)


def is_transient_network_error(output: str, returncode: int) -> bool:
    """Return True only when non-zero pip-audit output indicates a transient network fault."""
    if returncode == 0:
        return False
    text = output or ""
    if is_vulnerability_failure(text):
        return False
    return any(pattern.search(text) for pattern in _TRANSIENT_NETWORK_PATTERNS)


def build_pip_audit_command(
    python_exe: str,
    requirements_file: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[str]:
    """Build the full pip-audit CLI command using PyPI default service and --disable-pip."""
    if timeout < 1:
        raise ValueError(f"timeout must be >= 1, got {timeout}")
    return [
        python_exe,
        "-m",
        "pip_audit",
        "-r",
        requirements_file,
        "--disable-pip",
        "--timeout",
        str(timeout),
    ]


def audit_requirements_file(
    python_exe: str,
    requirements_file: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Audit one requirements file completely, retrying only transient PyPI network failures."""
    if max_attempts < 1 or max_attempts > MAX_ALLOWED_ATTEMPTS:
        raise ValueError(f"max_attempts must be between 1 and {MAX_ALLOWED_ATTEMPTS}, got {max_attempts}")
    if not Path(requirements_file).is_file():
        print(f"[FAIL] Requirements file not found: {requirements_file}", file=sys.stderr)
        return 2

    cmd = build_pip_audit_command(python_exe=python_exe, requirements_file=requirements_file, timeout=timeout)
    last_returncode = 1
    last_error_output = ""

    for attempt in range(1, max_attempts + 1):
        print(
            f"[pip-audit] ({attempt}/{max_attempts}) Running: {' '.join(cmd)}",
            flush=True,
        )
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if stdout:
            print(stdout, end="" if stdout.endswith("\n") else "\n", flush=True)
        if stderr:
            print(stderr, end="" if stderr.endswith("\n") else "\n", file=sys.stderr, flush=True)

        combined = f"{stdout}\n{stderr}".strip()
        if proc.returncode == 0 and not is_vulnerability_failure(combined):
            print(
                f"[PASS] Completed full pip-audit for {requirements_file} on attempt {attempt}/{max_attempts}.",
                flush=True,
            )
            return 0

        last_returncode = proc.returncode or 1
        last_error_output = combined

        if is_vulnerability_failure(combined):
            print(
                f"[FAIL] Known vulnerabilities detected in {requirements_file}; failing immediately.",
                file=sys.stderr,
                flush=True,
            )
            return last_returncode

        if not is_transient_network_error(combined, proc.returncode):
            print(
                f"[FAIL] Non-retryable pip-audit failure for {requirements_file} (exit code {last_returncode}).",
                file=sys.stderr,
                flush=True,
            )
            return last_returncode

        if attempt < max_attempts:
            delay = base_delay * attempt
            print(
                f"[WARN] Transient network failure during pip-audit for {requirements_file} "
                f"(attempt {attempt}/{max_attempts}); retrying full audit in {delay:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(delay)

    print(
        f"[FAIL] pip-audit for {requirements_file} exhausted {max_attempts} attempts due to network failure.\n"
        f"Last output:\n{last_error_output}",
        file=sys.stderr,
        flush=True,
    )
    return last_returncode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pip-audit with bounded retries on transient network errors.")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter containing pip_audit.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="pip-audit socket timeout seconds.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help=f"Maximum attempts per requirements file (1..{MAX_ALLOWED_ATTEMPTS}).",
    )
    parser.add_argument(
        "--base-delay",
        type=float,
        default=DEFAULT_BASE_DELAY_SECONDS,
        help="Base delay in seconds scaled progressively across retries.",
    )
    parser.add_argument(
        "-r",
        "--requirements",
        action="append",
        required=True,
        help="Requirements file path to audit completely.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for req_file in args.requirements:
        rc = audit_requirements_file(
            python_exe=args.python,
            requirements_file=req_file,
            timeout=args.timeout,
            max_attempts=args.max_attempts,
            base_delay=args.base_delay,
        )
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
