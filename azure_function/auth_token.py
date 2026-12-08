"""
Stateless HMAC-SHA256 Access Token Governance untuk Konsumsi Data Besar Azure Functions.

Pengguna wajib registrasi (`/api/auth/register`) untuk memperoleh token berdurasi maksimal 12 jam
(`MAX_ACCESS_TTL_SECONDS = 43200`) sebelum mengakses endpoint bulk dataset (`/api/bulk/export`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections import deque

MAX_ACCESS_TTL_SECONDS = 12 * 3600  # Maksimal 12 jam
TOKEN_PREFIX = "nyctaxi_v1"
_EPHEMERAL_DEV_SECRET = os.urandom(32)
_REVOKED_JTIS: dict[str, int] = {}


class SlidingWindowRateLimiter:
    """Bounded per-key in-memory sliding window rate limiter for HTTP endpoints."""

    def __init__(self, max_requests: int, window_seconds: int, max_keys: int = 4096) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(64, int(max_keys))
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, now_mono: float | None = None) -> tuple[bool, int]:
        now_ts = time.monotonic() if now_mono is None else float(now_mono)
        cutoff = now_ts - self.window_seconds
        bucket = self._hits.get(key)
        if bucket is None:
            if len(self._hits) >= self.max_keys:
                stale = [
                    k for k, q in self._hits.items()
                    if not q or q[-1] <= cutoff
                ]
                for k in stale:
                    self._hits.pop(k, None)
                if len(self._hits) >= self.max_keys:
                    oldest_key = min(self._hits, key=lambda k: self._hits[k][-1] if self._hits[k] else 0.0)
                    self._hits.pop(oldest_key, None)
            bucket = deque()
            self._hits[key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now_ts - bucket[0])) + 1)
            return False, retry_after

        bucket.append(now_ts)
        return True, 0


def revoke_token_jti(jti: str, exp_epoch: int) -> None:
    if not jti:
        return
    now_ts = int(time.time())
    expired = [k for k, exp in _REVOKED_JTIS.items() if exp <= now_ts]
    for k in expired:
        _REVOKED_JTIS.pop(k, None)
    _REVOKED_JTIS[str(jti)] = int(exp_epoch)


def is_jti_revoked(jti: str | None) -> bool:
    if not jti:
        return False
    exp_ts = _REVOKED_JTIS.get(str(jti))
    if exp_ts is None:
        return False
    if int(time.time()) >= exp_ts:
        _REVOKED_JTIS.pop(str(jti), None)
        return False
    return True


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _resolve_signing_secret(secret_override: str | None = None) -> bytes:
    if secret_override:
        return secret_override.encode("utf-8")
    env_secret = os.getenv("BULK_AUTH_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")

    # Ambil secret privat runtime Azure bila tersedia (tidak pernah dari nilai publik repo)
    for priv_env in (
        "WEBSITE_AUTH_ENCRYPTION_KEY",
        "WEBSITE_AUTH_SIGNING_KEY",
        "AzureWebJobsStorage",
        "AZURE_STORAGE_CONNECTION_STRING",
    ):
        priv_val = os.getenv(priv_env, "").strip()
        if priv_val:
            site = os.getenv("WEBSITE_SITE_NAME", "local-func")
            return hashlib.sha256(f"{site}:{priv_val}".encode("utf-8")).digest()

    if os.getenv("WEBSITE_SITE_NAME") or os.getenv("FUNCTIONS_WORKER_RUNTIME"):
        raise RuntimeError(
            "BULK_AUTH_SECRET wajib dikonfigurasi di App Settings Azure Functions untuk penandatanganan token."
        )

    # Pengembangan/unit-test lokal: secret acak per proses (tidak bisa dipalsukan dari luar)
    return _EPHEMERAL_DEV_SECRET


def issue_access_token(
    name: str,
    email: str,
    organization: str = "",
    purpose: str = "analytics",
    ttl_seconds: int = MAX_ACCESS_TTL_SECONDS,
    now_epoch: int | None = None,
    secret: str | None = None,
) -> tuple[str, dict]:
    """Terbitkan token akses dengan TTL terkunci maksimal 12 jam."""
    clean_name = str(name or "").strip()
    clean_email = str(email or "").strip().lower()
    if len(clean_name) < 2:
        raise ValueError("Field `name` wajib diisi (minimal 2 karakter).")
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Field `email` harus berupa alamat email yang valid.")

    issued_at = int(now_epoch if now_epoch is not None else time.time())
    bounded_ttl = max(60, min(int(ttl_seconds), MAX_ACCESS_TTL_SECONDS))
    expires_at = issued_at + bounded_ttl

    claims = {
        "jti": secrets.token_hex(12),
        "name": clean_name,
        "email": clean_email,
        "org": str(organization or "").strip() or "Public / Academic",
        "purpose": str(purpose or "").strip() or "bulk_analytics",
        "iat": issued_at,
        "exp": expires_at,
        "max_hours": 12,
    }
    payload_b64 = _b64url_encode(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    key = _resolve_signing_secret(secret)
    sig = hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    token = f"{TOKEN_PREFIX}.{payload_b64}.{_b64url_encode(sig)}"
    return token, claims


def verify_access_token(
    auth_header_or_token: str | None,
    now_epoch: int | None = None,
    secret: str | None = None,
) -> dict:
    """Verifikasi tanda tangan HMAC & pastikan token belum melewati batas waktu 12 jam."""
    raw = str(auth_header_or_token or "").strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        raise PermissionError("Token akses tidak ditemukan. Wajib registrasi di /api/auth/register (maks 12 jam).")

    parts = raw.split(".")
    if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
        raise PermissionError("Format token akses tidak valid.")

    _, payload_b64, sig_b64 = parts
    key = _resolve_signing_secret(secret)
    expected_sig = hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    try:
        given_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise PermissionError("Signature token rusak.") from exc

    if not hmac.compare_digest(expected_sig, given_sig):
        raise PermissionError("Token akses tidak sah (signature tidak cocok).")

    try:
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise PermissionError("Payload token tidak valid.") from exc

    now_ts = int(now_epoch if now_epoch is not None else time.time())
    exp_ts = int(claims.get("exp", 0))
    if now_ts >= exp_ts:
        raise PermissionError("Masa akses maksimal 12 jam telah berakhir. Silakan registrasi ulang untuk token baru.")
    if is_jti_revoked(claims.get("jti")):
        raise PermissionError("Token akses telah dicabut. Silakan registrasi ulang untuk token baru.")

    claims["remaining_seconds"] = exp_ts - now_ts
    return claims
