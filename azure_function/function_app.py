"""
Azure Functions Python v2 Snapshot-Serving API for NYC Taxi Daily Forecasting.

Role:
- Serves precomputed analytics & forecasting snapshots published atomically by ADF to ADLS Gen2.
- Does NOT run ML training, does NOT load fare/anomaly models (`model.pkl`/`scoring_core.py`),
  and does NOT expose `/api/predict`.

Endpoints:
- GET  /api/health        : Service health, active snapshot timestamp, model version & retraining count
- GET  /api/forecast      : Daily multivariate forecasts (income, trip_orders, passengers, km), metrics & diagnostics
- GET  /api/routes        : Historical hot/quiet OD routes (`Rame`/`Sepi`) and average distance
- GET  /api/demand        : Hourly & weekday/weekend demand profile (snapshot + optional Gold Parquet detail)
- POST /api/auth/register : Optional token registration for Gold Parquet bulk export
- GET  /api/auth/verify   : Optional token verification
- GET  /api/bulk/export   : Optional protected Gold Parquet export
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import azure.functions as func
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

try:
    from auth_token import (
        MAX_ACCESS_TTL_SECONDS,
        SlidingWindowRateLimiter,
        issue_access_token,
        revoke_token_jti,
        verify_access_token,
    )
except ImportError:
    from azure_function.auth_token import (
        MAX_ACCESS_TTL_SECONDS,
        SlidingWindowRateLimiter,
        issue_access_token,
        revoke_token_jti,
        verify_access_token,
    )

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)
logger = logging.getLogger("func-nyctaxi-forecast")

_RUNTIME_CACHE: dict = {
    "loaded": False,
    "pointer": None,
    "snapshot": None,
    "blob_service_client": None,
    "pointer_etag": None,
    "last_etag_check": 0.0,
    "reload_count": 0,
}
TAXI_TYPE_SEGMENT_IDS = {"yellow": 1, "green": 2}
_BULK_DF_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_BULK_META_CACHE: dict[str, tuple[float, list[dict]]] = {}
_BULK_CACHE_TTL_SECONDS = 120.0
_REGISTER_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("AUTH_REGISTER_RATE_LIMIT", "20")),
    window_seconds=int(os.getenv("AUTH_REGISTER_WINDOW_SECONDS", "600")),
)
_BULK_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("BULK_EXPORT_RATE_LIMIT", "60")),
    window_seconds=int(os.getenv("BULK_EXPORT_WINDOW_SECONDS", "60")),
)

BULK_DATASET_BLOBS = {
    "daily_corporate_argo": "gold/daily_corporate_argo/",
    "od_route_summary": "gold/od_route_summary/",
    "route_daily_demand": "gold/route_daily_demand/",
    "hourly_demand": "gold/hourly_demand/",
}


def _get_blob_client() -> BlobServiceClient:
    if _RUNTIME_CACHE["blob_service_client"] is not None:
        return _RUNTIME_CACHE["blob_service_client"]

    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if conn_str:
        client = BlobServiceClient.from_connection_string(conn_str)
    else:
        account_name = os.getenv("AZURE_STORAGE_ACCOUNT", "nyctaxil0224")
        account_url = f"https://{account_name}.blob.core.windows.net"
        client = BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential())

    _RUNTIME_CACHE["blob_service_client"] = client
    return client


def _load_published_snapshot() -> dict:
    """
    Load the latest atomically published `analytics_snapshot.json` via `gold/published/latest.json`
    (or `LOCAL_PUBLISHED_DIR` for local/test mode). Refreshes automatically when pointer ETag changes.
    """
    local_dir = os.getenv("LOCAL_PUBLISHED_DIR")
    if local_dir and Path(local_dir).exists():
        base = Path(local_dir)
        ptr_file = base / "latest.json"
        if ptr_file.exists():
            pointer = json.loads(ptr_file.read_text(encoding="utf-8"))
            snap_rel = pointer.get("snapshot_blob", "analytics_snapshot.json")
            snap_candidate = base / Path(snap_rel).name
            if not snap_candidate.exists():
                snap_candidate = base / snap_rel
            snapshot = json.loads(snap_candidate.read_text(encoding="utf-8"))
        else:
            pointer = {"run_id": "local", "snapshot_blob": "analytics_snapshot.json"}
            snapshot = json.loads((base / "analytics_snapshot.json").read_text(encoding="utf-8"))

        _RUNTIME_CACHE.update(
            {
                "loaded": True,
                "pointer": pointer,
                "snapshot": snapshot,
                "pointer_etag": "local",
                "last_etag_check": time.monotonic(),
                "reload_count": int(_RUNTIME_CACHE.get("reload_count", 0)) + 1,
            }
        )
        return _RUNTIME_CACHE

    container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
    pointer_blob_path = os.getenv("SNAPSHOT_POINTER_BLOB", "gold/published/latest.json")
    ttl = float(os.getenv("SNAPSHOT_REFRESH_TTL_SECONDS", "60"))
    now_mono = time.monotonic()

    if _RUNTIME_CACHE["loaded"] and (now_mono - float(_RUNTIME_CACHE.get("last_etag_check", 0.0))) < ttl:
        return _RUNTIME_CACHE

    client = _get_blob_client()
    container = client.get_container_client(container_name)
    ptr_blob = container.get_blob_client(pointer_blob_path)
    latest_etag = str(getattr(ptr_blob.get_blob_properties(), "etag", "") or "").strip('"') or "loaded"
    _RUNTIME_CACHE["last_etag_check"] = now_mono

    if _RUNTIME_CACHE["loaded"] and latest_etag == _RUNTIME_CACHE.get("pointer_etag"):
        return _RUNTIME_CACHE

    pointer = json.loads(ptr_blob.download_blob().readall().decode("utf-8"))
    snapshot_blob_path = pointer.get("snapshot_blob") or "gold/published/analytics_snapshot.json"
    snapshot = json.loads(container.get_blob_client(snapshot_blob_path).download_blob().readall().decode("utf-8"))

    _RUNTIME_CACHE.update(
        {
            "loaded": True,
            "pointer": pointer,
            "snapshot": snapshot,
            "pointer_etag": latest_etag,
            "last_etag_check": now_mono,
            "reload_count": int(_RUNTIME_CACHE.get("reload_count", 0)) + 1,
        }
    )
    return _RUNTIME_CACHE


def _cors_headers() -> dict[str, str]:
    allowed_origin = os.getenv("WEB_UI_ORIGIN", "").strip()
    origin = allowed_origin if allowed_origin else ""
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization",
    }


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _json_response(body: dict | list, status_code: int = 200) -> func.HttpResponse:
    payload = json.dumps(_json_safe(body), ensure_ascii=False, allow_nan=False)
    return func.HttpResponse(
        body=payload,
        status_code=status_code,
        mimetype="application/json",
        headers=_cors_headers(),
    )


def _csv_response(csv_text: str, filename: str, status_code: int = 200) -> func.HttpResponse:
    headers = {
        **_cors_headers(),
        "Content-Disposition": f'attachment; filename="{filename}"',
    }
    return func.HttpResponse(body=csv_text, status_code=status_code, mimetype="text/csv", headers=headers)


def _read_bulk_parquet(blob_rel_path: str) -> pd.DataFrame:
    local_bulk_root = os.getenv("LOCAL_GOLD_DIR")
    if local_bulk_root and Path(local_bulk_root).exists():
        rel_sub = blob_rel_path.removeprefix("gold/").rstrip("/")
        candidate = Path(local_bulk_root) / rel_sub
        if candidate.is_dir():
            parts = sorted(candidate.glob("*.parquet")) or sorted(candidate.rglob("*.parquet"))
            if not parts:
                raise FileNotFoundError(f"No Parquet parts under {candidate}")
            return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if candidate.is_file():
            return pd.read_parquet(candidate)
        raise FileNotFoundError(f"Bulk dataset not found locally: {candidate}")

    container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
    cache_key = f"{container_name}:{blob_rel_path}"
    now_mono = time.monotonic()
    cached_item = _BULK_DF_CACHE.get(cache_key)
    if cached_item and (now_mono - cached_item[0]) < _BULK_CACHE_TTL_SECONDS:
        return cached_item[1]

    container = _get_blob_client().get_container_client(container_name)
    prefix = blob_rel_path.rstrip("/")
    blob_names = [
        blob.name
        for blob in container.list_blobs(name_starts_with=f"{prefix}/")
        if blob.name.endswith(".parquet")
    ]
    if not blob_names:
        raise FileNotFoundError(f"No Parquet blobs found under {prefix}/")
    frames = [
        pd.read_parquet(BytesIO(container.get_blob_client(name).download_blob().readall()))
        for name in blob_names
    ]
    df_loaded = pd.concat(frames, ignore_index=True)

    if len(_BULK_DF_CACHE) >= 5:
        oldest_key = min(_BULK_DF_CACHE, key=lambda k: _BULK_DF_CACHE[k][0])
        _BULK_DF_CACHE.pop(oldest_key, None)
    _BULK_DF_CACHE[cache_key] = (now_mono, df_loaded)
    return df_loaded


class _BlobRangeReader(io.RawIOBase):
    """Seekable range reader over Azure Blob so pyarrow only fetches Parquet footers + needed row groups."""

    def __init__(self, blob_client, size: int) -> None:
        self._blob = blob_client
        self._size = int(size)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = min(new_pos, self._size)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size or size == 0:
            return b""
        to_read = (self._size - self._pos) if (size is None or size < 0) else min(int(size), self._size - self._pos)
        if to_read <= 0:
            return b""
        data = self._blob.download_blob(offset=self._pos, length=to_read).readall()
        self._pos += len(data)
        return data


def _client_ip(req: func.HttpRequest) -> str:
    headers = getattr(req, "headers", None) or {}
    xff = str(headers.get("X-Forwarded-For") or headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.split(",")[0].strip().split(":")[0]
    xci = str(headers.get("X-Client-IP") or headers.get("x-client-ip") or "").strip()
    return xci or "anonymous"


def _slice_parquet_file(
    pf: pq.ParquetFile, file_start: int, offset: int, limit: int
) -> tuple[pd.DataFrame | None, int]:
    """Read only row groups of a single ParquetFile that overlap [offset, offset + limit)."""
    target_end = offset + limit
    rg_cursor = file_start
    tables: list[pa.Table] = []
    local_slice_start: int | None = None
    for rg_idx in range(pf.num_row_groups):
        rg_rows = int(pf.metadata.row_group(rg_idx).num_rows)
        rg_end = rg_cursor + rg_rows
        if rg_end > offset and rg_cursor < target_end:
            if local_slice_start is None:
                local_slice_start = max(0, offset - rg_cursor)
            tables.append(pf.read_row_group(rg_idx))
        rg_cursor = rg_end
        if rg_cursor >= target_end:
            break
    if not tables:
        return None, 0
    combined = pa.concat_tables(tables)
    rel_start = int(local_slice_start or 0)
    sliced_tbl = combined.slice(rel_start, limit)
    return sliced_tbl.to_pandas(), len(sliced_tbl)


def _read_bulk_parquet_slice(blob_rel_path: str, offset: int, limit: int) -> tuple[pd.DataFrame, int]:
    """Stream only Parquet files/row groups needed for [offset, offset + limit) without loading full tables."""
    local_bulk_root = os.getenv("LOCAL_GOLD_DIR")
    if local_bulk_root and Path(local_bulk_root).exists():
        rel_sub = blob_rel_path.removeprefix("gold/").rstrip("/")
        candidate = Path(local_bulk_root) / rel_sub
        if candidate.is_dir():
            parts = sorted(candidate.glob("*.parquet")) or sorted(candidate.rglob("*.parquet"))
        elif candidate.is_file():
            parts = [candidate]
        else:
            raise FileNotFoundError(f"Bulk dataset not found locally: {candidate}")
        if not parts:
            raise FileNotFoundError(f"No Parquet parts under {candidate}")

        total_rows = 0
        collected: list[pd.DataFrame] = []
        remaining = limit
        for part in parts:
            pf = pq.ParquetFile(part)
            n_rows = int(pf.metadata.num_rows)
            part_start = total_rows
            total_rows += n_rows
            if remaining > 0 and (part_start + n_rows) > offset and part_start < (offset + limit):
                chunk_df, got = _slice_parquet_file(pf, part_start, offset + (limit - remaining), remaining)
                if chunk_df is not None and got > 0:
                    collected.append(chunk_df)
                    remaining -= got
        if not collected:
            schema = pq.ParquetFile(parts[0]).schema_arrow.empty_table().to_pandas()
            return schema, total_rows
        return pd.concat(collected, ignore_index=True), total_rows

    container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
    container = _get_blob_client().get_container_client(container_name)
    prefix = blob_rel_path.rstrip("/")
    cache_key = f"meta:{container_name}:{prefix}"
    now_mono = time.monotonic()
    cached_meta = _BULK_META_CACHE.get(cache_key)
    if cached_meta and (now_mono - cached_meta[0]) < _BULK_CACHE_TTL_SECONDS:
        metas = cached_meta[1]
    else:
        blobs = sorted(
            [
                blob
                for blob in container.list_blobs(name_starts_with=f"{prefix}/")
                if blob.name.endswith(".parquet")
            ],
            key=lambda b: b.name,
        )
        if not blobs:
            raise FileNotFoundError(f"No Parquet blobs found under {prefix}/")
        metas = []
        for blob in blobs:
            bc = container.get_blob_client(blob.name)
            b_size = int(getattr(blob, "size", 0) or 0)
            if b_size > 0:
                pf = pq.ParquetFile(_BlobRangeReader(bc, b_size))
                n_rows = int(pf.metadata.num_rows)
            else:
                raw = bc.download_blob().readall()
                pf = pq.ParquetFile(BytesIO(raw))
                n_rows = int(pf.metadata.num_rows)
            metas.append({"name": blob.name, "size": b_size, "num_rows": n_rows})
        _BULK_META_CACHE[cache_key] = (now_mono, metas)

    total_rows = sum(int(m["num_rows"]) for m in metas)
    collected = []
    remaining = limit
    cursor = 0
    for m in metas:
        n_rows = int(m["num_rows"])
        part_start = cursor
        cursor += n_rows
        if remaining <= 0:
            break
        if (part_start + n_rows) > offset and part_start < (offset + limit):
            bc = container.get_blob_client(m["name"])
            if int(m["size"]) > 0:
                pf = pq.ParquetFile(_BlobRangeReader(bc, int(m["size"])))
            else:
                pf = pq.ParquetFile(BytesIO(bc.download_blob().readall()))
            chunk_df, got = _slice_parquet_file(pf, part_start, offset + (limit - remaining), remaining)
            if chunk_df is not None and got > 0:
                collected.append(chunk_df)
                remaining -= got

    if not collected:
        bc0 = container.get_blob_client(metas[0]["name"])
        if int(metas[0]["size"]) > 0:
            pf0 = pq.ParquetFile(_BlobRangeReader(bc0, int(metas[0]["size"])))
        else:
            pf0 = pq.ParquetFile(BytesIO(bc0.download_blob().readall()))
        return pf0.schema_arrow.empty_table().to_pandas(), total_rows

    return pd.concat(collected, ignore_index=True), total_rows


def _load_zones_centroids() -> dict[int, tuple[float, float]]:
    """Load zone centroid coordinates from Silver zones_lookup Parquet (cached cleanly)."""
    local_silver = os.getenv("LOCAL_SILVER_DIR")
    if local_silver and Path(local_silver).exists():
        z_dir = Path(local_silver) / "parquet" / "zones_lookup"
        parts = sorted(z_dir.glob("*.parquet")) if z_dir.is_dir() else ([z_dir] if z_dir.is_file() else [])
        if not parts:
            return {}
        df_z = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    else:
        container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
        cache_key = f"zones_centroids:{container_name}"
        cached = _RUNTIME_CACHE.get(cache_key)
        now_mono = time.monotonic()
        if cached and (now_mono - cached[0]) < 3600.0:
            return cached[1]
        try:
            container = _get_blob_client().get_container_client(container_name)
            parts = [
                pd.read_parquet(BytesIO(container.get_blob_client(b.name).download_blob().readall()))
                for b in container.list_blobs(name_starts_with="silver/parquet/zones_lookup/")
                if b.name.endswith(".parquet")
            ]
            if not parts:
                return {}
            df_z = pd.concat(parts, ignore_index=True)
        except Exception as exc:
            logger.debug("Optional zones_lookup centroid load skipped: %s", exc)
            return {}

    centroids: dict[int, tuple[float, float]] = {}
    for _, row in df_z.iterrows():
        try:
            loc_id = int(row["locationid"])
            lat = float(row["centroid_lat"])
            lon = float(row["centroid_lon"])
            if math.isfinite(lat) and math.isfinite(lon):
                centroids[loc_id] = (lat, lon)
        except (KeyError, TypeError, ValueError):
            continue

    if not local_silver:
        _RUNTIME_CACHE[f"zones_centroids:{os.getenv('AZURE_STORAGE_CONTAINER', 'nyc-taxi-data')}"] = (
            time.monotonic(),
            centroids,
        )
    return centroids


def _normalize_route_zone_label(loc_id: int, raw_zone: str | None, raw_borough: str | None) -> tuple[str, str]:
    z_str = str(raw_zone or "").strip()
    b_str = str(raw_borough or "").strip()
    z_low = z_str.lower()
    is_placeholder = z_low in {"", "unknown", "nv", "n/a", "nan", "none"}
    if loc_id == 264 and is_placeholder:
        return "Unknown Zone (TLC #264)", b_str or "Unknown"
    if loc_id == 265 and (is_placeholder or z_low == "outside of nyc"):
        return "Outside of NYC (TLC #265)", "Outside NYC"
    return z_str or "Unknown", b_str or "Unknown"


def _enrich_routes_with_coords(routes_list: list[dict], centroids: dict[int, tuple[float, float]]) -> list[dict]:
    enriched: list[dict] = []
    for item in routes_list:
        r = dict(item)
        try:
            pu_id = int(r.get("pulocationid", -1))
            do_id = int(r.get("dolocationid", -1))
        except (TypeError, ValueError):
            pu_id, do_id = -1, -1
        r["pu_zone"], r["pu_borough"] = _normalize_route_zone_label(pu_id, r.get("pu_zone"), r.get("pu_borough"))
        r["do_zone"], r["do_borough"] = _normalize_route_zone_label(do_id, r.get("do_zone"), r.get("do_borough"))
        pu_pt = centroids.get(pu_id)
        do_pt = centroids.get(do_id)
        r["pu_centroid_lat"] = pu_pt[0] if pu_pt else None
        r["pu_centroid_lon"] = pu_pt[1] if pu_pt else None
        r["do_centroid_lat"] = do_pt[0] if do_pt else None
        r["do_centroid_lon"] = do_pt[1] if do_pt else None
        enriched.append(r)
    return enriched


@app.route(route="health", methods=["GET", "OPTIONS"])
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    """Liveness check: always returns 200 when the Function App is running, even before first ADF snapshot."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_published_snapshot()
        snap = cache["snapshot"]
        model_info = snap.get("model", {})
        return _json_response(
            {
                "status": "healthy",
                "snapshot_ready": True,
                "snapshot_generated_at_utc": snap.get("generated_at_utc"),
                "run_id": snap.get("run_id"),
                "data_watermark": snap.get("data_watermark"),
                "data_mode": snap.get("data_mode"),
                "model_name": model_info.get("name"),
                "production_model_version": model_info.get("production_version"),
                "retraining_count": model_info.get("retraining_count", 0),
                "pointer_etag": cache.get("pointer_etag"),
                "reload_count": cache.get("reload_count"),
            }
        )
    except Exception as exc:
        logger.info("Liveness check healthy; snapshot not yet published: %s", exc)
        return _json_response(
            {
                "status": "healthy",
                "snapshot_ready": False,
                "detail": "Published snapshot is not available.",
            },
            status_code=200,
        )


@app.route(route="ready", methods=["GET", "OPTIONS"])
def readiness_check(req: func.HttpRequest) -> func.HttpResponse:
    """Readiness check: returns 200 only when a published snapshot is available, 503 otherwise."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_published_snapshot()
        snap = cache["snapshot"]
        model_info = snap.get("model", {})
        return _json_response(
            {
                "status": "ready",
                "snapshot_ready": True,
                "snapshot_generated_at_utc": snap.get("generated_at_utc"),
                "run_id": snap.get("run_id"),
                "data_watermark": snap.get("data_watermark"),
                "production_model_version": model_info.get("production_version"),
                "pointer_etag": cache.get("pointer_etag"),
            }
        )
    except Exception as exc:
        logger.warning("Readiness check failed; snapshot unavailable: %s", exc)
        return _json_response(
            {
                "status": "not_ready",
                "snapshot_ready": False,
                "error": "Published snapshot is not available.",
            },
            status_code=503,
        )


@app.route(route="forecast", methods=["GET", "OPTIONS"])
def get_forecast(req: func.HttpRequest) -> func.HttpResponse:
    """Return latest forecast snapshot with optional taxi_type/vendorid, metric, and horizon filters."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_published_snapshot()
        snap = dict(cache["snapshot"])

        taxi_type_param = req.params.get("taxi_type")
        vendor_param = req.params.get("vendorid")
        metric_param = req.params.get("metric")
        horizon_param = req.params.get("horizon")

        forecasts = list(snap.get("forecasts", []))
        series = list(snap.get("forecast_series", []))
        vendor_summary = list(snap.get("vendor_summary", []))

        target_vid: int | None = None
        if taxi_type_param is not None and str(taxi_type_param).strip().lower() not in ("", "all"):
            clean_type = str(taxi_type_param).strip().lower()
            matched = next(
                (int(r["vendorid"]) for r in vendor_summary if str(r.get("taxi_type") or "").lower() == clean_type),
                None,
            )
            if matched is not None:
                target_vid = matched
            elif clean_type in TAXI_TYPE_SEGMENT_IDS:
                target_vid = TAXI_TYPE_SEGMENT_IDS[clean_type]
            else:
                raise ValueError(f"Unsupported taxi_type '{taxi_type_param}'. Expected 'yellow', 'green', or 'all'.")
        elif vendor_param is not None and str(vendor_param).strip().lower() not in ("", "all"):
            low_vendor = str(vendor_param).strip().lower()
            target_vid = TAXI_TYPE_SEGMENT_IDS[low_vendor] if low_vendor in TAXI_TYPE_SEGMENT_IDS else int(vendor_param)

        if target_vid is not None:
            forecasts = [r for r in forecasts if int(r.get("vendorid", -99)) == target_vid]
            series = [r for r in series if int(r.get("vendorid", -99)) == target_vid]
            vendor_summary = [r for r in vendor_summary if int(r.get("vendorid", -99)) == target_vid]

        if metric_param and str(metric_param).strip() not in ("", "all"):
            series = [r for r in series if r.get("metric_name") == metric_param]

        if horizon_param:
            h_days = max(1, min(int(horizon_param), 30))
            dates_future = sorted({r["forecast_date"] for r in forecasts})[:h_days]
            allowed_dates = set(dates_future)
            forecasts = [r for r in forecasts if r["forecast_date"] in allowed_dates]
            series = [
                r for r in series
                if r.get("record_type") != "forecast" or r.get("forecast_date") in allowed_dates
            ]
            snap["forecast_horizon_days"] = h_days

        snap["vendor_summary"] = vendor_summary
        snap["forecasts"] = forecasts
        snap["forecast_series"] = series
        return _json_response(snap)
    except ValueError as ve:
        return _json_response({"error": f"Invalid query parameter: {ve}"}, status_code=400)
    except Exception:
        logger.exception("Failed serving /api/forecast")
        return _json_response({"error": "Internal forecast serving failure."}, status_code=500)


@app.route(route="routes", methods=["GET", "OPTIONS"])
def get_routes(req: func.HttpRequest) -> func.HttpResponse:
    """Return historical hot/quiet OD route rankings (`Rame` / `Sepi`) and average distance."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_published_snapshot()
        snap = cache["snapshot"]
        routes_info = snap.get("routes", {})
        tier = (req.params.get("tier") or "all").strip().lower()
        limit = max(1, min(int(req.params.get("limit", "12")), 100))

        rame = list(routes_info.get("top_routes_rame", []))[:limit]
        sepi = list(routes_info.get("top_routes_sepi", []))[:limit]
        if tier == "rame":
            sepi = []
        elif tier == "sepi":
            rame = []

        centroids = _load_zones_centroids()
        if centroids:
            rame = _enrich_routes_with_coords(rame, centroids)
            sepi = _enrich_routes_with_coords(sepi, centroids)

        return _json_response(
            {
                "generated_at_utc": snap.get("generated_at_utc"),
                "date_range": snap.get("date_range"),
                "classification_type": routes_info.get("classification_type", "historical_ranking"),
                "top_routes_rame": rame,
                "top_routes_sepi": sepi,
            }
        )
    except Exception:
        logger.exception("Failed serving /api/routes")
        return _json_response({"error": "Internal routes serving failure."}, status_code=500)


@app.route(route="demand", methods=["GET", "OPTIONS"])
def get_demand(req: func.HttpRequest) -> func.HttpResponse:
    """Return hourly & weekday/weekend demand profile from snapshot (or filtered Gold Parquet)."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_published_snapshot()
        snap = cache["snapshot"]
        profile = list(snap.get("hourly_passenger_profile", []))

        day_type = (req.params.get("day_type") or "all").strip().lower()
        if day_type == "weekday":
            profile = [r for r in profile if int(r.get("is_weekend", 0)) == 0]
        elif day_type == "weekend":
            profile = [r for r in profile if int(r.get("is_weekend", 0)) == 1]

        date_filter = req.params.get("date")
        zone_filter = req.params.get("pulocationid")
        if date_filter or zone_filter:
            df_hr = _read_bulk_parquet(BULK_DATASET_BLOBS["hourly_demand"])
            if date_filter:
                df_hr = df_hr[df_hr["pickup_date"].astype(str) == str(date_filter)]
            if zone_filter:
                df_hr = df_hr[df_hr["pulocationid"].astype(int) == int(zone_filter)]
            detail_records = json.loads(df_hr.head(500).to_json(orient="records"))
        else:
            detail_records = None

        return _json_response(
            {
                "generated_at_utc": snap.get("generated_at_utc"),
                "date_range": snap.get("date_range"),
                "hourly_passenger_profile": profile,
                "zone_date_detail": detail_records,
            }
        )
    except Exception:
        logger.exception("Failed serving /api/demand")
        return _json_response({"error": "Internal demand serving failure."}, status_code=500)


@app.route(route="auth/register", methods=["POST", "OPTIONS"])
def register_bulk_access(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    allowed, retry_after = _REGISTER_LIMITER.allow(_client_ip(req))
    if not allowed:
        headers = {**_cors_headers(), "Retry-After": str(retry_after)}
        return func.HttpResponse(
            body=json.dumps({"error": f"Terlalu banyak permintaan registrasi. Coba lagi dalam {retry_after} detik."}),
            status_code=429,
            mimetype="application/json",
            headers=headers,
        )
    try:
        payload = req.get_json()
    except ValueError:
        return _json_response({"error": "Body registrasi harus berupa JSON yang valid."}, status_code=400)

    try:
        ttl = int(payload.get("ttl_seconds", MAX_ACCESS_TTL_SECONDS))
        token, claims = issue_access_token(
            name=payload.get("name", ""),
            email=payload.get("email", ""),
            organization=payload.get("organization", ""),
            purpose=payload.get("purpose", "analytics"),
            ttl_seconds=ttl,
        )
    except (ValueError, TypeError) as ve:
        return _json_response({"error": str(ve)}, status_code=400)

    return _json_response(
        {
            "status": "registered",
            "token_type": "Bearer",
            "access_token": token,
            "max_access_hours": 12,
            "expires_in_seconds": claims["exp"] - claims["iat"],
            "expires_at_utc": datetime.fromtimestamp(claims["exp"], tz=timezone.utc).isoformat(),
            "user": {"name": claims["name"], "email": claims["email"], "org": claims["org"]},
        },
        status_code=201,
    )


@app.route(route="auth/verify", methods=["GET", "OPTIONS"])
def verify_bulk_access(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    raw_auth = req.headers.get("Authorization")
    try:
        claims = verify_access_token(raw_auth)
    except PermissionError as pe:
        return _json_response({"valid": False, "error": str(pe)}, status_code=401)
    return _json_response(
        {
            "valid": True,
            "max_access_hours": 12,
            "remaining_seconds": claims["remaining_seconds"],
            "expires_at_utc": datetime.fromtimestamp(claims["exp"], tz=timezone.utc).isoformat(),
            "user": {"name": claims["name"], "email": claims["email"], "org": claims["org"]},
        }
    )


@app.route(route="auth/revoke", methods=["POST", "OPTIONS"])
def revoke_bulk_access(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    headers_map = getattr(req, "headers", None) or {}
    raw_auth = headers_map.get("Authorization")
    try:
        claims = verify_access_token(raw_auth)
    except PermissionError as pe:
        return _json_response({"revoked": False, "error": str(pe)}, status_code=401)
    revoke_token_jti(claims.get("jti", ""), int(claims.get("exp", 0)))
    return _json_response({"revoked": True, "jti": claims.get("jti")})


@app.route(route="bulk/export", methods=["GET", "OPTIONS"])
def bulk_data_export(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)

    allowed, retry_after = _BULK_LIMITER.allow(_client_ip(req))
    if not allowed:
        headers = {**_cors_headers(), "Retry-After": str(retry_after)}
        return func.HttpResponse(
            body=json.dumps({"error": f"Batas rate limit ekspor terlampaui. Coba lagi dalam {retry_after} detik."}),
            status_code=429,
            mimetype="application/json",
            headers=headers,
        )

    raw_auth = req.headers.get("Authorization")
    try:
        claims = verify_access_token(raw_auth)
    except PermissionError as pe:
        return _json_response(
            {"error": str(pe), "register_endpoint": "/api/auth/register", "max_access_hours": 12},
            status_code=401,
        )

    dataset = (req.params.get("dataset") or "daily_corporate_argo").strip()
    if dataset not in BULK_DATASET_BLOBS:
        return _json_response(
            {"error": f"Dataset tidak dikenal: {dataset}", "available_datasets": sorted(BULK_DATASET_BLOBS)},
            status_code=400,
        )

    try:
        limit = max(1, min(int(req.params.get("limit", "500")), 5000))
        offset = max(0, int(req.params.get("offset", "0")))
    except ValueError:
        return _json_response({"error": "`limit` dan `offset` harus berupa bilangan bulat."}, status_code=400)

    fmt = (req.params.get("format") or "json").strip().lower()
    if fmt not in ("json", "csv"):
        return _json_response({"error": "`format` harus `json` atau `csv`."}, status_code=400)

    try:
        sliced, total_rows = _read_bulk_parquet_slice(BULK_DATASET_BLOBS[dataset], offset=offset, limit=limit)
    except Exception:
        logger.exception(f"Bulk export read failed for {dataset}")
        return _json_response({"error": f"Gagal membaca dataset {dataset}."}, status_code=500)

    if fmt == "csv":
        return _csv_response(sliced.to_csv(index=False), f"{dataset}_{offset}_{offset + len(sliced)}.csv")

    clean_records = json.loads(sliced.to_json(orient="records", date_format="iso"))
    return _json_response(
        {
            "dataset": dataset,
            "total_rows": total_rows,
            "offset": offset,
            "limit": limit,
            "returned_rows": len(clean_records),
            "remaining_access_seconds": claims["remaining_seconds"],
            "rows": clean_records,
        }
    )
