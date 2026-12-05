"""
Azure Functions Python v2 Serverless Inference App (`func-nyctaxi-predict`).

Endpoints:
- GET  /api/health  : Cek status cold-start model Champion & jumlah zona
- GET  /api/zones   : Daftar zona NYC untuk dropdown UI Demo
- POST /api/predict : Prediksi tarif AI (Set C) + deteksi anomali ganda (Overcharge & Detour)
"""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import azure.functions as func
import pandas as pd
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

try:
    from auth_token import MAX_ACCESS_TTL_SECONDS, issue_access_token, verify_access_token
    from scoring_core import score_single_trip, zones_df_to_lookup
except ImportError:
    from azure_function.auth_token import MAX_ACCESS_TTL_SECONDS, issue_access_token, verify_access_token
    from azure_function.scoring_core import score_single_trip, zones_df_to_lookup

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)
logger = logging.getLogger("func-nyctaxi-predict")

# Variabel global modul: diunduh & dimuat 1x saat worker cold start (hemat latency & memori)
_RUNTIME_CACHE: dict = {
    "loaded": False,
    "model": None,
    "preprocessor": None,
    "metadata": None,
    "analytics_snapshot": None,
    "zones_lookup": None,
    "zones_list": None,
    "blob_service_client": None,
    "model_etag": None,
    "analytics_etag": None,
    "last_etag_check": 0.0,
    "reload_count": 0,
}
_BULK_DF_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_BULK_CACHE_TTL_SECONDS = 120.0

# Folder prefixes so both single-file and Spark `part-*` layouts are supported.
BULK_DATASET_BLOBS = {
    "daily_corporate_argo": "gold/daily_corporate_argo/",
    "corporate_forecast": "gold/corporate_forecast/",
    "od_route_summary": "gold/od_route_summary/",
    "hourly_demand": "gold/hourly_demand/",
    "anomaly_logs": "gold/anomaly_logs/batch/",
}


def _get_blob_client() -> BlobServiceClient | None:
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


def _load_runtime_artifacts() -> dict:
    """
    Muat model, zona, dan analytics snapshot saat cold start. Hot-reload otomatis
    ketika ETag `model_metadata.json` ATAU `analytics_snapshot.json` berubah,
    sehingga forecast terbaru langsung tersedia tanpa restart Function.
    """
    local_dir = os.getenv("LOCAL_MODEL_DIR")
    if _RUNTIME_CACHE["loaded"]:
        if local_dir or not _RUNTIME_CACHE.get("model_etag"):
            return _RUNTIME_CACHE

        ttl = float(os.getenv("MODEL_REFRESH_TTL_SECONDS", "60"))
        now_mono = time.monotonic()
        if (now_mono - float(_RUNTIME_CACHE.get("last_etag_check", 0.0))) < ttl:
            return _RUNTIME_CACHE

        container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
        prefix = os.getenv("MODEL_BLOB_PREFIX", "gold/models/production").rstrip("/")
        container = _get_blob_client().get_container_client(container_name)
        meta_blob = container.get_blob_client(f"{prefix}/model_metadata.json")
        latest_etag = str(getattr(meta_blob.get_blob_properties(), "etag", "") or "").strip('"')
        snap_blob = container.get_blob_client(f"{prefix}/analytics_snapshot.json")
        try:
            latest_snap_etag = str(getattr(snap_blob.get_blob_properties(), "etag", "") or "").strip('"')
        except Exception:
            latest_snap_etag = ""
        _RUNTIME_CACHE["last_etag_check"] = now_mono

        model_changed = bool(latest_etag) and latest_etag != _RUNTIME_CACHE.get("model_etag")
        snapshot_changed = bool(latest_snap_etag) and latest_snap_etag != _RUNTIME_CACHE.get("analytics_etag")
        snapshot_missing = _RUNTIME_CACHE.get("analytics_snapshot") is None and bool(latest_snap_etag)
        if not (model_changed or snapshot_changed or snapshot_missing):
            return _RUNTIME_CACHE
        logger.info(
            "Artefak baru terdeteksi (model_etag=%s, snapshot_etag=%s); melakukan hot-reload...",
            latest_etag,
            latest_snap_etag,
        )

    model_etag = None
    analytics_etag = None
    analytics_snapshot = None
    if local_dir and Path(local_dir).exists():
        base = Path(local_dir)
        logger.info(f"Loading model artifacts from local directory: {base}")
        with open(base / "model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(base / "preprocessing.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        metadata = json.loads((base / "model_metadata.json").read_text(encoding="utf-8"))
        zones_df = pd.read_parquet(base / "zones_lookup.parquet")
        snap_file = base / "analytics_snapshot.json"
        if snap_file.exists():
            analytics_snapshot = json.loads(snap_file.read_text(encoding="utf-8"))
            analytics_etag = "local"
    else:
        container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
        prefix = os.getenv("MODEL_BLOB_PREFIX", "gold/models/production").rstrip("/")
        client = _get_blob_client()
        container = client.get_container_client(container_name)
        logger.info(f"Loading model artifacts from az://{container_name}/{prefix}/")

        meta_blob = container.get_blob_client(f"{prefix}/model_metadata.json")
        model_etag = str(getattr(meta_blob.get_blob_properties(), "etag", "") or "").strip('"') or "loaded"
        model = pickle.loads(container.get_blob_client(f"{prefix}/model.pkl").download_blob().readall())
        preprocessor = pickle.loads(
            container.get_blob_client(f"{prefix}/preprocessing.pkl").download_blob().readall()
        )
        metadata = json.loads(meta_blob.download_blob().readall().decode("utf-8"))
        zones_bytes = container.get_blob_client(f"{prefix}/zones_lookup.parquet").download_blob().readall()
        zones_df = pd.read_parquet(BytesIO(zones_bytes))
        try:
            snap_blob = container.get_blob_client(f"{prefix}/analytics_snapshot.json")
            snap_props = snap_blob.get_blob_properties()
            analytics_etag = str(getattr(snap_props, "etag", "") or "").strip('"') or "loaded"
            analytics_snapshot = json.loads(snap_blob.download_blob().readall().decode("utf-8"))
        except Exception as exc:
            analytics_etag = None
            logger.warning(f"Optional analytics_snapshot.json not loaded: {exc}")

    zones_lookup = zones_df_to_lookup(zones_df)
    zones_list = sorted(
        [
            {
                "locationid": z["locationid"],
                "zone": z["zone"],
                "borough": z["borough"],
                "centroid_lat": z.get("centroid_lat"),
                "centroid_lon": z.get("centroid_lon"),
            }
            for z in zones_lookup.values()
        ],
        key=lambda item: (item["borough"], item["zone"]),
    )

    _RUNTIME_CACHE.update(
        {
            "loaded": True,
            "model": model,
            "preprocessor": preprocessor,
            "metadata": metadata,
            "analytics_snapshot": analytics_snapshot,
            "zones_lookup": zones_lookup,
            "zones_list": zones_list,
            "model_etag": model_etag,
            "analytics_etag": analytics_etag,
            "last_etag_check": time.monotonic(),
            "reload_count": int(_RUNTIME_CACHE.get("reload_count", 0)) + 1,
        }
    )
    return _RUNTIME_CACHE


def _persist_access_audit(event_type: str, payload: dict) -> str:
    """Catat registrasi dan konsumsi data besar (audit trail) ke gold/audit_logs/access/."""
    if os.getenv("DISABLE_AZURE_LOG_WRITE", "").lower() == "true":
        return "skipped_local_mode"
    try:
        container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
        client = _get_blob_client()
        now = datetime.now(timezone.utc)
        blob_path = f"gold/audit_logs/access/date={now:%Y-%m-%d}/{now:%H%M%S}_{event_type}_{uuid.uuid4().hex[:6]}.json"
        record = {"event_type": event_type, "timestamp_utc": now.isoformat(), **payload}
        client.get_blob_client(container=container_name, blob=blob_path).upload_blob(
            json.dumps(record), overwrite=True
        )
        return blob_path
    except Exception as exc:
        logger.warning(f"Failed writing access audit log: {exc}")
        return f"audit_error: {exc}"


def _persist_realtime_log(result: dict) -> str:
    """Simpan log inferensi real-time ke gold/anomaly_logs/realtime/ tanpa menggagalkan respons."""
    if os.getenv("DISABLE_AZURE_LOG_WRITE", "").lower() == "true":
        return "skipped_local_mode"

    try:
        container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
        client = _get_blob_client()
        now = datetime.now(timezone.utc)
        blob_path = f"gold/anomaly_logs/realtime/date={now:%Y-%m-%d}/{now:%H%M%S}_{uuid.uuid4().hex[:8]}.json"

        route = result["route"]
        metrics = result["trip_metrics"]
        eval_info = result["fare_evaluation"]
        flat_log = {
            "event_time": result["event_time"],
            "processing_time": result["processing_time"],
            "model_version": result["model_version"],
            "model_type": result["model_type"],
            "pulocationid": route["pulocationid"],
            "pu_zone": route["pu_zone"],
            "pu_borough": route["pu_borough"],
            "dolocationid": route["dolocationid"],
            "do_zone": route["do_zone"],
            "do_borough": route["do_borough"],
            "trip_distance": metrics["trip_distance_miles"],
            "haversine_distance_miles": metrics["haversine_distance_miles"],
            "trip_duration_minutes": metrics["trip_duration_minutes"],
            "is_airport_trip": int(metrics["is_airport_trip"]),
            "segment": eval_info["segment"],
            "actual_fare_usd": eval_info["actual_fare_usd"],
            "predicted_fare_usd": eval_info["predicted_fare_usd"],
            "residual_error_usd": eval_info["delta_tarif_usd"],
            "r_tarif_pct": eval_info["r_tarif_pct"],
            "z_tarif": eval_info["z_tarif"],
            "rho_detour": eval_info["rho_detour"],
            "is_overcharge": eval_info["is_overcharge"],
            "is_detour": eval_info["is_detour"],
            "anomaly_status": eval_info["anomaly_status"],
            "source_mode": "fare_prediction" if result.get("mode") == "fare_prediction" else "realtime_api",
        }
        blob_client = client.get_blob_client(container=container_name, blob=blob_path)
        blob_client.upload_blob(json.dumps(flat_log), overwrite=True)
        return blob_path
    except Exception as exc:
        logger.warning(f"Failed to persist realtime log to ADLS Gen2: {exc}")
        return f"log_error: {exc}"


def _cors_headers() -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization",
    }


def _json_safe(value):
    """Recursively replace non-finite floats with ``None`` so responses are strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _json_response(body: dict | list, status_code: int = 200) -> func.HttpResponse:
    # allow_nan=False guarantees browsers' JSON.parse() never receives bare NaN/Infinity.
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


@app.route(route="health", methods=["GET", "OPTIONS"])
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_runtime_artifacts()
        meta = cache["metadata"]
        return _json_response(
            {
                "status": "healthy",
                "model_version": meta.get("cycle_version"),
                "model_type": meta.get("model_type"),
                "feature_set": meta.get("feature_set"),
                "trained_at_utc": meta.get("trained_at_utc"),
                "trigger_event": meta.get("trigger_event"),
                "model_etag": cache.get("model_etag"),
                "reload_count": cache.get("reload_count"),
                "zones_loaded": len(cache["zones_lookup"]),
                "analytics_ready": cache.get("analytics_snapshot") is not None,
            }
        )
    except Exception as exc:
        logger.exception("Health check failed")
        return _json_response({"status": "unhealthy", "error": str(exc)}, status_code=500)


@app.route(route="zones", methods=["GET", "OPTIONS"])
def list_zones(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_runtime_artifacts()
        return _json_response({"count": len(cache["zones_list"]), "zones": cache["zones_list"]})
    except Exception as exc:
        logger.exception("Failed to list zones")
        return _json_response({"error": str(exc)}, status_code=500)


@app.route(route="predict", methods=["POST", "OPTIONS"])
def predict_anomaly(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)

    try:
        payload = req.get_json()
    except ValueError:
        return _json_response({"error": "Body request harus berupa JSON yang valid."}, status_code=400)

    try:
        cache = _load_runtime_artifacts()
        result = score_single_trip(
            payload=payload,
            model=cache["model"],
            preprocessor=cache["preprocessor"],
            metadata=cache["metadata"],
            zones_lookup=cache["zones_lookup"],
        )
    except ValueError as ve:
        return _json_response({"error": str(ve)}, status_code=400)
    except Exception as exc:
        logger.exception("Inference failed")
        return _json_response({"error": f"Internal inference error: {exc}"}, status_code=500)

    result["audit_log_blob"] = _persist_realtime_log(result)
    return _json_response(result, status_code=200)


@app.route(route="auth/register", methods=["POST", "OPTIONS"])
def register_bulk_access(req: func.HttpRequest) -> func.HttpResponse:
    """Registrasi akses konsumsi data jumlah besar (masa aktif token maksimal 12 jam)."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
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

    audit_blob = _persist_access_audit(
        "register",
        {"email": claims["email"], "name": claims["name"], "org": claims["org"], "exp": claims["exp"]},
    )
    return _json_response(
        {
            "status": "registered",
            "token_type": "Bearer",
            "access_token": token,
            "max_access_hours": 12,
            "expires_in_seconds": claims["exp"] - claims["iat"],
            "expires_at_utc": datetime.fromtimestamp(claims["exp"], tz=timezone.utc).isoformat(),
            "user": {"name": claims["name"], "email": claims["email"], "org": claims["org"]},
            "audit_log_blob": audit_blob,
        },
        status_code=201,
    )


@app.route(route="auth/verify", methods=["GET", "OPTIONS"])
def verify_bulk_access(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    raw_auth = req.headers.get("Authorization") or req.params.get("token")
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


@app.route(route="forecast", methods=["GET", "OPTIONS"])
def get_corporate_forecast(req: func.HttpRequest) -> func.HttpResponse:
    """Kembalikan ringkasan Forecasting Income, Penumpang, KM per Argo & Rute Rame/Sepi."""
    if req.method == "OPTIONS":
        return _json_response({}, 204)
    try:
        cache = _load_runtime_artifacts()
        snap = cache.get("analytics_snapshot")
        if not snap:
            return _json_response(
                {
                    "error": (
                        "Analytics snapshot belum tersedia di Storage. "
                        "Jalankan `ml.forecast_corporate` terlebih dahulu."
                    )
                },
                status_code=404,
            )
        return _json_response(snap)
    except Exception as exc:
        logger.exception("Failed to read corporate forecast snapshot")
        return _json_response({"error": str(exc)}, status_code=500)


def _read_bulk_parquet(blob_rel_path: str) -> pd.DataFrame:
    """
    Baca dataset Gold dari satu file ATAU banyak shard `part-*`.
    Mendukung layout yang ditulis `src.medallion` (single file) maupun Spark
    (`part-*.parquet`), baik di lokal (`LOCAL_GOLD_DIR`) maupun ADLS Gen2.
    """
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
        fallback_name = Path(blob_rel_path).name
        if fallback_name:
            fallback = Path(local_bulk_root) / fallback_name
            if fallback.is_file():
                return pd.read_parquet(fallback)
        raise FileNotFoundError(f"Bulk dataset not found locally: {candidate}")

    container_name = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
    cache_key = f"{container_name}:{blob_rel_path}"
    now_mono = time.monotonic()
    cached_item = _BULK_DF_CACHE.get(cache_key)
    if cached_item and (now_mono - cached_item[0]) < _BULK_CACHE_TTL_SECONDS:
        return cached_item[1]

    client = _get_blob_client()
    container = client.get_container_client(container_name)
    prefix = blob_rel_path.rstrip("/")

    if prefix.endswith(".parquet"):
        raw_bytes = container.get_blob_client(prefix).download_blob().readall()
        df_loaded = pd.read_parquet(BytesIO(raw_bytes))
    else:
        blob_names = [
            blob.name
            for blob in container.list_blobs(name_starts_with=f"{prefix}/")
            if blob.name.endswith(".parquet")
        ]
        if not blob_names:
            raw_bytes = container.get_blob_client(prefix).download_blob().readall()
            df_loaded = pd.read_parquet(BytesIO(raw_bytes))
        else:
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


@app.route(route="bulk/export", methods=["GET", "OPTIONS"])
def bulk_data_export(req: func.HttpRequest) -> func.HttpResponse:
    """
    Konsumsi dataset Gold dalam jumlah besar (WAJIB registrasi token Bearer, maksimal 12 jam).
    Query params:
      - dataset: daily_corporate_argo | corporate_forecast | od_route_summary | hourly_demand | anomaly_logs
      - limit  : 1..5000 (default 500)
      - offset : >=0 (default 0)
      - format : json | csv (default json)
    """
    if req.method == "OPTIONS":
        return _json_response({}, 204)

    raw_auth = req.headers.get("Authorization") or req.params.get("token")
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
        df = _read_bulk_parquet(BULK_DATASET_BLOBS[dataset])
    except Exception as exc:
        logger.exception(f"Bulk export read failed for {dataset}")
        return _json_response({"error": f"Gagal membaca dataset {dataset}: {exc}"}, status_code=500)

    total_rows = len(df)
    sliced = df.iloc[offset: offset + limit].copy()
    _persist_access_audit(
        "bulk_export",
        {
            "email": claims["email"],
            "dataset": dataset,
            "limit": limit,
            "offset": offset,
            "returned_rows": len(sliced),
            "format": fmt,
        },
    )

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
