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
    from scoring_core import score_single_trip, zones_df_to_lookup
except ImportError:
    from azure_function.scoring_core import score_single_trip, zones_df_to_lookup

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)
logger = logging.getLogger("func-nyctaxi-predict")

# Variabel global modul: diunduh & dimuat 1x saat worker cold start (hemat latency & memori)
_RUNTIME_CACHE: dict = {
    "loaded": False,
    "model": None,
    "preprocessor": None,
    "metadata": None,
    "zones_lookup": None,
    "zones_list": None,
    "blob_service_client": None,
    "model_etag": None,
    "last_etag_check": 0.0,
    "reload_count": 0,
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
    """Muat model & zona sekali saat cold start, dan hot-reload otomatis jika ETag model berubah."""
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
        _RUNTIME_CACHE["last_etag_check"] = now_mono
        if not latest_etag or latest_etag == _RUNTIME_CACHE["model_etag"]:
            return _RUNTIME_CACHE
        logger.info(f"Model baru terdeteksi di Storage (ETag {latest_etag}), melakukan hot-reload...")

    model_etag = None
    if local_dir and Path(local_dir).exists():
        base = Path(local_dir)
        logger.info(f"Loading model artifacts from local directory: {base}")
        with open(base / "model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(base / "preprocessing.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        metadata = json.loads((base / "model_metadata.json").read_text(encoding="utf-8"))
        zones_df = pd.read_parquet(base / "zones_lookup.parquet")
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

    zones_lookup = zones_df_to_lookup(zones_df)
    zones_list = sorted(
        [
            {"locationid": z["locationid"], "zone": z["zone"], "borough": z["borough"]}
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
            "zones_lookup": zones_lookup,
            "zones_list": zones_list,
            "model_etag": model_etag,
            "last_etag_check": time.monotonic(),
            "reload_count": int(_RUNTIME_CACHE.get("reload_count", 0)) + 1,
        }
    )
    return _RUNTIME_CACHE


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
            "source_mode": "realtime_api",
        }
        blob_client = client.get_blob_client(container=container_name, blob=blob_path)
        blob_client.upload_blob(json.dumps(flat_log), overwrite=True)
        return blob_path
    except Exception as exc:
        logger.warning(f"Failed to persist realtime log to ADLS Gen2: {exc}")
        return f"log_error: {exc}"


def _json_response(body: dict | list, status_code: int = 200) -> func.HttpResponse:
    return func.HttpResponse(
        body=json.dumps(body, ensure_ascii=False),
        status_code=status_code,
        mimetype="application/json",
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        },
    )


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
