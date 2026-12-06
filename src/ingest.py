from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

from src.config import (
    BATCH_LIMIT,
    DEFAULT_INGEST_YEAR,
    MAX_RETRIES,
    MIN_BRONZE_SOURCE_ROWS,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    REQUIRED_RAW_TRIP_COLUMNS,
    RETRY_DELAY_SECONDS,
    SAMPLE_DATA_DIR,
    TLC_PARQUET_BASE_URL,
    TRIPS_ENDPOINT_2024,
    TRIPS_ENDPOINT_DEFAULT,
    ZONES_ENDPOINT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_binary_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return
        except Exception as exc:
            last_err = exc
            logger.warning(f"Download attempt {attempt}/{MAX_RETRIES} failed for {url}: {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_socrata_csv_batch(
    batch_number: int = 1,
    limit: int = BATCH_LIMIT,
    offset: int | None = None,
    use_fixture: bool = False,
    endpoint_url: str = TRIPS_ENDPOINT_DEFAULT,
    run_id: str | None = None,
    raw_root: Path | None = None,
    where_clause: str | None = None,
) -> dict:
    """
    Land raw Socrata CSV into Bronze (`raw/socrata_csv/run_id=<id>/batch=XXXX/trips_raw.csv`)
    without business filtering, sampling, or aggregation.
    """
    if batch_number < 1:
        raise ValueError(f"batch_number must be >= 1, got {batch_number}")
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    run_id = run_id or generate_run_id()
    if offset is None:
        offset = (batch_number - 1) * limit
    out_raw = raw_root or RAW_DATA_DIR

    batch_dir = out_raw / "socrata_csv" / f"run_id={run_id}" / f"batch={batch_number:04d}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    raw_csv_path = batch_dir / "trips_raw.csv"

    if use_fixture:
        fixture_file = SAMPLE_DATA_DIR / "sample_trips.csv"
        if not fixture_file.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_file}")
        payload = fixture_file.read_bytes()
        source_ref = "fixture"
    else:
        params: dict[str, str | int] = {
            "$limit": limit,
            "$offset": offset,
            "$order": ":id",
        }
        if where_clause:
            params["$where"] = where_clause
            params["$order"] = "tpep_pickup_datetime"

        token = os.getenv("SOCRATA_APP_TOKEN", "").strip()
        req_kwargs: dict = {"params": params, "timeout": REQUEST_TIMEOUT_SECONDS}
        if token:
            req_kwargs["headers"] = {"X-App-Token": token}

        last_error: Exception | None = None
        payload = b""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(endpoint_url, **req_kwargs)
                response.raise_for_status()
                payload = response.content
                if not payload.strip():
                    raise RuntimeError(f"Socrata returned empty CSV from {endpoint_url}")
                break
            except Exception as exc:
                last_error = exc
                logger.warning(f"Socrata CSV attempt {attempt}/{MAX_RETRIES} failed: {exc}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
        else:
            raise RuntimeError(f"Failed fetching Socrata CSV after {MAX_RETRIES} attempts: {last_error}")
        source_ref = endpoint_url

    raw_csv_path.write_bytes(payload)
    # Count CSV rows streaming without modifying payload
    df_header = pd.read_csv(BytesIO(payload), nrows=0)
    cols_lower = {str(c).lower().strip() for c in df_header.columns}
    missing = sorted(set(REQUIRED_RAW_TRIP_COLUMNS) - cols_lower)
    if missing:
        raise RuntimeError(f"Socrata CSV missing required raw columns: {missing}")

    row_count = max(0, sum(1 for _ in raw_csv_path.open("rb")) - 1)
    meta = {
        "run_id": run_id,
        "batch_number": batch_number,
        "limit": limit,
        "offset": offset,
        "source": source_ref,
        "format": "csv",
        "row_count": int(row_count),
        "size_bytes": int(raw_csv_path.stat().st_size),
        "sha256": _file_sha256(raw_csv_path),
        "local_path": str(raw_csv_path),
        "landed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (batch_dir / "batch_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(f"Landed raw Socrata CSV ({row_count:,} rows): {raw_csv_path}")
    return meta


def fetch_taxi_zones(use_fixture: bool = False, raw_root: Path | None = None) -> tuple[pd.DataFrame, Path]:
    """Land NYC Taxi Zone reference definitions into `raw/zones/zones_raw.json` untouched."""
    out_raw = raw_root or RAW_DATA_DIR
    zones_dir = out_raw / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    zones_raw_path = zones_dir / "zones_raw.json"

    if use_fixture:
        fixture_file = SAMPLE_DATA_DIR / "sample_zones.json"
        raw_bytes = fixture_file.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
        zones_raw_path.write_bytes(raw_bytes)
    else:
        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(ZONES_ENDPOINT, timeout=REQUEST_TIMEOUT_SECONDS)
                response.raise_for_status()
                data = response.json()
                zones_raw_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                break
            except Exception as exc:
                last_error = exc
                logger.warning(f"Zones attempt {attempt}/{MAX_RETRIES} failed: {exc}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
        else:
            raise RuntimeError(f"Failed fetching taxi zones: {last_error}")

    df_zones = pd.DataFrame(data)
    logger.info(f"Landed raw Taxi Zones ({len(df_zones)} entries): {zones_raw_path}")
    return df_zones, zones_raw_path


def validate_bronze_gate(
    bronze_source_rows: int,
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    expected_months: list[int] | None = None,
    landed_months: list[int] | None = None,
) -> dict:
    """Bronze Quality Gate: requires >= `min_bronze_source_rows` raw rows and complete partitions."""
    if expected_months is not None and landed_months is not None:
        missing_months = sorted(set(expected_months) - set(landed_months))
        if missing_months:
            raise RuntimeError(f"Bronze partition completeness gate FAILED: missing months {missing_months}")

    if int(bronze_source_rows) < int(min_bronze_source_rows):
        raise RuntimeError(
            f"Bronze volume gate FAILED: raw rows={bronze_source_rows:,} < required {min_bronze_source_rows:,}"
        )

    return {
        "bronze_status": "Succeeded",
        "bronze_source_rows": int(bronze_source_rows),
        "min_bronze_source_rows": int(min_bronze_source_rows),
        "gate_passed": True,
    }


def ingest_tlc_year_parquet(
    year: int = DEFAULT_INGEST_YEAR,
    months: list[int] | None = None,
    base_url: str = TLC_PARQUET_BASE_URL,
    raw_root: Path | None = None,
    run_id: str | None = None,
    data_mode: str = "production",
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    include_socrata_csv: bool = False,
    socrata_endpoint_url: str = TRIPS_ENDPOINT_2024,
    socrata_limit: int = 5000,
) -> dict:
    """
    Land raw monthly NYC TLC Parquet files directly into Bronze without cleaning,
    sampling, vendor imputation, or aggregation.

    Reads row counts purely from Parquet footer metadata (`pf.metadata.num_rows`).
    Optionally lands Socrata CSV into separate `raw/socrata_csv/` namespace for format conversion proof.
    """
    target_months = months or list(range(1, 13))
    if any(m < 1 or m > 12 for m in target_months):
        raise ValueError(f"months must contain values in 1..12, got {target_months}")

    run_id = run_id or generate_run_id()
    out_raw = raw_root or RAW_DATA_DIR
    tlc_root = out_raw / "tlc_trips" / f"year={year}"
    manifests_dir = out_raw / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    tlc_files: list[dict] = []
    total_raw_rows = 0
    landed_months: list[int] = []

    for m in target_months:
        filename = f"yellow_tripdata_{year}-{m:02d}.parquet"
        url = f"{base_url.rstrip('/')}/{filename}"
        month_dir = tlc_root / f"month={m:02d}"
        dest_file = month_dir / filename

        logger.info(f"[{year}-{m:02d}] Landing raw TLC Parquet -> {dest_file}")
        _download_binary_file(url, dest_file)

        pf = pq.ParquetFile(dest_file)
        month_rows = int(pf.metadata.num_rows)
        schema_cols = {name.lower().strip() for name in pf.schema_arrow.names}
        missing_cols = sorted(set(REQUIRED_RAW_TRIP_COLUMNS) - schema_cols)
        if missing_cols:
            raise RuntimeError(f"TLC Parquet {filename} missing required raw columns: {missing_cols}")

        total_raw_rows += month_rows
        landed_months.append(m)
        tlc_files.append(
            {
                "year": year,
                "month": m,
                "source_url": url,
                "local_path": str(dest_file),
                "raw_row_count": month_rows,
                "size_bytes": int(dest_file.stat().st_size),
                "sha256": _file_sha256(dest_file),
            }
        )

    socrata_batches: list[dict] = []
    if include_socrata_csv:
        first_m = target_months[0]
        start_dt = f"{year}-{first_m:02d}-01T00:00:00"
        end_dt = f"{year + 1}-01-01T00:00:00" if first_m == 12 else f"{year}-{first_m + 1:02d}-01T00:00:00"
        where = f"tpep_pickup_datetime >= '{start_dt}' AND tpep_pickup_datetime < '{end_dt}'"
        socrata_meta = fetch_socrata_csv_batch(
            batch_number=1,
            limit=socrata_limit,
            offset=0,
            use_fixture=False,
            endpoint_url=socrata_endpoint_url,
            run_id=run_id,
            raw_root=out_raw,
            where_clause=where,
        )
        socrata_batches.append(socrata_meta)

    _, zones_path = fetch_taxi_zones(use_fixture=False, raw_root=out_raw)
    gate_result = validate_bronze_gate(
        bronze_source_rows=total_raw_rows,
        min_bronze_source_rows=min_bronze_source_rows,
        expected_months=target_months,
        landed_months=landed_months,
    )

    watermark = f"{year}-{max(target_months):02d}"
    manifest = {
        "run_id": run_id,
        "data_mode": data_mode,
        "year": year,
        "months": target_months,
        "source_watermark": watermark,
        "primary_source": "tlc_cloudfront_parquet",
        "bronze_source_rows": int(total_raw_rows),
        "socrata_csv_rows": int(sum(b["row_count"] for b in socrata_batches)),
        "tlc_files": tlc_files,
        "socrata_csv_batches": socrata_batches,
        "zones_path": str(zones_path),
        "bronze_quality_gate": gate_result,
        "landed_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    manifest_path = manifests_dir / f"run_id={run_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "tlc_root": str(tlc_root),
        "zones_path": str(zones_path),
    }


# ---------------------------------------------------------------------------
# Historical Replay Cursor Helpers (Read by ADF Lookup, Committed Only on Full Success)
# ---------------------------------------------------------------------------
def load_replay_cursor(cursor_path: Path, default_year: int = DEFAULT_INGEST_YEAR, initial_end_month: int = 8) -> dict:
    if cursor_path.exists():
        return json.loads(cursor_path.read_text(encoding="utf-8"))
    return {
        "year": int(default_year),
        "current_end_month": int(initial_end_month),
        "max_month": 12,
        "last_committed_run_id": None,
        "last_committed_watermark": None,
        "completed_cycles": 0,
    }


def resolve_replay_window(cursor: dict) -> dict:
    """Compute next target replay months without mutating or committing the cursor."""
    year = int(cursor["year"])
    last_wm = cursor.get("last_committed_watermark")
    cur_end = int(cursor["current_end_month"])
    max_m = int(cursor.get("max_month", 12))

    if last_wm is None:
        target_end = cur_end
    else:
        target_end = min(max_m, cur_end + 1)

    return {
        "year": year,
        "months": list(range(1, target_end + 1)),
        "target_end_month": target_end,
        "target_watermark": f"{year}-{target_end:02d}",
        "is_exhausted": (last_wm == f"{year}-{max_m:02d}"),
    }


def commit_replay_cursor(cursor_path: Path, cursor: dict, run_id: str, target_end_month: int) -> dict:
    """Persist updated historical replay cursor ONLY after the entire pipeline succeeds."""
    year = int(cursor["year"])
    updated = {
        **cursor,
        "current_end_month": int(target_end_month),
        "last_committed_run_id": str(run_id),
        "last_committed_watermark": f"{year}-{int(target_end_month):02d}",
        "completed_cycles": int(cursor.get("completed_cycles", 0)) + 1,
        "committed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    cursor_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return updated
