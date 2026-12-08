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
    GREEN_TAXI_RAW_SUBDIR,
    MAX_RETRIES,
    MIN_BRONZE_SOURCE_ROWS,
    MULTI_YEAR_BASELINE_END,
    MULTI_YEAR_DEFAULT_START,
    MULTI_YEAR_REPLAY_END,
    RAW_COLUMN_ALIASES,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    REQUIRED_RAW_TRIP_COLUMNS,
    RETRY_DELAY_SECONDS,
    SAMPLE_DATA_DIR,
    TAXI_TYPES,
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


def _parse_ym(ym: str) -> tuple[int, int]:
    """Parse 'YYYY-MM' into validated (year, month)."""
    raw = str(ym or "").strip()
    parts = raw.split("-")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(f"Expected YYYY-MM format, got {ym!r}")
    year, month = int(parts[0]), int(parts[1])
    if year < 2009 or month < 1 or month > 12:
        raise ValueError(f"Invalid year-month {ym!r}")
    return year, month


def _format_ym(year: int, month: int) -> str:
    return f"{int(year):04d}-{int(month):02d}"


def next_year_month(ym: str) -> str:
    """Return the calendar month immediately following YYYY-MM (handles Dec -> Jan)."""
    year, month = _parse_ym(ym)
    if month == 12:
        return _format_ym(year + 1, 1)
    return _format_ym(year, month + 1)


def iter_year_months(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    """Return inclusive chronological list of (year, month) pairs from start_ym to end_ym."""
    sy, sm = _parse_ym(start_ym)
    ey, em = _parse_ym(end_ym)
    if (sy, sm) > (ey, em):
        raise ValueError(f"start_ym ({start_ym}) must be <= end_ym ({end_ym})")
    out: list[tuple[int, int]] = []
    cy, cm = sy, sm
    while (cy, cm) <= (ey, em):
        out.append((cy, cm))
        if cm == 12:
            cy += 1
            cm = 1
        else:
            cm += 1
    return out


def _normalize_taxi_types(taxi_types: tuple[str, ...] | list[str] | str | None) -> list[str]:
    if taxi_types is None:
        return list(TAXI_TYPES)
    raw_items = taxi_types.split(",") if isinstance(taxi_types, str) else list(taxi_types)
    out: list[str] = []
    for item in raw_items:
        t = str(item).strip().lower()
        if not t:
            continue
        if t not in TAXI_TYPES:
            raise ValueError(f"Unsupported taxi_type {t!r}; expected one of {TAXI_TYPES}.")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("At least one taxi_type ('yellow' or 'green') must be selected.")
    return out


def _check_single_tlc_month(
    year: int,
    month: int,
    taxi_type: str = "yellow",
    base_url: str = TLC_PARQUET_BASE_URL,
    timeout: int = 15,
) -> bool:
    if month < 1 or month > 12:
        return False
    clean_type = str(taxi_type).strip().lower()
    filename = f"{clean_type}_tripdata_{int(year):04d}-{int(month):02d}.parquet"
    url = f"{base_url.rstrip('/')}/{filename}"
    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def check_tlc_month_available(
    year: int,
    month: int,
    taxi_type: str = "yellow",
    taxi_types: tuple[str, ...] | list[str] | None = None,
    base_url: str = TLC_PARQUET_BASE_URL,
    timeout: int = 15,
) -> bool:
    """Lightweight HTTP HEAD probe to detect newly published NYC TLC monthly Parquet files."""
    if taxi_types is not None:
        return all(
            _check_single_tlc_month(year, month, taxi_type=t, base_url=base_url, timeout=timeout)
            for t in _normalize_taxi_types(taxi_types)
        )
    return _check_single_tlc_month(year, month, taxi_type=taxi_type, base_url=base_url, timeout=timeout)


def validate_bronze_gate(
    bronze_source_rows: int,
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    expected_months: list[int] | None = None,
    landed_months: list[int] | None = None,
    expected_partitions: list[str] | None = None,
    landed_partitions: list[str] | None = None,
) -> dict:
    """Bronze Quality Gate: requires >= `min_bronze_source_rows` raw rows and complete partitions."""
    if expected_partitions is not None and landed_partitions is not None:
        missing_parts = sorted(set(expected_partitions) - set(landed_partitions))
        if missing_parts:
            raise RuntimeError(f"Bronze partition completeness gate FAILED: missing partitions {missing_parts}")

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


def _bronze_tlc_file_spec(
    out_raw: Path,
    year: int,
    month: int,
    taxi_type: str,
) -> tuple[str, Path, set[str]]:
    clean_type = str(taxi_type or "yellow").strip().lower()
    if clean_type not in TAXI_TYPES:
        raise ValueError(f"Unsupported taxi_type {clean_type!r}")
    filename = f"{clean_type}_tripdata_{year:04d}-{month:02d}.parquet"
    subdir = "tlc_trips" if clean_type == "yellow" else GREEN_TAXI_RAW_SUBDIR
    dest_file = out_raw / subdir / f"year={year}" / f"month={month:02d}" / filename
    req_cols = set(REQUIRED_RAW_TRIP_COLUMNS)
    if clean_type == "green":
        req_cols = req_cols - {"airport_fee"}
    return filename, dest_file, req_cols


def _canonical_parquet_cols(names: list[str]) -> set[str]:
    out = set()
    for name in names:
        clean = str(name).lower().strip()
        out.add(RAW_COLUMN_ALIASES.get(clean, clean))
    return out


def _land_tlc_month_parquet(
    year: int,
    month: int,
    base_url: str,
    out_raw: Path,
    skip_existing: bool = True,
    taxi_type: str = "yellow",
) -> dict:
    """Download (or reuse validated) raw monthly NYC TLC Parquet file untouched."""
    clean_type = str(taxi_type or "yellow").strip().lower()
    filename, dest_file, required_cols = _bronze_tlc_file_spec(out_raw, year, month, clean_type)
    url = f"{base_url.rstrip('/')}/{filename}"

    need_download = True
    if skip_existing and dest_file.exists() and dest_file.stat().st_size > 0:
        try:
            pf = pq.ParquetFile(dest_file)
            schema_cols = _canonical_parquet_cols(pf.schema_arrow.names)
            if not (required_cols - schema_cols):
                need_download = False
        except Exception:
            need_download = True

    if need_download:
        logger.info(f"[{year}-{month:02d}][{clean_type}] Landing raw TLC Parquet -> {dest_file}")
        _download_binary_file(url, dest_file)
    else:
        logger.info(f"[{year}-{month:02d}][{clean_type}] Reusing validated Bronze Parquet -> {dest_file}")

    pf = pq.ParquetFile(dest_file)
    month_rows = int(pf.metadata.num_rows)
    schema_cols = _canonical_parquet_cols(pf.schema_arrow.names)
    missing_cols = sorted(required_cols - schema_cols)
    if missing_cols:
        raise RuntimeError(f"TLC Parquet {filename} missing required raw columns: {missing_cols}")

    ym_str = _format_ym(year, month)
    return {
        "year": int(year),
        "month": int(month),
        "taxi_type": clean_type,
        "year_month": ym_str,
        "partition": f"{ym_str}:{clean_type}",
        "source_url": url,
        "local_path": str(dest_file),
        "raw_row_count": month_rows,
        "size_bytes": int(dest_file.stat().st_size),
        "sha256": _file_sha256(dest_file),
        "reused_existing": not need_download,
    }


def ingest_tlc_range_parquet(
    start_ym: str = MULTI_YEAR_DEFAULT_START,
    end_ym: str = MULTI_YEAR_BASELINE_END,
    year_months: list[tuple[int, int]] | None = None,
    taxi_types: tuple[str, ...] | list[str] | str = TAXI_TYPES,
    base_url: str = TLC_PARQUET_BASE_URL,
    raw_root: Path | None = None,
    run_id: str | None = None,
    data_mode: str = "historical_replay",
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    include_socrata_csv: bool = False,
    socrata_endpoint_url: str = TRIPS_ENDPOINT_2024,
    socrata_limit: int = 5000,
    skip_existing: bool = True,
) -> dict:
    """
    Land raw monthly NYC TLC Parquet files across a multi-year range into Bronze
    (`tlc_trips` for Yellow, `tlc_green_trips` for Green) without cleaning or aggregation.
    """
    targets = sorted(dict.fromkeys(year_months)) if year_months else iter_year_months(start_ym, end_ym)
    if not targets:
        raise ValueError("year_months must contain at least one (year, month) tuple.")
    for y, m in targets:
        if m < 1 or m > 12:
            raise ValueError(f"Month must be within 1..12, got {(y, m)}")

    norm_types = _normalize_taxi_types(taxi_types)
    run_id = run_id or generate_run_id()
    out_raw = raw_root or RAW_DATA_DIR
    tlc_root = out_raw / "tlc_trips"
    manifests_dir = out_raw / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    tlc_files: list[dict] = []
    total_raw_rows = 0
    landed_partitions: list[str] = []

    for y, m in targets:
        for t_type in norm_types:
            file_meta = _land_tlc_month_parquet(
                y,
                m,
                base_url=base_url,
                out_raw=out_raw,
                skip_existing=skip_existing,
                taxi_type=t_type,
            )
            total_raw_rows += file_meta["raw_row_count"]
            landed_partitions.append(file_meta["partition"])
            tlc_files.append(file_meta)

    socrata_batches: list[dict] = []
    if include_socrata_csv:
        sy, sm = targets[-1]
        start_dt = f"{sy:04d}-{sm:02d}-01T00:00:00"
        end_dt = f"{sy + 1:04d}-01-01T00:00:00" if sm == 12 else f"{sy:04d}-{sm + 1:02d}-01T00:00:00"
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
    expected_partitions = [f"{_format_ym(y, m)}:{t}" for y, m in targets for t in norm_types]
    gate_result = validate_bronze_gate(
        bronze_source_rows=total_raw_rows,
        min_bronze_source_rows=min_bronze_source_rows,
        expected_partitions=expected_partitions,
        landed_partitions=landed_partitions,
    )

    years = sorted({y for y, _ in targets})
    start_watermark = _format_ym(*targets[0])
    source_watermark = _format_ym(*targets[-1])
    manifest = {
        "run_id": run_id,
        "data_mode": data_mode,
        "years": years,
        "year": years[-1],
        "taxi_types": norm_types,
        "start_watermark": start_watermark,
        "source_watermark": source_watermark,
        "partitions": [_format_ym(y, m) for y, m in targets],
        "partition_details": expected_partitions,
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


def ingest_tlc_year_parquet(
    year: int = DEFAULT_INGEST_YEAR,
    months: list[int] | None = None,
    taxi_types: tuple[str, ...] | list[str] | str = ("yellow",),
    base_url: str = TLC_PARQUET_BASE_URL,
    raw_root: Path | None = None,
    run_id: str | None = None,
    data_mode: str = "production",
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    include_socrata_csv: bool = False,
    socrata_endpoint_url: str = TRIPS_ENDPOINT_2024,
    socrata_limit: int = 5000,
    skip_existing: bool = False,
) -> dict:
    """
    Land raw monthly NYC TLC Parquet files for a single year into Bronze without cleaning,
    sampling, vendor imputation, or aggregation.
    """
    target_months = months or list(range(1, 13))
    if any(m < 1 or m > 12 for m in target_months):
        raise ValueError(f"months must contain values in 1..12, got {target_months}")

    res = ingest_tlc_range_parquet(
        year_months=[(int(year), int(m)) for m in target_months],
        taxi_types=taxi_types,
        base_url=base_url,
        raw_root=raw_root,
        run_id=run_id,
        data_mode=data_mode,
        min_bronze_source_rows=min_bronze_source_rows,
        include_socrata_csv=include_socrata_csv,
        socrata_endpoint_url=socrata_endpoint_url,
        socrata_limit=socrata_limit,
        skip_existing=skip_existing,
    )
    out_raw = raw_root or RAW_DATA_DIR
    res["manifest"]["months"] = list(target_months)
    res["tlc_root"] = str(out_raw / "tlc_trips" / f"year={int(year)}")
    Path(res["manifest_path"]).write_text(json.dumps(res["manifest"], indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Historical Replay Cursor Helpers (Single-Year Legacy + Multi-Year Monthly)
# ---------------------------------------------------------------------------
def load_replay_cursor(
    cursor_path: Path,
    default_year: int = DEFAULT_INGEST_YEAR,
    initial_end_month: int = 8,
    start_watermark: str | None = None,
    initial_end_watermark: str | None = None,
    max_watermark: str | None = None,
    allow_live_advance: bool = True,
) -> dict:
    if cursor_path.exists():
        return json.loads(cursor_path.read_text(encoding="utf-8"))

    if start_watermark or initial_end_watermark or max_watermark:
        start_wm = start_watermark or MULTI_YEAR_DEFAULT_START
        init_end_wm = initial_end_watermark or MULTI_YEAR_BASELINE_END
        max_wm = max_watermark or MULTI_YEAR_REPLAY_END
        end_y, end_m = _parse_ym(init_end_wm)
        return {
            "cursor_mode": "multi_year",
            "start_watermark": start_wm,
            "initial_end_watermark": init_end_wm,
            "current_end_watermark": init_end_wm,
            "max_watermark": max_wm,
            "year": end_y,
            "current_end_month": end_m,
            "allow_live_advance": bool(allow_live_advance),
            "last_committed_run_id": None,
            "last_committed_watermark": None,
            "completed_cycles": 0,
        }

    return {
        "year": int(default_year),
        "current_end_month": int(initial_end_month),
        "max_month": 12,
        "last_committed_run_id": None,
        "last_committed_watermark": None,
        "completed_cycles": 0,
    }


def load_multiyear_replay_cursor(
    cursor_path: Path,
    start_watermark: str = MULTI_YEAR_DEFAULT_START,
    initial_end_watermark: str = MULTI_YEAR_BASELINE_END,
    max_watermark: str = MULTI_YEAR_REPLAY_END,
    allow_live_advance: bool = True,
) -> dict:
    """Load or initialize multi-year replay cursor reserving recent months for retraining."""
    return load_replay_cursor(
        cursor_path=cursor_path,
        start_watermark=start_watermark,
        initial_end_watermark=initial_end_watermark,
        max_watermark=max_watermark,
        allow_live_advance=allow_live_advance,
    )


def resolve_replay_window(cursor: dict, probe_month_fn=None) -> dict:
    """Compute next target replay window without mutating or committing the cursor."""
    is_multi = any(
        k in cursor for k in ("start_watermark", "initial_end_watermark", "current_end_watermark", "max_watermark")
    )
    if not is_multi:
        year = int(cursor["year"])
        last_wm = cursor.get("last_committed_watermark")
        cur_end = int(cursor["current_end_month"])
        max_m = int(cursor.get("max_month", 12))

        target_end = cur_end if last_wm is None else min(max_m, cur_end + 1)
        return {
            "year": year,
            "months": list(range(1, target_end + 1)),
            "target_end_month": target_end,
            "target_watermark": f"{year}-{target_end:02d}",
            "is_exhausted": (last_wm == f"{year}-{max_m:02d}"),
        }

    start_wm = cursor.get("start_watermark", MULTI_YEAR_DEFAULT_START)
    init_end_wm = cursor.get("initial_end_watermark") or cursor.get("current_end_watermark") or MULTI_YEAR_BASELINE_END
    max_wm = cursor.get("max_watermark", MULTI_YEAR_REPLAY_END)
    last_wm = cursor.get("last_committed_watermark") or None

    if last_wm is None:
        target_wm = init_end_wm
        action = "initial_baseline"
        has_new_data = True
        incremental_ym = None
    elif _parse_ym(last_wm) < _parse_ym(max_wm):
        target_wm = next_year_month(last_wm)
        action = "replay_retrain_step"
        has_new_data = True
        incremental_ym = _parse_ym(target_wm)
    else:
        candidate_wm = next_year_month(last_wm)
        cy, cm = _parse_ym(candidate_wm)
        allow_live = bool(cursor.get("allow_live_advance", True))
        target_types = _normalize_taxi_types(cursor.get("taxi_types", TAXI_TYPES))
        default_probe = (
            (lambda y, m: check_tlc_month_available(y, m, taxi_types=target_types))
            if allow_live
            else (lambda _y, _m: False)
        )
        probe_fn = probe_month_fn or default_probe
        if probe_fn(cy, cm):
            target_wm = candidate_wm
            action = "live_monthly_update"
            has_new_data = True
            incremental_ym = (cy, cm)
        else:
            target_wm = last_wm
            action = "no_new_data"
            has_new_data = False
            incremental_ym = None

    y_m_list = iter_year_months(start_wm, target_wm) if has_new_data else []
    ty, tm = _parse_ym(target_wm)
    reserved_remaining = (
        len(iter_year_months(next_year_month(target_wm), max_wm))
        if _parse_ym(target_wm) < _parse_ym(max_wm)
        else 0
    )

    return {
        "cursor_mode": "multi_year",
        "action": action,
        "has_new_data": has_new_data,
        "should_skip": not has_new_data,
        "start_watermark": start_wm,
        "target_watermark": target_wm,
        "year": ty,
        "target_end_month": tm,
        "years": sorted({y for y, _ in y_m_list}),
        "year_months": y_m_list,
        "incremental_year_month": incremental_ym,
        "reserved_retrain_months_remaining": reserved_remaining,
        "is_exhausted": (not has_new_data and _parse_ym(last_wm or init_end_wm) >= _parse_ym(max_wm)),
    }


def commit_replay_cursor(
    cursor_path: Path,
    cursor: dict,
    run_id: str,
    target_end_month: int | None = None,
    target_watermark: str | None = None,
) -> dict:
    """Persist updated historical replay cursor ONLY after the entire pipeline succeeds."""
    is_multi = bool(target_watermark) or any(
        k in cursor for k in ("start_watermark", "initial_end_watermark", "current_end_watermark", "max_watermark")
    )
    if is_multi:
        wm = target_watermark or _format_ym(int(cursor["year"]), int(target_end_month or cursor["current_end_month"]))
        ty, tm = _parse_ym(wm)
        updated = {
            **cursor,
            "cursor_mode": "multi_year",
            "year": ty,
            "current_end_month": tm,
            "current_end_watermark": wm,
            "last_committed_run_id": str(run_id),
            "last_committed_watermark": wm,
            "completed_cycles": int(cursor.get("completed_cycles", 0)) + 1,
            "committed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    else:
        if target_end_month is None:
            raise ValueError("target_end_month is required for single-year cursor commits.")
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
