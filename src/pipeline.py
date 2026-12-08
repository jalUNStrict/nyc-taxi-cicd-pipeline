from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from src.config import (
    AZURE_STORAGE_CONTAINER,
    BATCH_LIMIT,
    DEFAULT_INGEST_YEAR,
    GREEN_TAXI_RAW_SUBDIR,
    MIN_BRONZE_SOURCE_ROWS,
    MULTI_YEAR_BASELINE_END,
    MULTI_YEAR_DEFAULT_START,
    MULTI_YEAR_REPLAY_END,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPLAY_CURSOR_BLOB,
    SAMPLE_DATA_DIR,
    TAXI_TYPES,
    TRIPS_ENDPOINT_2024,
)
from src.ingest import (
    commit_replay_cursor,
    fetch_socrata_csv_batch,
    fetch_taxi_zones,
    generate_run_id,
    ingest_tlc_range_parquet,
    ingest_tlc_year_parquet,
    load_multiyear_replay_cursor,
    resolve_replay_window,
    validate_bronze_gate,
)
from src.upload_blob import get_blob_service_client, upload_directory_to_blob, upload_file_to_blob

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NYC-Taxi-Bronze-Pipeline")


def _parse_months(raw_months: str | None) -> list[int] | None:
    """Parse month specs such as '1..12', '1-8', or '1,2,3' into sorted ints."""
    if not raw_months or not str(raw_months).strip():
        return None
    months: list[int] = []
    for token in str(raw_months).split(","):
        part = token.strip()
        if not part:
            continue
        sep = ".." if ".." in part else ("-" if "-" in part else None)
        if sep:
            bounds = part.split(sep, 1)
            if len(bounds) != 2:
                raise ValueError(f"Invalid month range format: {part}")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end > 12 or start > end:
                raise ValueError(f"Month range must be within 1..12 (got {start}..{end})")
            months.extend(range(start, end + 1))
        else:
            val = int(part)
            if val < 1 or val > 12:
                raise ValueError(f"Month must be within 1..12 (got {val})")
            months.append(val)
    return sorted(dict.fromkeys(months)) if months else None


def _upload_bronze_result(res: dict, raw_root: Path) -> dict:
    manifest = res["manifest"]
    rid = manifest["run_id"]
    uploaded = 0
    for item in manifest["tlc_files"]:
        y = int(item["year"])
        m = int(item["month"])
        t_type = str(item.get("taxi_type", "yellow")).strip().lower()
        subdir = "tlc_trips" if t_type == "yellow" else GREEN_TAXI_RAW_SUBDIR
        src_path = Path(item["local_path"])
        ok = upload_file_to_blob(
            src_path,
            f"raw/{subdir}/year={y}/month={m:02d}/{src_path.name}",
            raise_on_error=True,
        )
        uploaded += int(ok)
    if manifest.get("socrata_csv_batches"):
        uploaded += upload_directory_to_blob(
            raw_root / "socrata_csv" / f"run_id={rid}",
            f"raw/socrata_csv/run_id={rid}",
            raise_on_error=True,
        )
    upload_file_to_blob(res["zones_path"], "raw/zones/zones_raw.json", raise_on_error=True)
    uploaded += 1
    upload_file_to_blob(res["manifest_path"], f"raw/manifests/run_id={rid}.json", raise_on_error=True)
    uploaded += 1
    return {"bronze_uploaded": True, "uploaded_files": uploaded}


def _sync_cursor_from_azure(cursor_path: Path, blob_path: str = REPLAY_CURSOR_BLOB) -> bool:
    """Download existing replay cursor from ADLS Gen2 if present; return False when absent."""
    container = os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    client = get_blob_service_client()
    blob_client = client.get_container_client(container).get_blob_client(blob_path)
    if not blob_client.exists():
        return False
    payload = blob_client.download_blob().readall().decode("utf-8")
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    cursor_path.write_text(payload, encoding="utf-8")
    return True


def run_fixture_bronze(raw_root: Path | None = None, run_id: str | None = None) -> dict:
    """Land offline fixture files into Bronze for local CI & parity testing (no cleaning in Bronze)."""
    run_id = run_id or generate_run_id()
    out_raw = raw_root or RAW_DATA_DIR
    meta = fetch_socrata_csv_batch(
        batch_number=1,
        limit=BATCH_LIMIT,
        use_fixture=True,
        run_id=run_id,
        raw_root=out_raw,
    )
    _, zones_path = fetch_taxi_zones(use_fixture=True, raw_root=out_raw)
    gate = validate_bronze_gate(
        bronze_source_rows=meta["row_count"],
        min_bronze_source_rows=1,
    )
    manifest = {
        "run_id": run_id,
        "mode": "fixture",
        "bronze_source_rows": meta["row_count"],
        "socrata_csv_batches": [meta],
        "zones_path": str(zones_path),
        "bronze_quality_gate": gate,
    }
    manifests_dir = out_raw / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / f"run_id={run_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary_file = PROCESSED_DATA_DIR / f"bronze_manifest_{run_id}.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": manifest, "manifest_path": str(manifest_path)}


def run_tlc_bronze_landing(
    year: int = DEFAULT_INGEST_YEAR,
    months: list[int] | None = None,
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    include_socrata_csv: bool = False,
    upload_azure: bool = False,
    run_id: str | None = None,
    data_mode: str = "production",
    raw_root: Path | None = None,
) -> dict:
    """Land single-year TLC monthly Parquet files and upload Bronze artifacts to ADLS Gen2 when requested."""
    out_raw = raw_root or RAW_DATA_DIR
    res = ingest_tlc_year_parquet(
        year=year,
        months=months,
        raw_root=out_raw,
        run_id=run_id,
        data_mode=data_mode,
        min_bronze_source_rows=min_bronze_source_rows,
        include_socrata_csv=include_socrata_csv,
        socrata_endpoint_url=TRIPS_ENDPOINT_2024,
    )
    upload_status = (
        _upload_bronze_result(res, out_raw) if upload_azure else {"bronze_uploaded": False, "uploaded_files": 0}
    )
    return {**res, "azure_upload_status": upload_status}


def run_multiyear_bronze_landing(
    start_ym: str = MULTI_YEAR_DEFAULT_START,
    end_ym: str = MULTI_YEAR_BASELINE_END,
    year_months: list[tuple[int, int]] | None = None,
    taxi_types: tuple[str, ...] | list[str] | str = TAXI_TYPES,
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    include_socrata_csv: bool = False,
    upload_azure: bool = False,
    run_id: str | None = None,
    data_mode: str = "historical_replay",
    raw_root: Path | None = None,
    skip_existing: bool = True,
) -> dict:
    """Land multi-year NYC TLC Yellow+Green Parquet partitions into Bronze (2022-01 .. 2026-10+ range)."""
    out_raw = raw_root or RAW_DATA_DIR
    res = ingest_tlc_range_parquet(
        start_ym=start_ym,
        end_ym=end_ym,
        year_months=year_months,
        taxi_types=taxi_types,
        raw_root=out_raw,
        run_id=run_id,
        data_mode=data_mode,
        min_bronze_source_rows=min_bronze_source_rows,
        include_socrata_csv=include_socrata_csv,
        socrata_endpoint_url=TRIPS_ENDPOINT_2024,
        skip_existing=skip_existing,
    )
    upload_status = (
        _upload_bronze_result(res, out_raw) if upload_azure else {"bronze_uploaded": False, "uploaded_files": 0}
    )
    return {**res, "azure_upload_status": upload_status}


def run_monthly_ingest_step(
    raw_root: Path | None = None,
    cursor_path: Path | None = None,
    start_ym: str = MULTI_YEAR_DEFAULT_START,
    initial_end_ym: str = MULTI_YEAR_BASELINE_END,
    max_watermark: str = MULTI_YEAR_REPLAY_END,
    taxi_types: tuple[str, ...] | list[str] | str = TAXI_TYPES,
    min_bronze_source_rows: int = MIN_BRONZE_SOURCE_ROWS,
    allow_live_advance: bool = True,
    incremental_only: bool = True,
    include_socrata_csv: bool = False,
    upload_azure: bool = False,
    sync_azure_cursor: bool = False,
    commit_cursor: bool = True,
    dry_run: bool = False,
    run_id: str | None = None,
    probe_month_fn=None,
) -> dict:
    """
    Execute one scheduled monthly ingestion/replay step:
    - Cycle 1 (initial): pulls baseline range (default 2022-01..2025-12 = 48 months),
      leaving 2026-01..2026-10 reserved for incremental retraining.
    - Cycles 2..N: advances +1 month through reserved retrain months, then probes live TLC CDN for newer releases.
    - Exits with status='no_new_data' when no newer month exists.
    """
    out_raw = raw_root or RAW_DATA_DIR
    c_path = cursor_path or (out_raw / "cursors" / "historical_replay_cursor.json")
    rid = run_id or generate_run_id()

    if sync_azure_cursor and not c_path.exists():
        _sync_cursor_from_azure(c_path)

    cursor = load_multiyear_replay_cursor(
        c_path,
        start_watermark=start_ym,
        initial_end_watermark=initial_end_ym,
        max_watermark=max_watermark,
        allow_live_advance=allow_live_advance,
    )
    if "taxi_types" not in cursor:
        cursor["taxi_types"] = list(taxi_types) if not isinstance(taxi_types, str) else taxi_types.split(",")
    window = resolve_replay_window(cursor, probe_month_fn=probe_month_fn)

    if window["should_skip"]:
        return {"status": "no_new_data", "run_id": rid, "window": window, "cursor": cursor}

    target_months = (
        [window["incremental_year_month"]]
        if incremental_only and window.get("incremental_year_month")
        else window["year_months"]
    )
    if dry_run:
        return {
            "status": "dry_run_ready",
            "run_id": rid,
            "window": window,
            "taxi_types": cursor.get("taxi_types", list(TAXI_TYPES)),
            "download_partitions": [f"{y:04d}-{m:02d}" for y, m in target_months],
            "cursor": cursor,
        }

    res = run_multiyear_bronze_landing(
        start_ym=start_ym,
        end_ym=window["target_watermark"],
        year_months=target_months,
        taxi_types=taxi_types,
        min_bronze_source_rows=min_bronze_source_rows,
        include_socrata_csv=include_socrata_csv,
        upload_azure=upload_azure,
        run_id=rid,
        data_mode="historical_replay",
        raw_root=out_raw,
        skip_existing=True,
    )

    committed = None
    if commit_cursor:
        committed = commit_replay_cursor(c_path, cursor, run_id=rid, target_watermark=window["target_watermark"])
        if upload_azure:
            upload_file_to_blob(c_path, REPLAY_CURSOR_BLOB, raise_on_error=True)

    return {
        "status": "succeeded",
        "run_id": rid,
        "window": window,
        "ingest": res,
        "committed_cursor": committed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NYC Taxi Bronze Landing, Multi-Year Replay & Manifest Utility")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["fixture", "tlc_year", "tlc_range", "monthly_step", "socrata_csv"],
        default="fixture",
        help="Bronze landing mode (fixture | tlc_year | tlc_range | monthly_step | socrata_csv)",
    )
    parser.add_argument("--year", type=int, default=DEFAULT_INGEST_YEAR)
    parser.add_argument("--months", default="1..12")
    parser.add_argument("--start-ym", default=MULTI_YEAR_DEFAULT_START)
    parser.add_argument("--end-ym", default=MULTI_YEAR_BASELINE_END)
    parser.add_argument("--initial-end-ym", default=MULTI_YEAR_BASELINE_END)
    parser.add_argument("--max-watermark", default=MULTI_YEAR_REPLAY_END)
    parser.add_argument("--taxi-types", default=",".join(TAXI_TYPES))
    parser.add_argument("--cursor-path", default=None)
    parser.add_argument("--incremental-only", action="store_true")
    parser.add_argument("--no-live-advance", action="store_true")
    parser.add_argument("--no-commit-cursor", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-rows", type=int, default=MIN_BRONZE_SOURCE_ROWS)
    parser.add_argument("--include-socrata-csv", action="store_true")
    parser.add_argument("--upload-azure", action="store_true")
    parser.add_argument("--sync-azure-cursor", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=BATCH_LIMIT)
    args = parser.parse_args()

    if args.mode == "fixture":
        if not (SAMPLE_DATA_DIR / "sample_trips.csv").exists():
            sys.exit(1)
        out = run_fixture_bronze(run_id=args.run_id)
    elif args.mode == "tlc_year":
        months = _parse_months(args.months)
        out = run_tlc_bronze_landing(
            year=args.year,
            months=months,
            min_bronze_source_rows=args.min_rows,
            include_socrata_csv=args.include_socrata_csv,
            upload_azure=args.upload_azure,
            run_id=args.run_id,
        )
    elif args.mode == "tlc_range":
        out = run_multiyear_bronze_landing(
            start_ym=args.start_ym,
            end_ym=args.end_ym,
            taxi_types=args.taxi_types,
            min_bronze_source_rows=args.min_rows,
            include_socrata_csv=args.include_socrata_csv,
            upload_azure=args.upload_azure,
            run_id=args.run_id,
        )
    elif args.mode == "monthly_step":
        out = run_monthly_ingest_step(
            cursor_path=Path(args.cursor_path) if args.cursor_path else None,
            start_ym=args.start_ym,
            initial_end_ym=args.initial_end_ym,
            max_watermark=args.max_watermark,
            taxi_types=args.taxi_types,
            min_bronze_source_rows=args.min_rows,
            allow_live_advance=not args.no_live_advance,
            incremental_only=args.incremental_only,
            include_socrata_csv=args.include_socrata_csv,
            upload_azure=args.upload_azure,
            sync_azure_cursor=args.sync_azure_cursor,
            commit_cursor=not args.no_commit_cursor,
            dry_run=args.dry_run,
            run_id=args.run_id,
        )
    else:
        meta = fetch_socrata_csv_batch(limit=args.limit, run_id=args.run_id, endpoint_url=TRIPS_ENDPOINT_2024)
        out = {"socrata_batch": meta}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
