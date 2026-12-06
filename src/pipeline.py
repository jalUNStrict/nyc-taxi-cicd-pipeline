from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import (
    BATCH_LIMIT,
    DEFAULT_INGEST_YEAR,
    MIN_BRONZE_SOURCE_ROWS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
    TRIPS_ENDPOINT_2024,
)
from src.ingest import (
    fetch_socrata_csv_batch,
    fetch_taxi_zones,
    generate_run_id,
    ingest_tlc_year_parquet,
    validate_bronze_gate,
)
from src.upload_blob import upload_directory_to_blob, upload_file_to_blob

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
) -> dict:
    """
    Land raw TLC monthly Parquet files (+ optional Socrata CSV namespace + zones JSON)
    and upload Bronze artifacts to ADLS Gen2 when requested.
    Note: Production Bronze landing is orchestrated by ADF; this entrypoint is a helper/contract utility.
    """
    res = ingest_tlc_year_parquet(
        year=year,
        months=months,
        run_id=run_id,
        data_mode=data_mode,
        min_bronze_source_rows=min_bronze_source_rows,
        include_socrata_csv=include_socrata_csv,
        socrata_endpoint_url=TRIPS_ENDPOINT_2024,
    )
    upload_status = {"bronze_uploaded": False, "uploaded_files": 0}
    if upload_azure:
        manifest = res["manifest"]
        rid = manifest["run_id"]
        uploaded = 0
        for item in manifest["tlc_files"]:
            m = item["month"]
            src_path = Path(item["local_path"])
            ok = upload_file_to_blob(
                src_path,
                f"raw/tlc_trips/year={year}/month={m:02d}/{src_path.name}",
                raise_on_error=True,
            )
            uploaded += int(ok)
        if manifest["socrata_csv_batches"]:
            uploaded += upload_directory_to_blob(
                RAW_DATA_DIR / "socrata_csv" / f"run_id={rid}",
                f"raw/socrata_csv/run_id={rid}",
                raise_on_error=True,
            )
        upload_file_to_blob(res["zones_path"], "raw/zones/zones_raw.json", raise_on_error=True)
        uploaded += 1
        upload_file_to_blob(res["manifest_path"], f"raw/manifests/run_id={rid}.json", raise_on_error=True)
        uploaded += 1
        upload_status = {"bronze_uploaded": True, "uploaded_files": uploaded}

    return {**res, "azure_upload_status": upload_status}


def main() -> None:
    parser = argparse.ArgumentParser(description="NYC Taxi Bronze Landing & Manifest Utility")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["fixture", "tlc_year", "socrata_csv"],
        default="fixture",
        help="Bronze landing mode (fixture | tlc_year | socrata_csv)",
    )
    parser.add_argument("--year", type=int, default=DEFAULT_INGEST_YEAR)
    parser.add_argument("--months", default="1..12")
    parser.add_argument("--min-rows", type=int, default=MIN_BRONZE_SOURCE_ROWS)
    parser.add_argument("--include-socrata-csv", action="store_true")
    parser.add_argument("--upload-azure", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=BATCH_LIMIT)
    args = parser.parse_args()

    if args.mode == "fixture":
        # Verify sample fixture files exist before running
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
    else:
        meta = fetch_socrata_csv_batch(limit=args.limit, run_id=args.run_id, endpoint_url=TRIPS_ENDPOINT_2024)
        out = {"socrata_batch": meta}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
