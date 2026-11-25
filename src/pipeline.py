import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from src.config import BATCH_LIMIT, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.ingest import fetch_taxi_trips, fetch_taxi_zones, generate_run_id
from src.transform import enrich_trips, process_zones_lookup, save_columnar_formats
from src.upload_blob import upload_directory_to_blob, upload_file_to_blob
from src.validate import clean_and_filter_trips, validate_zones_contract

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NYC-Taxi-Pipeline")


def run_pipeline(
    mode: str = "fixture",
    batch_number: int = 1,
    limit: int = BATCH_LIMIT,
    offset: int = None,
    upload_azure: bool = False,
) -> dict:
    """
    Sistem Ingestion & Data Transformation Pipeline untuk NYC Yellow Taxi.
    Mendukung mode 'fixture' (offline deterministik untuk CI) dan 'live' (Socrata REST API).
    """
    run_id = generate_run_id()
    use_fixture = (mode == "fixture")

    logger.info("=" * 70)
    logger.info(f"STARTING NYC TAXI INGESTION PIPELINE [{run_id}] | MODE: {mode.upper()}")
    logger.info("=" * 70)

    # 1. Ingestion: Raw Trips & Zones (Bronze Layer)
    logger.info(">> TAHAP 1: Ingestion Data Mentah ke Lapisan Bronze...")
    df_raw_trips, trip_metadata = fetch_taxi_trips(
        batch_number=batch_number,
        limit=limit,
        offset=offset,
        use_fixture=use_fixture,
    )
    df_raw_zones, zones_file_path = fetch_taxi_zones(use_fixture=use_fixture)

    # 2. Validation & Cleaning (Data Contract)
    logger.info(">> TAHAP 2: Validasi Kontrak Data dan Pembersihan...")
    df_clean_trips, drop_report = clean_and_filter_trips(df_raw_trips)
    validate_zones_contract(df_raw_zones)

    # 3. Spatial Enrichment & Transformation (Silver Layer)
    logger.info(">> TAHAP 3: Ekstraksi Centroid Poligon & Haversine Distance...")
    df_zones_lookup = process_zones_lookup(df_raw_zones)
    df_enriched = enrich_trips(df_clean_trips, df_zones_lookup)

    # 4. Simpan Output Terproses (CSV & Parquet)
    logger.info(">> TAHAP 4: Menyimpan Hasil Pemrosesan Data...")
    storage_stats = save_columnar_formats(df_enriched, df_zones_lookup, run_id)

    processed_fixture_csv = PROCESSED_DATA_DIR / "trips_fixture_verified.csv"
    df_enriched.to_csv(processed_fixture_csv, index=False)

    # 5. Upload ke Azure Blob Storage (Jika flag --upload-azure aktif)
    upload_status = {"bronze_uploaded": False, "processed_uploaded": 0}
    if upload_azure:
        logger.info(">> TAHAP 5: Mengunggah Data ke Azure Blob Storage...")
        now = datetime.now(timezone.utc)
        # Upload Bronze Raw
        raw_dest = f"raw/trips/year={now.year}/month={now.month:02d}/run={run_id}/trips_raw.csv"
        upload_status["bronze_uploaded"] = upload_file_to_blob(trip_metadata["local_path"], raw_dest)

        # Upload Processed
        processed_dest = f"processed/run={run_id}"
        processed_count = upload_directory_to_blob(
            PROCESSED_DATA_DIR / "silver" / "parquet" / f"run={run_id}",
            f"{processed_dest}/parquet",
        )
        processed_count += upload_file_to_blob(
            processed_fixture_csv,
            f"{processed_dest}/trips_fixture_verified.csv",
        )
        upload_status["processed_uploaded"] = processed_count

    pipeline_summary = {
        "run_id": run_id,
        "mode": mode,
        "batch_number": batch_number,
        "raw_records_ingested": len(df_raw_trips),
        "valid_records_processed": len(df_clean_trips),
        "data_contract_drop_breakdown": drop_report,
        "storage_metrics": storage_stats,
        "azure_upload_status": upload_status,
        "processed_output_csv": str(processed_fixture_csv),
    }

    summary_file = PROCESSED_DATA_DIR / f"pipeline_summary_{run_id}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(pipeline_summary, f, indent=2)

    logger.info("=" * 70)
    logger.info(f"PIPELINE RUN [{run_id}] FINISHED SUCCESSFULLY!")
    logger.info(f"Raw: {len(df_raw_trips)} -> Valid Processed: {len(df_clean_trips)}")
    logger.info("=" * 70)
    return pipeline_summary


def main():
    parser = argparse.ArgumentParser(description="NYC Taxi Cloud Ingestion Pipeline")
    parser.add_argument(
        "positional_mode",
        nargs="?",
        choices=["fixture", "live"],
        help="Run mode: fixture (offline CI) atau live (Socrata API)",
    )
    parser.add_argument("--mode", choices=["fixture", "live"], default=None, help="Mode eksekusi")
    parser.add_argument("--batch", type=int, default=1, help="Nomor gelombang batch (1 s.d. 6)")
    parser.add_argument("--limit", type=int, default=BATCH_LIMIT, help="Batas baris per gelombang (default: 25000)")
    parser.add_argument("--offset", type=int, default=None, help="Offset paginasi manual")
    parser.add_argument("--upload-azure", action="store_true", help="Unggah hasil ke Azure Blob Storage")

    args = parser.parse_args()
    chosen_mode = args.positional_mode or args.mode or "fixture"

    summary = run_pipeline(
        mode=chosen_mode,
        batch_number=args.batch,
        limit=args.limit,
        offset=args.offset,
        upload_azure=args.upload_azure,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
