import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from src.config import (
    BATCH_LIMIT,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from src.ingest import fetch_taxi_trips, fetch_taxi_zones, generate_run_id
from src.model_deeplearning import run_continuous_retraining_pipeline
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
    retrain_cycles: int = 4,
    upload_azure: bool = False,
) -> dict:
    """
    End-to-End Orchestrator for NYC Taxi Cloud Ingestion & MLOps Pipeline.
    Supports offline deterministic fixture (for CI) and live Socrata REST API (for CD).
    """
    run_id = generate_run_id()
    use_fixture = (mode == "fixture")

    logger.info("=" * 70)
    logger.info(f"STARTING NYC TAXI PIPELINE RUN [{run_id}] | MODE: {mode.upper()} | BATCH: {batch_number}")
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

    # 3. Spatial Centroid Extraction & Broadcast Join (Silver Layer)
    logger.info(">> TAHAP 3: Ekstraksi Centroid Poligon & Haversine Distance...")
    df_zones_lookup = process_zones_lookup(df_raw_zones)
    df_enriched = enrich_trips(df_clean_trips, df_zones_lookup)

    # 4. Multi-Format Columnar Conversion: Apache Parquet & Apache ORC
    logger.info(">> TAHAP 4: Konversi Format Kolumnar (Parquet Snappy & ORC ZLIB)...")
    storage_stats = save_columnar_formats(df_enriched, df_zones_lookup, run_id)

    # Save verified fixture output for CI verification
    processed_fixture_csv = PROCESSED_DATA_DIR / "trips_fixture_verified.csv"
    df_enriched.to_csv(processed_fixture_csv, index=False)

    # 5. Continuous Retraining Deep Learning MLP (>3 cycles)
    logger.info(">> TAHAP 5: Deep Learning MLP & Automated Continuous Retraining...")
    ml_results = run_continuous_retraining_pipeline(df_enriched, num_cycles=retrain_cycles)

    # 6. Azure Blob Storage Upload (Zero-Secret OIDC)
    upload_status = {"bronze_uploaded": False, "silver_gold_uploaded": 0}
    if upload_azure:
        logger.info(">> TAHAP 6: Mengunggah Artefak ke Azure Blob Storage...")
        now = datetime.now(timezone.utc)
        # Upload Bronze
        raw_dest = f"raw/trips/year={now.year}/month={now.month:02d}/run={run_id}/trips_raw.csv"
        upload_status["bronze_uploaded"] = upload_file_to_blob(trip_metadata["local_path"], raw_dest)

        # Upload Silver & Gold
        silver_gold_dest = f"processed/run={run_id}"
        silver_gold_count = upload_directory_to_blob(
            PROCESSED_DATA_DIR / "silver" / "parquet" / f"run={run_id}",
            f"{silver_gold_dest}/parquet",
        )
        silver_gold_count += upload_directory_to_blob(
            PROCESSED_DATA_DIR / "silver" / "orc" / f"run={run_id}",
            f"{silver_gold_dest}/orc",
        )
        silver_gold_count += upload_directory_to_blob(
            MODELS_DIR,
            f"{silver_gold_dest}/models",
        )
        upload_status["silver_gold_uploaded"] = silver_gold_count

    pipeline_summary = {
        "run_id": run_id,
        "mode": mode,
        "batch_number": batch_number,
        "raw_rows": len(df_raw_trips),
        "valid_rows": len(df_clean_trips),
        "drop_report": drop_report,
        "storage_benchmark": storage_stats,
        "ml_champion_version": ml_results["champion_version"],
        "final_mae": ml_results["final_mae"],
        "final_r2": ml_results["final_r2"],
        "retrain_cycles_completed": ml_results["cycles_completed"],
        "azure_upload": upload_status,
        "verified_fixture_path": str(processed_fixture_csv),
    }

    summary_file = PROCESSED_DATA_DIR / f"pipeline_summary_{run_id}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(pipeline_summary, f, indent=2)

    logger.info("=" * 70)
    logger.info(f"PIPELINE RUN [{run_id}] FINISHED SUCCESSFULLY!")
    logger.info(f"Valid Rows: {len(df_clean_trips)} | Parquet Saved: {storage_stats['parquet_compression_saving_pct']}% | Champion: {ml_results['champion_version']}")
    logger.info("=" * 70)
    return pipeline_summary


def main():
    parser = argparse.ArgumentParser(description="NYC Taxi Cloud Ingestion & MLOps Pipeline")
    # Positional or optional argument for mode ('fixture' or 'live')
    parser.add_argument(
        "positional_mode",
        nargs="?",
        choices=["fixture", "live"],
        help="Run mode (fixture or live) as positional argument",
    )
    parser.add_argument(
        "--mode",
        choices=["fixture", "live"],
        default=None,
        help="Run mode via flag",
    )
    parser.add_argument("--batch", type=int, default=1, help="Batch wave number (1 to 6)")
    parser.add_argument("--limit", type=int, default=BATCH_LIMIT, help="Number of records per wave")
    parser.add_argument("--offset", type=int, default=None, help="Explicit offset for Socrata API")
    parser.add_argument("--retrain-cycles", type=int, default=4, help="Number of continuous retraining cycles")
    parser.add_argument("--upload-azure", action="store_true", help="Upload outputs to Azure Blob Storage")

    args = parser.parse_args()

    # Determine mode: positional has priority if given, else flag, else default to 'fixture'
    chosen_mode = args.positional_mode or args.mode or "fixture"

    summary = run_pipeline(
        mode=chosen_mode,
        batch_number=args.batch,
        limit=args.limit,
        offset=args.offset,
        retrain_cycles=args.retrain_cycles,
        upload_azure=args.upload_azure,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
