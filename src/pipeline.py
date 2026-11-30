import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import BATCH_LIMIT, PROCESSED_DATA_DIR
from src.ingest import fetch_taxi_trips, fetch_taxi_zones, generate_run_id
from src.transform import enrich_trips, process_zones_lookup, save_columnar_formats
from src.upload_blob import upload_directory_to_blob, upload_file_to_blob
from src.validate import clean_and_filter_trips, validate_silver_contract, validate_zones_contract

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NYC-Taxi-Pipeline")


def run_pipeline(
    mode: str = "fixture",
    batch_number: int = 1,
    limit: int = BATCH_LIMIT,
    offset: int | None = None,
    upload_azure: bool = False,
) -> dict:
    """
    Sistem Ingestion & Data Transformation Pipeline untuk NYC Yellow Taxi.
    Mendukung mode 'fixture' (offline deterministik untuk CI) dan 'live' (Socrata REST API).
    """
    if batch_number < 1:
        raise ValueError(f"batch_number must be >= 1, got {batch_number}")

    run_id = generate_run_id()
    use_fixture = (mode == "fixture")

    logger.info("=" * 70)
    logger.info(f"STARTING NYC TAXI INGESTION PIPELINE [{run_id}] | MODE: {mode.upper()} | BATCH: {batch_number}")
    logger.info("=" * 70)

    # 1. Ingestion: Raw Trips & Zones (Bronze Layer)
    logger.info(">> TAHAP 1: Ingestion Data Mentah ke Lapisan Bronze...")
    df_raw_trips, trip_metadata = fetch_taxi_trips(
        batch_number=batch_number,
        limit=limit,
        offset=offset,
        use_fixture=use_fixture,
        run_id=run_id,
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
    validate_silver_contract(df_enriched)

    # 4. Simpan Output Terproses (Parquet, ORC, dan Fixture CSV lokal)
    logger.info(">> TAHAP 4: Menyimpan Hasil Pemrosesan Data...")
    storage_stats = save_columnar_formats(df_enriched, df_zones_lookup, run_id)

    processed_fixture_csv = None
    if use_fixture:
        processed_fixture_csv = PROCESSED_DATA_DIR / "trips_fixture_verified.csv"
        df_enriched.to_csv(processed_fixture_csv, index=False)

    # 5. Upload ke Azure Blob Storage (Jika flag --upload-azure aktif)
    upload_status = {
        "bronze_trips_uploaded": False,
        "bronze_metadata_uploaded": False,
        "bronze_zones_uploaded": False,
        "bronze_uploaded": False,
        "parquet_uploaded": 0,
        "orc_uploaded": 0,
        "processed_uploaded": 0,
    }
    if upload_azure:
        logger.info(">> TAHAP 5: Mengunggah Data ke Azure Blob Storage...")
        batch_prefix = f"batch={batch_number:02d}"

        # Upload Bronze Raw (Trips CSV, Run Metadata, dan Taxi Zones JSON) — overwrite per batch agar tidak menumpuk
        bronze_trips_ok = upload_file_to_blob(
            trip_metadata["local_path"],
            f"raw/trips/{batch_prefix}/trips_raw.csv",
        )
        bronze_meta_ok = upload_file_to_blob(
            trip_metadata["metadata_path"],
            f"raw/trips/{batch_prefix}/run_metadata.json",
        )
        bronze_zones_ok = upload_file_to_blob(
            zones_file_path,
            "raw/zones/zones_raw.json",
        )

        upload_status["bronze_trips_uploaded"] = bronze_trips_ok
        upload_status["bronze_metadata_uploaded"] = bronze_meta_ok
        upload_status["bronze_zones_uploaded"] = bronze_zones_ok
        upload_status["bronze_uploaded"] = bool(bronze_trips_ok and bronze_meta_ok and bronze_zones_ok)

        # Upload Silver terpisah per format (Parquet & ORC) tanpa mencampur CSV fixture
        parquet_dir = Path(storage_stats["parquet_path"]).parent
        orc_dir = Path(storage_stats["orc_path"]).parent

        parquet_count = upload_directory_to_blob(parquet_dir, f"processed/parquet/{batch_prefix}")
        orc_count = upload_directory_to_blob(orc_dir, f"processed/orc/{batch_prefix}")

        upload_status["parquet_uploaded"] = parquet_count
        upload_status["orc_uploaded"] = orc_count
        upload_status["processed_uploaded"] = parquet_count + orc_count

    pipeline_summary = {
        "run_id": run_id,
        "mode": mode,
        "batch_number": batch_number,
        "raw_records_ingested": len(df_raw_trips),
        "valid_records_processed": len(df_clean_trips),
        "data_contract_drop_breakdown": drop_report,
        "storage_metrics": storage_stats,
        "azure_upload_status": upload_status,
        "processed_output_csv": str(processed_fixture_csv) if processed_fixture_csv else None,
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

    if args.upload_azure:
        upload_status = summary["azure_upload_status"]
        if (
            not upload_status["bronze_uploaded"]
            or upload_status["parquet_uploaded"] == 0
            or upload_status["orc_uploaded"] == 0
        ):
            logger.error(f"Azure upload incomplete: {upload_status}")
            sys.exit(1)


if __name__ == "__main__":
    main()
