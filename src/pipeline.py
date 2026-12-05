import argparse
import json
import logging
import sys

from src.config import (
    BATCH_LIMIT,
    DEFAULT_INGEST_YEAR,
    DEFAULT_SAMPLE_PER_MONTH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from src.ingest import fetch_taxi_trips, fetch_taxi_zones, generate_run_id, ingest_tlc_year_parquet
from src.transform import enrich_trips, process_zones_lookup, save_columnar_formats
from src.upload_blob import prune_prefix_blobs, upload_directory_to_blob, upload_file_to_blob
from src.validate import clean_and_filter_trips, validate_silver_contract, validate_zones_contract

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NYC-Taxi-Pipeline")

LEGACY_AZURE_PREFIXES = [
    "processed/",
    "raw/trips/batch=",
    "raw/adf_parquet/",
]


def run_pipeline(
    mode: str = "fixture",
    batch_number: int = 1,
    limit: int = BATCH_LIMIT,
    offset: int | None = None,
    upload_azure: bool = False,
) -> dict:
    """
    Sistem Ingestion Pipeline untuk NYC Yellow Taxi.
    - Menulis Bronze ke ADLS Gen2 (`raw/`), TIDAK menduplikasi pseudo-Silver ke `processed/` di Azure.
    - Transformasi lokal tetap disimpan ke `data/processed/` untuk verifikasi CI & benchmark offline.
    """
    if batch_number < 1:
        raise ValueError(f"batch_number must be >= 1, got {batch_number}")

    run_id = generate_run_id()
    use_fixture = (mode == "fixture")

    logger.info("=" * 70)
    logger.info(f"STARTING NYC TAXI BRONZE PIPELINE [{run_id}] | MODE: {mode.upper()} | BATCH: {batch_number}")
    logger.info("=" * 70)

    logger.info(">> TAHAP 1: Ingestion Data Mentah ke Lapisan Bronze...")
    df_raw_trips, trip_metadata = fetch_taxi_trips(
        batch_number=batch_number,
        limit=limit,
        offset=offset,
        use_fixture=use_fixture,
        run_id=run_id,
    )
    df_raw_zones, zones_file_path = fetch_taxi_zones(use_fixture=use_fixture)

    logger.info(">> TAHAP 2: Validasi Kontrak Data dan Pembersihan Lokal...")
    df_clean_trips, drop_report = clean_and_filter_trips(df_raw_trips)
    validate_zones_contract(df_raw_zones)

    logger.info(">> TAHAP 3: Ekstraksi Centroid Poligon & Format Lokal (CI Benchmark)...")
    df_zones_lookup = process_zones_lookup(df_raw_zones)
    df_enriched = enrich_trips(df_clean_trips, df_zones_lookup)
    validate_silver_contract(df_enriched)
    storage_stats = save_columnar_formats(df_enriched, df_zones_lookup, run_id)

    processed_fixture_csv = None
    if use_fixture:
        processed_fixture_csv = PROCESSED_DATA_DIR / "trips_fixture_verified.csv"
        df_enriched.to_csv(processed_fixture_csv, index=False)

    # Di Azure hanya unggah Bronze (`raw/`). Layer `silver/` dan `gold/` dibangun sekuensial oleh `src.medallion`/Spark!
    upload_status = {
        "bronze_trips_uploaded": False,
        "bronze_metadata_uploaded": False,
        "bronze_zones_uploaded": False,
        "bronze_uploaded": False,
    }
    if upload_azure:
        logger.info(">> TAHAP 4: Mengunggah Data Bronze ke ADLS Gen2 (Tanpa Duplikasi processed/)...")
        batch_prefix = f"batch={batch_number:02d}"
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

    return pipeline_summary


def run_year_parquet_pipeline(
    year: int = DEFAULT_INGEST_YEAR,
    months: list[int] | None = None,
    sample_per_month: int = DEFAULT_SAMPLE_PER_MONTH,
    upload_azure: bool = False,
    prune_legacy: bool = False,
) -> dict:
    """Ingesti 1 tahun penuh CloudFront Parquet resmi TLC ke Bronze + bersihkan blob usang jika diminta."""
    res = ingest_tlc_year_parquet(year=year, months=months, sample_per_month=sample_per_month)
    _, zones_file_path = fetch_taxi_zones(use_fixture=False)

    pruned: dict[str, int] = {}
    upload_status = {
        "bronze_parquet_files": 0,
        "agg_files": 0,
        "csv_benchmark_uploaded": False,
        "zones_uploaded": False,
        "watermark_uploaded": False,
        "bronze_uploaded": False,
    }

    if upload_azure:
        if prune_legacy:
            pruned = prune_prefix_blobs(LEGACY_AZURE_PREFIXES)

        trips_dir = RAW_DATA_DIR / "trips" / f"year={year}"
        agg_dir = RAW_DATA_DIR / "population_aggregates"
        pq_cnt = upload_directory_to_blob(trips_dir, f"raw/trips/year={year}")
        agg_cnt = upload_directory_to_blob(agg_dir, "raw/population_aggregates")
        csv_ok = upload_file_to_blob(res["csv_benchmark_path"], "raw/trips_benchmark_csv/trips_sample.csv")
        zones_ok = upload_file_to_blob(zones_file_path, "raw/zones/zones_raw.json")
        wm_ok = upload_file_to_blob(res["watermark_path"], "raw/watermark.json")

        upload_status.update(
            {
                "bronze_parquet_files": pq_cnt,
                "agg_files": agg_cnt,
                "csv_benchmark_uploaded": csv_ok,
                "zones_uploaded": zones_ok,
                "watermark_uploaded": wm_ok,
                "bronze_uploaded": bool(pq_cnt > 0 and agg_cnt >= 3 and csv_ok and zones_ok and wm_ok),
            }
        )

    return {
        "mode": "year_parquet",
        "manifest": res["manifest"],
        "pruned_legacy_blobs": pruned,
        "azure_upload_status": upload_status,
    }


def _parse_months(raw_months: str | None) -> list[int] | None:
    """Parse month specs such as '1..12', '1-6', or '1,2,3' into sorted ints."""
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
                raise ValueError(f"Format rentang bulan tidak valid: {part}")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end > 12 or start > end:
                raise ValueError(f"Rentang bulan harus dalam 1..12 (dapat {start}..{end})")
            months.extend(range(start, end + 1))
        else:
            val = int(part)
            if val < 1 or val > 12:
                raise ValueError(f"Bulan harus bernilai 1..12 (dapat {val})")
            months.append(val)
    if not months:
        return None
    return sorted(dict.fromkeys(months))


def main():
    parser = argparse.ArgumentParser(description="NYC Taxi Cloud Ingestion Pipeline (Bronze Layer)")
    parser.add_argument(
        "positional_mode",
        nargs="?",
        choices=["fixture", "live", "year_parquet"],
        help="Run mode: fixture (offline CI), live (Socrata API), atau year_parquet (1 tahun penuh TLC Parquet)",
    )
    parser.add_argument(
        "--mode",
        dest="flag_mode",
        choices=["fixture", "live", "year_parquet"],
        default=None,
        help="Alias opsional untuk mode eksekusi (kompatibel dengan dokumentasi --mode)",
    )
    parser.add_argument("--batch", type=int, default=1, help="Nomor gelombang batch mode live")
    parser.add_argument("--limit", type=int, default=BATCH_LIMIT, help="Batas baris per gelombang (default: 25000)")
    parser.add_argument("--offset", type=int, default=None, help="Offset paginasi manual")
    parser.add_argument("--year", type=int, default=DEFAULT_INGEST_YEAR, help="Tahun data untuk year_parquet")
    parser.add_argument("--months", default="1..12", help="Rentang/daftar bulan (mis. 1..12 atau 1,2,3)")
    parser.add_argument("--sample-per-month", type=int, default=DEFAULT_SAMPLE_PER_MONTH)
    parser.add_argument("--upload-azure", action="store_true", help="Unggah hasil Bronze ke Azure ADLS Gen2")
    parser.add_argument("--prune-legacy", action="store_true", help="Hapus blob usang/tumpang-tindih sebelum unggah")

    args = parser.parse_args()
    if args.positional_mode and args.flag_mode and args.positional_mode != args.flag_mode:
        parser.error(
            f"Konflik mode: posisi='{args.positional_mode}' vs --mode='{args.flag_mode}'"
        )
    chosen_mode = args.positional_mode or args.flag_mode or "fixture"

    if chosen_mode == "year_parquet":
        months = _parse_months(args.months)
        summary = run_year_parquet_pipeline(
            year=args.year,
            months=months,
            sample_per_month=args.sample_per_month,
            upload_azure=args.upload_azure,
            prune_legacy=args.prune_legacy,
        )
    else:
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
        if not upload_status.get("bronze_uploaded"):
            logger.error(f"Azure Bronze upload incomplete: {upload_status}")
            sys.exit(1)


if __name__ == "__main__":
    main()
