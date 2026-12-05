"""
Sequential Medallion Pipeline: Bronze -> Silver (Parquet, ORC, Delta) -> Gold.

Menghilangkan loophole "Gold melompati Silver" saat berjalan otomatis di CI/CD atau lokal:
1) Tahap Silver memvalidasi kontrak skema, membersihkan passenger_count (1..6), durasi (>=1 mnt),
   tarif (>= $2.50), & tahun valid, lalu menulis Silver Parquet, ORC, dan Delta Lake.
2) Barrier eksplisit: Tahap Gold (`ml_features` Set C bebas bocoran, `zone_summary`,
   `daily_corporate_argo`, `od_route_summary`, `hourly_demand`, & benchmark 4 format)
   HANYA dieksekusi setelah Silver lolos verifikasi kontrak.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq
from deltalake import DeltaTable, write_deltalake

from src.config import (
    AZURE_STORAGE_ACCOUNT,
    AZURE_STORAGE_CONTAINER,
    BASE_DIR,
    ML_FEATURE_COLUMNS,
    POST_TRIP_LEAKAGE_COLUMNS,
    RAW_DATA_DIR,
)
from src.transform import (
    enrich_trips,
    generate_daily_corporate_argo,
    generate_hourly_demand,
    generate_od_route_summary,
    generate_zone_summary,
    process_zones_lookup,
)
from src.upload_blob import prune_stale_blobs, sync_directory_to_blob, upload_file_to_blob
from src.validate import (
    clean_and_filter_trips,
    validate_gold_zone_summary_contract,
    validate_silver_contract,
    validate_zones_contract,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Medallion-Pipeline")

SILVER_ROOT_DIR = BASE_DIR / "data" / "silver"
GOLD_CACHE_ML_DIR = BASE_DIR / "data" / "gold_cache" / "ml_features"
GOLD_OUT_ROOT = BASE_DIR / "data" / "gold_outputs"


def _compute_trip_record_keys(df: pd.DataFrame) -> pd.Series:
    pickup_str = pd.to_datetime(df["tpep_pickup_datetime"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    dropoff_str = pd.to_datetime(df["tpep_dropoff_datetime"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    joined = (
        df["vendorid"].fillna("").astype(str)
        + "|"
        + pickup_str
        + "|"
        + dropoff_str
        + "|"
        + df["pulocationid"].astype(int).astype(str)
        + "|"
        + df["dolocationid"].astype(int).astype(str)
        + "|"
        + df["trip_distance"].round(3).astype(str)
        + "|"
        + df["fare_amount"].round(2).astype(str)
        + "|"
        + df["total_amount"].round(2).astype(str)
    )
    return joined.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())


def _enrich_airport_subflags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pu = pd.to_numeric(out["pulocationid"], errors="coerce").fillna(-1).astype(int)
    do = pd.to_numeric(out["dolocationid"], errors="coerce").fillna(-1).astype(int)
    out["is_jfk_trip"] = ((pu == 132) | (do == 132)).astype(int)
    out["is_lga_trip"] = ((pu == 138) | (do == 138)).astype(int)
    out["is_ewr_trip"] = ((pu == 1) | (do == 1)).astype(int)
    out["is_airport_trip"] = (
        (out["is_jfk_trip"] == 1) | (out["is_lga_trip"] == 1) | (out["is_ewr_trip"] == 1)
    ).astype(int)
    return out


def _month_from_path(path: Path) -> int | None:
    """Extract the month from a ``year=YYYY/month=MM`` Bronze partition path."""
    for part in path.parts:
        if part.startswith("month="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _load_bronze_inputs(raw_dir: Path, year: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    zones_path = raw_dir / "zones" / "zones_raw.json"
    if not zones_path.exists():
        raise FileNotFoundError(f"Bronze zones not found at {zones_path}")
    df_zones_raw = pd.DataFrame(json.loads(zones_path.read_text(encoding="utf-8")))

    trips_root = raw_dir / "trips"
    if year is not None:
        # Strict: never silently fall back to another year's partitions.
        year_dir = trips_root / f"year={year}"
        if not year_dir.exists():
            raise FileNotFoundError(
                f"Bronze folder for year={year} not found at {year_dir}. "
                "Jalankan ingest tahun tersebut terlebih dahulu."
            )
        pq_files = sorted(year_dir.rglob("trips_raw.parquet"))
        csv_files = sorted(year_dir.rglob("trips_raw.csv"))
    else:
        pq_files = sorted(trips_root.rglob("trips_raw.parquet"))
        csv_files = sorted(trips_root.rglob("trips_raw.csv"))

    def _load(files: list[Path], reader) -> pd.DataFrame:
        frames = []
        for idx, path in enumerate(files, 1):
            part = reader(path)
            if "batch_wave" not in part.columns:
                # Prefer the true source month over a synthetic sequential index.
                part["batch_wave"] = _month_from_path(path) or idx
            frames.append(part)
        return pd.concat(frames, ignore_index=True)

    if pq_files:
        return _load(pq_files, pd.read_parquet), df_zones_raw
    if csv_files:
        return _load(csv_files, pd.read_csv), df_zones_raw
    raise FileNotFoundError(f"No Bronze trip files found under {trips_root} (year={year})")


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 4)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)


def build_silver_stage(
    df_raw_trips: pd.DataFrame,
    df_zones_raw: pd.DataFrame,
    silver_root: Path = SILVER_ROOT_DIR,
    valid_year: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tahap 1 Sekuensial: Bangun & verifikasi Silver Layer (Parquet, ORC, Delta Lake)."""
    df_clean, drop_report = clean_and_filter_trips(df_raw_trips, valid_year=valid_year)
    validate_zones_contract(df_zones_raw)
    df_zones = process_zones_lookup(df_zones_raw)

    df_silver = enrich_trips(df_clean, df_zones)
    df_silver = _enrich_airport_subflags(df_silver)
    if "batch_wave" not in df_silver.columns:
        df_silver["batch_wave"] = 1
    df_silver["trip_record_key"] = _compute_trip_record_keys(df_silver)
    df_silver = df_silver.drop_duplicates(subset=["trip_record_key"]).reset_index(drop=True)
    validate_silver_contract(df_silver)

    # Tulis 3 format Silver secara bersih
    pq_dir = silver_root / "parquet" / "trips_enriched"
    orc_dir = silver_root / "orc" / "trips_enriched"
    delta_dir = silver_root / "delta" / "trips_enriched"
    for d in (pq_dir, orc_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    if delta_dir.exists():
        shutil.rmtree(delta_dir)
    delta_dir.mkdir(parents=True, exist_ok=True)

    pq_file = pq_dir / "trips_enriched.parquet"
    pq.write_table(pa.Table.from_pandas(df_silver, preserve_index=False), pq_file, compression="snappy")

    orc_df = df_silver.copy()
    # Fix: pyarrow ORC writer tidak mendukung dictionary type.
    # Konversi ke tipe dasar agar menulis ORC sukses.
    for col in orc_df.select_dtypes(include=["category", "object"]).columns:
        orc_df[col] = orc_df[col].astype("object")
    for col in orc_df.select_dtypes(include=["datetime64", "datetimetz"]).columns:
        orc_df[col] = orc_df[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    orc_file = orc_dir / "trips_enriched.orc"
    orc.write_table(pa.Table.from_pandas(orc_df, preserve_index=False), orc_file, compression="zlib")

    delta_df = df_silver.copy()
    for col in delta_df.select_dtypes(include=["datetime64", "datetimetz"]).columns:
        delta_df[col] = pd.to_datetime(delta_df[col], utc=True)
    write_deltalake(str(delta_dir), delta_df, mode="overwrite")
    dt_tbl = DeltaTable(str(delta_dir))
    dt_tbl.optimize.compact()

    # Verifikasi keras barrier Silver
    delta_rows = len(dt_tbl.to_pyarrow_table(columns=["trip_record_key"]))
    if delta_rows != len(df_silver) or delta_rows == 0:
        raise RuntimeError(f"Silver Delta barrier verification failed: expected {len(df_silver)}, got {delta_rows}")

    silver_info = {
        "silver_verified": True,
        "silver_row_count": int(len(df_silver)),
        "drop_report": drop_report,
        "parquet_path": str(pq_file),
        "orc_path": str(orc_file),
        "delta_path": str(delta_dir),
    }
    logger.info(f"[Silver Barrier PASSED] {len(df_silver):,} rows written to Parquet, ORC & compacted Delta Lake.")
    return df_silver, df_zones, silver_info


def _build_format_benchmark(
    raw_dir: Path,
    silver_root: Path,
    gold_root: Path,
) -> pd.DataFrame:
    pq_file = silver_root / "parquet" / "trips_enriched" / "trips_enriched.parquet"
    orc_file = silver_root / "orc" / "trips_enriched" / "trips_enriched.orc"
    delta_dir = silver_root / "delta" / "trips_enriched"

    records = []
    # Bandingkan 4 format secara adil (apple-to-apple) pada dataset & skema Silver yang identik
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_baseline = Path(tmpdir) / "trips_silver_baseline.csv"
        pd.read_parquet(pq_file).to_csv(csv_baseline, index=False)
        csv_size = _dir_size_mb(csv_baseline)
        base_ref = max(csv_size, 0.0001)

        for label, fmt, path_obj in [
            ("Silver CSV (Baseline)", "csv", csv_baseline),
            ("Silver Parquet (Snappy)", "parquet", pq_file),
            ("Silver ORC (ZLIB)", "orc", orc_file),
            ("Silver Delta Lake", "delta", delta_dir),
        ]:
            t0 = time.perf_counter()
            if fmt == "csv":
                _ = pd.read_csv(path_obj, usecols=["pulocationid", "fare_amount", "total_amount"])
            elif fmt == "parquet":
                _ = pd.read_parquet(path_obj, columns=["pulocationid", "fare_amount", "total_amount"])
            elif fmt == "orc":
                _ = orc.read_table(path_obj, columns=["pulocationid", "fare_amount", "total_amount"])
            else:
                _ = DeltaTable(str(path_obj)).to_pyarrow_table(columns=["pulocationid", "fare_amount", "total_amount"])
            sz = _dir_size_mb(path_obj)
            lat = round(time.perf_counter() - t0, 4)
            saving = round((1.0 - (sz / base_ref)) * 100.0, 2)
            records.append(
                {
                    "format_name": label,
                    "storage_size_mb": sz,
                    "compression_saving_pct": saving,
                    "query_latency_sec": lat,
                }
            )

    bench_df = pd.DataFrame(records)
    bench_dir = gold_root / "spark_format_benchmark"
    (bench_dir / "parquet").mkdir(parents=True, exist_ok=True)
    (bench_dir / "csv").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(bench_df, preserve_index=False),
        bench_dir / "parquet" / "format_benchmark.parquet",
    )
    bench_df.to_csv(bench_dir / "csv" / "format_benchmark.csv", index=False)
    return bench_df


def _fallback_aggregates_from_silver(df_silver: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pu_dt = pd.to_datetime(df_silver["tpep_pickup_datetime"])
    tmp = df_silver.copy()
    tmp["pickup_date"] = pu_dt.dt.strftime("%Y-%m-%d")
    tmp["vendorid"] = pd.to_numeric(tmp["vendorid"], errors="coerce").fillna(1).astype(int)
    tmp["passenger_count"] = pd.to_numeric(tmp["passenger_count"], errors="coerce").fillna(1).astype(int)

    daily_raw = tmp.groupby(["pickup_date", "vendorid"], as_index=False).agg(
        trip_orders=("fare_amount", "count"),
        total_passengers=("passenger_count", "sum"),
        total_distance_miles=("trip_distance", "sum"),
        total_fare_usd=("fare_amount", "sum"),
        total_revenue_usd=("total_amount", "sum"),
    )
    daily_raw["total_km"] = daily_raw["total_distance_miles"] * 1.60934

    od_raw = tmp.groupby(["pulocationid", "dolocationid"], as_index=False).agg(
        trip_count=("fare_amount", "count"),
        total_passengers=("passenger_count", "sum"),
        sum_distance_miles=("trip_distance", "sum"),
        sum_duration_minutes=("trip_duration_minutes", "sum"),
        sum_fare_usd=("fare_amount", "sum"),
        total_revenue_usd=("total_amount", "sum"),
    )

    hourly_raw = tmp.groupby(["pulocationid", "pickup_hour", "is_weekend"], as_index=False).agg(
        trip_orders=("fare_amount", "count"),
        total_passengers=("passenger_count", "sum"),
    )
    return daily_raw, od_raw, hourly_raw


def build_gold_stage(
    df_silver: pd.DataFrame,
    df_zones: pd.DataFrame,
    raw_dir: Path = RAW_DATA_DIR,
    silver_root: Path = SILVER_ROOT_DIR,
    gold_ml_dir: Path = GOLD_CACHE_ML_DIR,
    gold_out_root: Path = GOLD_OUT_ROOT,
    year: int | None = None,
    require_population_aggregates: bool = True,
) -> dict:
    """Tahap 2 Sekuensial: Bangun seluruh Gold Tables (HANYA setelah Silver lolos barrier)."""
    # 1. Gold ML Features (Set C — 21 fitur murni bebas bocoran)
    leaked = set(ML_FEATURE_COLUMNS).intersection(set(POST_TRIP_LEAKAGE_COLUMNS) | {"fare_amount"})
    if leaked:
        raise ValueError(f"Data leakage detected in ML_FEATURE_COLUMNS: {sorted(leaked)}")

    ml_cols = ["trip_record_key", "batch_wave", "tpep_pickup_datetime"] + ML_FEATURE_COLUMNS + ["fare_amount"]
    df_ml = df_silver[ml_cols].dropna(subset=ML_FEATURE_COLUMNS + ["fare_amount"]).reset_index(drop=True)
    if gold_ml_dir.exists():
        for stale in gold_ml_dir.glob("*.parquet"):
            stale.unlink()
    gold_ml_dir.mkdir(parents=True, exist_ok=True)
    ml_file = gold_ml_dir / "ml_features.parquet"
    pq.write_table(pa.Table.from_pandas(df_ml, preserve_index=False), ml_file, compression="snappy")

    # 2. Gold Zone Summary (Pickup Summary)
    zone_summary = generate_zone_summary(df_silver)
    validate_gold_zone_summary_contract(zone_summary)
    zs_dir = gold_out_root / "zone_summary"
    (zs_dir / "parquet").mkdir(parents=True, exist_ok=True)
    (zs_dir / "csv").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(zone_summary, preserve_index=False),
        zs_dir / "parquet" / "zone_summary.parquet",
        compression="snappy",
    )
    zone_summary.to_csv(zs_dir / "csv" / "zone_summary.csv", index=False)

    # 3. Load 100% Population Aggregates (dari year_parquet). Fallback ke Silver
    #    hanya diizinkan secara eksplisit, karena skalanya berbeda drastis.
    agg_dir = raw_dir / "population_aggregates"
    daily_file = agg_dir / "daily_corporate_raw.parquet"
    od_file = agg_dir / "od_route_raw.parquet"
    hourly_file = agg_dir / "hourly_demand_raw.parquet"
    has_aggregates = daily_file.exists() and od_file.exists() and hourly_file.exists()

    if has_aggregates:
        watermark_path = raw_dir / "watermark.json"
        if year is not None and watermark_path.exists():
            try:
                watermark_year = int(json.loads(watermark_path.read_text(encoding="utf-8")).get("year"))
            except (TypeError, ValueError, json.JSONDecodeError):
                watermark_year = None
            if watermark_year is not None and watermark_year != int(year):
                raise RuntimeError(
                    f"Population aggregates dibangun untuk year={watermark_year}, tetapi medallion "
                    f"meminta year={year}. Jalankan ingest ulang untuk tahun tersebut."
                )

        daily_raw = pd.read_parquet(daily_file)
        od_raw = pd.read_parquet(od_file)
        hourly_raw = pd.read_parquet(hourly_file)

        # Safety net for historical files that may contain multiple years.
        if year is not None and "pickup_date" in daily_raw.columns:
            pickup_dt = pd.to_datetime(daily_raw["pickup_date"], errors="coerce")
            before = len(daily_raw)
            daily_raw = daily_raw[pickup_dt.dt.year == int(year)].reset_index(drop=True)
            logger.info(f"Population aggregates filtered to year={year}: {before} -> {len(daily_raw)} daily rows")

        if daily_raw.empty:
            raise RuntimeError(
                f"Population aggregates untuk year={year} kosong setelah filter. Periksa `watermark.json`."
            )
        agg_source = "full_year_population"
    elif require_population_aggregates:
        missing = [str(p) for p in (daily_file, od_file, hourly_file) if not p.exists()]
        raise FileNotFoundError(
            "Population aggregates wajib ada tetapi tidak ditemukan: " + ", ".join(missing) +
            ". Jalankan `python -m src.pipeline --mode year_parquet` untuk membangunnya."
        )
    else:
        daily_raw, od_raw, hourly_raw = _fallback_aggregates_from_silver(df_silver)
        agg_source = "silver_table_fallback"
        logger.warning(
            "Population aggregates tidak ada; memakai fallback eksplisit dari Silver "
            "(hanya untuk test/benchmark, bukan produksi)."
        )

    daily_argo = generate_daily_corporate_argo(daily_raw)
    od_summary = generate_od_route_summary(od_raw, df_zones)
    hourly_demand = generate_hourly_demand(hourly_raw, df_zones)

    for folder, df_tbl, fname in [
        ("daily_corporate_argo", daily_argo, "daily_corporate_argo"),
        ("od_route_summary", od_summary, "od_route_summary"),
        ("hourly_demand", hourly_demand, "hourly_demand"),
    ]:
        out_dir = gold_out_root / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df_tbl, preserve_index=False), out_dir / f"{fname}.parquet")
        df_tbl.to_csv(out_dir / f"{fname}.csv", index=False)

    bench_df = _build_format_benchmark(raw_dir, silver_root, gold_out_root)
    logger.info(
        f"[Gold Stage COMPLETE] ml_features={len(df_ml):,}, daily_argo={len(daily_argo):,}, "
        f"od_routes={len(od_summary):,}, hourly={len(hourly_demand):,} ({agg_source})"
    )
    return {
        "ml_features_rows": int(len(df_ml)),
        "daily_argo_rows": int(len(daily_argo)),
        "od_route_rows": int(len(od_summary)),
        "hourly_demand_rows": int(len(hourly_demand)),
        "aggregates_source": agg_source,
        "benchmark_formats": bench_df.to_dict(orient="records"),
    }


def upload_medallion_to_azure(
    silver_root: Path = SILVER_ROOT_DIR,
    gold_ml_dir: Path = GOLD_CACHE_ML_DIR,
    gold_out_root: Path = GOLD_OUT_ROOT,
    prune_before_upload: bool = False,
) -> dict:
    """
    Sinkronkan Silver & Gold ke ADLS Gen2 dengan urutan aman:
    upload dulu (fail-closed), baru hapus shard usang yang tidak ikut terunggah.
    Ini mencegah data hilang ketika upload gagal di tengah jalan.
    """
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", AZURE_STORAGE_ACCOUNT)
    os.environ.setdefault("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)

    if prune_before_upload:
        logger.warning("`prune_before_upload` tidak lagi didukung; memakai upload-then-stale-prune.")

    details: dict[str, dict] = {}
    for name, local_dir, blob_prefix in [
        ("silver_parquet", silver_root / "parquet" / "trips_enriched", "silver/parquet/trips_enriched"),
        ("silver_orc", silver_root / "orc" / "trips_enriched", "silver/orc/trips_enriched"),
        ("silver_delta", silver_root / "delta" / "trips_enriched", "silver/delta/trips_enriched"),
    ]:
        details[name] = sync_directory_to_blob(local_dir, blob_prefix)

    ml_blob = "gold/ml_features/ml_features.parquet"
    upload_file_to_blob(gold_ml_dir / "ml_features.parquet", ml_blob, raise_on_error=True)
    details["gold_ml_features"] = {
        "uploaded": 1,
        "pruned": prune_stale_blobs("gold/ml_features", {ml_blob}),
    }

    for name in (
        "zone_summary",
        "spark_format_benchmark",
        "daily_corporate_argo",
        "od_route_summary",
        "hourly_demand",
    ):
        details[f"gold_{name}"] = sync_directory_to_blob(gold_out_root / name, f"gold/{name}")

    silver_files = sum(details[k]["uploaded"] for k in ("silver_parquet", "silver_orc", "silver_delta"))
    gold_tables = sum(details[f"gold_{n}"]["uploaded"] for n in (
        "zone_summary", "spark_format_benchmark", "daily_corporate_argo", "od_route_summary", "hourly_demand"
    ))
    return {
        "pruned": sum(v["pruned"] for v in details.values()),
        "uploaded_total": sum(v["uploaded"] for v in details.values()),
        "silver_files": silver_files,
        "gold_ml_uploaded": details["gold_ml_features"]["uploaded"],
        "gold_tables_uploaded": gold_tables,
        "details": details,
    }


def run_medallion(
    raw_dir: Path = RAW_DATA_DIR,
    silver_root: Path = SILVER_ROOT_DIR,
    gold_ml_dir: Path = GOLD_CACHE_ML_DIR,
    gold_out_root: Path = GOLD_OUT_ROOT,
    year: int | None = None,
    upload_azure: bool = False,
    require_population_aggregates: bool = True,
) -> dict:
    df_raw_trips, df_zones_raw = _load_bronze_inputs(raw_dir, year=year)
    df_silver, df_zones, silver_info = build_silver_stage(
        df_raw_trips,
        df_zones_raw,
        silver_root=silver_root,
        valid_year=year,
    )
    if not silver_info.get("silver_verified"):
        raise RuntimeError("Silver stage did not pass verification; halting before Gold stage.")

    gold_info = build_gold_stage(
        df_silver,
        df_zones,
        raw_dir=raw_dir,
        silver_root=silver_root,
        gold_ml_dir=gold_ml_dir,
        gold_out_root=gold_out_root,
        year=year,
        require_population_aggregates=require_population_aggregates,
    )

    azure_status = {}
    if upload_azure:
        azure_status = upload_medallion_to_azure(
            silver_root=silver_root,
            gold_ml_dir=gold_ml_dir,
            gold_out_root=gold_out_root,
        )

    return {
        "silver": silver_info,
        "gold": gold_info,
        "azure": azure_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential Bronze -> Silver -> Gold Medallion Pipeline")
    parser.add_argument("--year", type=int, default=None, help="Filter tahun periode data (mis. 2024)")
    parser.add_argument("--upload-azure", action="store_true", help="Unggah Silver & Gold bersih ke ADLS Gen2")
    parser.add_argument(
        "--allow-aggregate-fallback",
        action="store_true",
        help="Izinkan fallback agregat dari Silver bila population_aggregates tidak ada (khusus test)",
    )
    args = parser.parse_args()

    res = run_medallion(
        year=args.year,
        upload_azure=args.upload_azure,
        require_population_aggregates=not args.allow_aggregate_fallback,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
