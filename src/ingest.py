import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.config import (
    BATCH_LIMIT,
    DEFAULT_INGEST_YEAR,
    DEFAULT_SAMPLE_PER_MONTH,
    MAX_DURATION_MINUTES,
    MAX_PASSENGERS,
    MAX_RETRIES,
    MAX_TRIP_DISTANCE_MILES,
    MILES_TO_KM,
    MIN_DURATION_MINUTES,
    MIN_FARE,
    MIN_PASSENGERS,
    MIN_TOTAL,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    REQUIRED_RAW_TRIP_COLUMNS,
    RETRY_DELAY_SECONDS,
    SAMPLE_DATA_DIR,
    TLC_PARQUET_BASE_URL,
    TRIPS_ENDPOINT_DEFAULT,
    ZONES_ENDPOINT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fetch_taxi_trips(
    batch_number: int = 1,
    limit: int = BATCH_LIMIT,
    offset: int | None = None,
    use_fixture: bool = False,
    endpoint_url: str = TRIPS_ENDPOINT_DEFAULT,
    run_id: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Ingest a batch of NYC Yellow Taxi records from Socrata REST API or local fixture.
    """
    if batch_number < 1:
        raise ValueError(f"batch_number must be >= 1, got {batch_number}")
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    run_id = run_id or generate_run_id()
    if offset is None:
        offset = (batch_number - 1) * limit

    logger.info(f"Starting Ingestion Batch {batch_number}: limit={limit}, offset={offset}, fixture={use_fixture}")

    if use_fixture:
        fixture_file = SAMPLE_DATA_DIR / "sample_trips.csv"
        if not fixture_file.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_file}")
        df = pd.read_csv(fixture_file)
        logger.info(f"Loaded {len(df)} rows from offline fixture: {fixture_file}")
    else:
        sep = "&" if "?" in endpoint_url else "?"
        url = f"{endpoint_url}{sep}$limit={limit}&$offset={offset}&$order=:id"
        logger.info(f"Requesting Socrata API: {url}")

        token = os.getenv("SOCRATA_APP_TOKEN", "").strip()
        req_kwargs = {"timeout": REQUEST_TIMEOUT_SECONDS}
        if token:
            req_kwargs["headers"] = {"X-App-Token": token}

        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(url, **req_kwargs)
                response.raise_for_status()
                # Read CSV into pandas DataFrame
                from io import StringIO
                df = pd.read_csv(StringIO(response.text))
                logger.info(f"Successfully fetched {len(df)} rows on attempt {attempt}")
                break
            except Exception as e:
                last_error = e
                logger.warning(f"Attempt {attempt}/{MAX_RETRIES} failed: {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
        else:
            raise RuntimeError(f"Failed to fetch data from {url} after {MAX_RETRIES} attempts: {last_error}")

    now = datetime.now(timezone.utc)
    partition_path = (
        RAW_DATA_DIR
        / "trips"
        / f"year={now.year}"
        / f"month={now.month:02d}"
        / f"batch={batch_number:02d}"
        / f"run={run_id}"
    )
    partition_path.mkdir(parents=True, exist_ok=True)
    raw_csv_path = partition_path / "trips_raw.csv"
    df.to_csv(raw_csv_path, index=False)

    metadata_path = partition_path / "run_metadata.json"
    metadata = {
        "run_id": run_id,
        "batch_number": batch_number,
        "limit": limit,
        "offset": offset,
        "order_by": ":id",
        "row_count": len(df),
        "source": "fixture" if use_fixture else endpoint_url,
        "timestamp_utc": now.isoformat(),
        "local_path": str(raw_csv_path),
        "metadata_path": str(metadata_path),
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved Bronze raw data: {raw_csv_path}")
    return df, metadata


def fetch_taxi_zones(use_fixture: bool = False) -> tuple[pd.DataFrame, Path]:
    """
    Ingest NYC Taxi Zone reference definitions and polygon geometry.
    """
    logger.info(f"Fetching Taxi Zones (fixture={use_fixture})")
    zones_dir = RAW_DATA_DIR / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    zones_raw_path = zones_dir / "zones_raw.json"

    if use_fixture:
        fixture_file = SAMPLE_DATA_DIR / "sample_zones.json"
        with open(fixture_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(zones_raw_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        df_zones = pd.DataFrame(data)
    else:
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(ZONES_ENDPOINT, timeout=REQUEST_TIMEOUT_SECONDS)
                response.raise_for_status()
                data = response.json()
                with open(zones_raw_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                df_zones = pd.DataFrame(data)
                break
            except Exception as e:
                last_error = e
                logger.warning(f"Zones attempt {attempt}/{MAX_RETRIES} failed: {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)
        else:
            raise RuntimeError(f"Failed to fetch taxi zones: {last_error}")

    logger.info(f"Saved Taxi Zones ({len(df_zones)} entries): {zones_raw_path}")
    return df_zones, zones_raw_path


def _clean_monthly_parquet_frame(df: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    """Normalisasi nama kolom & saring ketat satu bulan Parquet resmi TLC."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    for col in REQUIRED_RAW_TRIP_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    pu_dt = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    do_dt = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    dur_min = (do_dt - pu_dt).dt.total_seconds() / 60.0

    fare = pd.to_numeric(df["fare_amount"], errors="coerce")
    total = pd.to_numeric(df["total_amount"], errors="coerce")
    dist = pd.to_numeric(df["trip_distance"], errors="coerce")
    pax = pd.to_numeric(df["passenger_count"], errors="coerce")
    pu_id = pd.to_numeric(df["pulocationid"], errors="coerce")
    do_id = pd.to_numeric(df["dolocationid"], errors="coerce")

    mask = (
        pu_dt.notna()
        & do_dt.notna()
        & (pu_dt.dt.year == year)
        & (pu_dt.dt.month == month)
        & (fare >= MIN_FARE)
        & (total >= MIN_TOTAL)
        & (dist > 0.0)
        & (dist <= MAX_TRIP_DISTANCE_MILES)
        & (dur_min >= MIN_DURATION_MINUTES)
        & (dur_min <= MAX_DURATION_MINUTES)
        & pax.notna()
        & (pax >= MIN_PASSENGERS)
        & (pax <= MAX_PASSENGERS)
        & pu_id.between(1, 265)
        & do_id.between(1, 265)
    )
    cleaned = df.loc[mask, REQUIRED_RAW_TRIP_COLUMNS].copy()
    cleaned["tpep_pickup_datetime"] = pu_dt.loc[mask]
    cleaned["tpep_dropoff_datetime"] = do_dt.loc[mask]
    cleaned["trip_duration_minutes_tmp"] = dur_min.loc[mask]
    return cleaned


def _download_monthly_parquet(url: str, dest_path: Path) -> None:
    last_err = None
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


def ingest_tlc_year_parquet(
    year: int = DEFAULT_INGEST_YEAR,
    months: list[int] | None = None,
    sample_per_month: int = DEFAULT_SAMPLE_PER_MONTH,
    base_url: str = TLC_PARQUET_BASE_URL,
    raw_root: Path | None = None,
) -> dict:
    """
    Unduh & proses data 1 tahun penuh NYC Yellow Taxi langsung dari CloudFront Parquet resmi TLC.

    Menghasilkan:
    1) Sampel terstratifikasi >= 100.000 baris lintas 12 bulan ke `raw/trips/year=YYYY/month=MM/trips_raw.parquet`
    2) Sampel CSV ke `raw/trips_benchmark_csv/trips_sample.csv` agar RQ1 CSV vs Parquet vs Delta tetap berjalan
    3) Agregat populasi penuh (100% semua trip tahun tersebut) untuk Forecasting Corporate Argo, OD Rute, & Jam
    """
    target_months = months or list(range(1, 13))
    out_raw = raw_root or RAW_DATA_DIR
    trips_root = out_raw / "trips" / f"year={year}"
    agg_root = out_raw / "population_aggregates"
    csv_root = out_raw / "trips_benchmark_csv"
    agg_root.mkdir(parents=True, exist_ok=True)
    csv_root.mkdir(parents=True, exist_ok=True)

    daily_parts: list[pd.DataFrame] = []
    od_parts: list[pd.DataFrame] = []
    hourly_parts: list[pd.DataFrame] = []
    csv_benchmark_parts: list[pd.DataFrame] = []

    total_raw_rows = 0
    total_valid_rows = 0
    total_sampled_rows = 0
    month_files: list[Path] = []
    csv_per_month_cap = max(1000, min(sample_per_month, 5000))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for m in target_months:
            url = f"{base_url.rstrip('/')}/yellow_tripdata_{year}-{m:02d}.parquet"
            local_tmp = tmp_path / f"yellow_tripdata_{year}-{m:02d}.parquet"
            logger.info(f"[{year}-{m:02d}] Mengunduh TLC Parquet: {url}")
            _download_monthly_parquet(url, local_tmp)

            with open(local_tmp, "rb") as pq_fh:
                pf = pq.ParquetFile(pq_fh)
                month_raw_rows = int(pf.metadata.num_rows)
                raw_df = pf.read(columns=None).to_pandas()
                del pf
            total_raw_rows += month_raw_rows
            cleaned = _clean_monthly_parquet_frame(raw_df, year=year, month=m)
            del raw_df

            valid_n = len(cleaned)
            total_valid_rows += valid_n
            if valid_n == 0:
                logger.warning(f"[{year}-{m:02d}] 0 baris valid setelah penyaringan.")
                local_tmp.unlink(missing_ok=True)
                continue

            # 1) Hitung agregat 100% populasi penuh bulan ini
            pu_dt = cleaned["tpep_pickup_datetime"]
            cleaned["pickup_date_tmp"] = pu_dt.dt.strftime("%Y-%m-%d")
            cleaned["pickup_hour_tmp"] = pu_dt.dt.hour.astype(int)
            cleaned["is_weekend_tmp"] = (pu_dt.dt.day_of_week >= 5).astype(int)
            cleaned["vendorid"] = pd.to_numeric(cleaned["vendorid"], errors="coerce").fillna(1).astype(int)
            cleaned["pulocationid"] = cleaned["pulocationid"].astype(int)
            cleaned["dolocationid"] = cleaned["dolocationid"].astype(int)
            cleaned["passenger_count"] = cleaned["passenger_count"].astype(int)

            daily_m = cleaned.groupby(["pickup_date_tmp", "vendorid"], as_index=False).agg(
                trip_orders=("fare_amount", "count"),
                total_passengers=("passenger_count", "sum"),
                total_distance_miles=("trip_distance", "sum"),
                total_fare_usd=("fare_amount", "sum"),
                total_revenue_usd=("total_amount", "sum"),
            ).rename(columns={"pickup_date_tmp": "pickup_date"})
            daily_m["total_km"] = daily_m["total_distance_miles"] * MILES_TO_KM
            daily_parts.append(daily_m)

            od_m = cleaned.groupby(["pulocationid", "dolocationid"], as_index=False).agg(
                trip_count=("fare_amount", "count"),
                total_passengers=("passenger_count", "sum"),
                sum_distance_miles=("trip_distance", "sum"),
                sum_duration_minutes=("trip_duration_minutes_tmp", "sum"),
                sum_fare_usd=("fare_amount", "sum"),
                total_revenue_usd=("total_amount", "sum"),
            )
            od_parts.append(od_m)

            hourly_m = cleaned.groupby(["pulocationid", "pickup_hour_tmp", "is_weekend_tmp"], as_index=False).agg(
                trip_orders=("fare_amount", "count"),
                total_passengers=("passenger_count", "sum"),
            ).rename(columns={"pickup_hour_tmp": "pickup_hour", "is_weekend_tmp": "is_weekend"})
            hourly_parts.append(hourly_m)

            # 2) Ambil sampel merata lintas bulan & hari (deterministik)
            n_sample = min(sample_per_month, valid_n)
            sample_idx = np.linspace(0, valid_n - 1, num=n_sample, dtype=int)
            sampled = cleaned.iloc[sample_idx][REQUIRED_RAW_TRIP_COLUMNS].copy()
            sampled["batch_wave"] = int(m)
            for dt_col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
                sampled[dt_col] = pd.to_datetime(sampled[dt_col]).dt.strftime("%Y-%m-%dT%H:%M:%S")

            m_dir = trips_root / f"month={m:02d}"
            m_dir.mkdir(parents=True, exist_ok=True)
            m_file = m_dir / "trips_raw.parquet"
            pq.write_table(pa.Table.from_pandas(sampled, preserve_index=False), m_file, compression="snappy")
            month_files.append(m_file)
            total_sampled_rows += len(sampled)

            csv_benchmark_parts.append(sampled[REQUIRED_RAW_TRIP_COLUMNS].head(csv_per_month_cap))
            local_tmp.unlink(missing_ok=True)
            logger.info(
                f"[{year}-{m:02d}] Raw={month_raw_rows:,}, Valid={valid_n:,}, Sampled={len(sampled):,}"
            )

    if not month_files:
        raise RuntimeError(f"Tidak ada data valid untuk tahun {year}.")

    daily_raw = pd.concat(daily_parts, ignore_index=True)
    od_raw = pd.concat(od_parts, ignore_index=True)
    hourly_raw = pd.concat(hourly_parts, ignore_index=True)
    csv_sample_df = pd.concat(csv_benchmark_parts, ignore_index=True)

    daily_path = agg_root / "daily_corporate_raw.parquet"
    od_path = agg_root / "od_route_raw.parquet"
    hourly_path = agg_root / "hourly_demand_raw.parquet"
    csv_path = csv_root / "trips_sample.csv"

    pq.write_table(pa.Table.from_pandas(daily_raw, preserve_index=False), daily_path, compression="snappy")
    pq.write_table(pa.Table.from_pandas(od_raw, preserve_index=False), od_path, compression="snappy")
    pq.write_table(pa.Table.from_pandas(hourly_raw, preserve_index=False), hourly_path, compression="snappy")
    csv_sample_df.to_csv(csv_path, index=False)

    manifest = {
        "year": year,
        "months": target_months,
        "source": "tlc_cloudfront_parquet",
        "source_pattern": f"{base_url.rstrip('/')}/yellow_tripdata_{year}-MM.parquet",
        "total_population_raw_rows": int(total_raw_rows),
        "total_population_valid_rows": int(total_valid_rows),
        "total_sampled_bronze_rows": int(total_sampled_rows),
        "unique_dates": int(daily_raw["pickup_date"].nunique()),
        "month_files_count": len(month_files),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_raw / "watermark.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        f"Selesai ingesti {year}: Populasi Valid={total_valid_rows:,}, Sampel Bronze={total_sampled_rows:,}, "
        f"Hari Unik={manifest['unique_dates']}"
    )
    return {
        "manifest": manifest,
        "trips_root": str(trips_root),
        "agg_root": str(agg_root),
        "csv_benchmark_path": str(csv_path),
        "watermark_path": str(out_raw / "watermark.json"),
    }
