import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests

from src.config import (
    BATCH_LIMIT,
    MAX_RETRIES,
    RAW_DATA_DIR,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_DELAY_SECONDS,
    SAMPLE_DATA_DIR,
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
    offset: int = None,
    use_fixture: bool = False,
    endpoint_url: str = TRIPS_ENDPOINT_DEFAULT,
    run_id: str = None,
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

        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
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
                    time.sleep(RETRY_DELAY_SECONDS)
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
    now = datetime.now(timezone.utc)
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
                    time.sleep(RETRY_DELAY_SECONDS)
        else:
            raise RuntimeError(f"Failed to fetch taxi zones: {last_error}")

    logger.info(f"Saved Taxi Zones ({len(df_zones)} entries): {zones_raw_path}")
    return df_zones, zones_raw_path
