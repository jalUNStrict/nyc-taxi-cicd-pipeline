import logging
import pandas as pd
from src.config import (
    MAX_DURATION_MINUTES,
    MAX_TRIP_DISTANCE_MILES,
    MIN_FARE,
    MIN_TOTAL,
    NYC_MAX_LAT,
    NYC_MAX_LON,
    NYC_MIN_LAT,
    NYC_MIN_LON,
    REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
)

logger = logging.getLogger(__name__)


class DataContractError(Exception):
    """Raised when data violates structural schema or business rules."""
    pass


def validate_bronze_schema(df: pd.DataFrame) -> None:
    """
    Validate that all 19 required raw trip columns exist in the DataFrame.
    """
    # Normalize column names to lowercase
    df.columns = [c.lower().strip() for c in df.columns]
    missing = [col for col in REQUIRED_RAW_TRIP_COLUMNS if col not in df.columns]
    if missing:
        raise DataContractError(f"Bronze schema violation: missing required columns {missing}")
    logger.info("Bronze schema contract verified (all 19 required columns present).")


def clean_and_filter_trips(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Apply business rules and data contract filters:
    - fare_amount >= 0 and total_amount >= 0
    - 0 < trip_distance <= 500 miles
    - 0 < trip_duration_minutes <= 1440 minutes
    - valid timestamps and location IDs
    """
    validate_bronze_schema(df)
    initial_count = len(df)
    drop_reasons = {
        "initial_count": initial_count,
        "negative_fare_or_total": 0,
        "invalid_distance": 0,
        "invalid_duration": 0,
        "parse_error": 0,
        "final_valid_count": 0,
    }

    df = df.copy()

    # Parse timestamps
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")

    # Remove rows where datetime conversion failed
    valid_dt_mask = df["tpep_pickup_datetime"].notna() & df["tpep_dropoff_datetime"].notna()
    drop_reasons["parse_error"] += int((~valid_dt_mask).sum())
    df = df[valid_dt_mask].copy()

    # Calculate trip duration
    df["trip_duration_minutes"] = (
        (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    )

    # Cast numeric columns
    for col in ["fare_amount", "total_amount", "trip_distance", "pulocationid", "dolocationid"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter 1: Non-negative fare & total amount
    mask_fare = (df["fare_amount"] >= MIN_FARE) & (df["total_amount"] >= MIN_TOTAL)
    drop_reasons["negative_fare_or_total"] += int((~mask_fare).sum())
    df = df[mask_fare].copy()

    # Filter 2: Realistic trip distance
    mask_dist = (df["trip_distance"] > 0) & (df["trip_distance"] <= MAX_TRIP_DISTANCE_MILES)
    drop_reasons["invalid_distance"] += int((~mask_dist).sum())
    df = df[mask_dist].copy()

    # Filter 3: Realistic duration
    mask_duration = (df["trip_duration_minutes"] > 0) & (df["trip_duration_minutes"] <= MAX_DURATION_MINUTES)
    drop_reasons["invalid_duration"] += int((~mask_duration).sum())
    df = df[mask_duration].copy()

    # Filter 4: Valid Location IDs (1 to 265)
    mask_loc = (
        df["pulocationid"].notna()
        & df["dolocationid"].notna()
        & (df["pulocationid"] >= 1)
        & (df["pulocationid"] <= 265)
        & (df["dolocationid"] >= 1)
        & (df["dolocationid"] <= 265)
    )
    drop_reasons["parse_error"] += int((~mask_loc).sum())
    df = df[mask_loc].copy()

    drop_reasons["final_valid_count"] = len(df)
    valid_pct = (len(df) / initial_count * 100.0) if initial_count > 0 else 0.0
    logger.info(
        f"Data cleaning finished: {len(df)}/{initial_count} rows ({valid_pct:.2f}%) valid. Drop reasons: {drop_reasons}"
    )
    return df, drop_reasons


def validate_zones_contract(df_zones: pd.DataFrame) -> None:
    """
    Validate that taxi zone reference lookup is non-empty and has required columns.
    """
    required_zone_cols = ["locationid", "zone", "borough"]
    for col in required_zone_cols:
        if col not in df_zones.columns:
            raise DataContractError(f"Taxi zones missing required column: {col}")

    if df_zones.empty:
        raise DataContractError("Taxi zones reference table cannot be empty.")

    # Check coordinate bounds if centroid columns exist
    if "centroid_lat" in df_zones.columns and "centroid_lon" in df_zones.columns:
        valid_centroids = df_zones.dropna(subset=["centroid_lat", "centroid_lon"])
        # Only check bounds for NYC zones (exclude Unknown / outside NYC)
        nyc_zones = valid_centroids[~valid_centroids["borough"].str.lower().isin(["unknown", "n/a"])]
        if not nyc_zones.empty:
            out_lat = nyc_zones[(nyc_zones["centroid_lat"] < NYC_MIN_LAT) | (nyc_zones["centroid_lat"] > NYC_MAX_LAT)]
            out_lon = nyc_zones[(nyc_zones["centroid_lon"] < NYC_MIN_LON) | (nyc_zones["centroid_lon"] > NYC_MAX_LON)]
            if len(out_lat) > 0 or len(out_lon) > 0:
                logger.warning(
                    f"Found {len(out_lat)} lat and {len(out_lon)} lon coordinates outside standard NYC bounds."
                )

    logger.info("Taxi zones reference contract verified.")


def validate_silver_contract(df_enriched: pd.DataFrame) -> None:
    """
    Validate that the Silver enriched table matches the Synapse SQL & ML schema contract.
    """
    missing = [col for col in REQUIRED_SILVER_COLUMNS if col not in df_enriched.columns]
    if missing:
        raise DataContractError(f"Silver schema sync violation: missing columns {missing}")

    if df_enriched.empty:
        raise DataContractError("Silver enriched table cannot be empty.")

    logger.info(f"Silver schema contract verified ({len(REQUIRED_SILVER_COLUMNS)} required columns present).")


def validate_gold_zone_summary_contract(df_summary: pd.DataFrame) -> None:
    """
    Validate that Gold zone_summary output matches the Power BI reporting schema contract.
    """
    missing = [col for col in REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS if col not in df_summary.columns]
    if missing:
        raise DataContractError(f"Gold zone_summary schema violation: missing columns {missing}")

    if (df_summary["trip_count"] < 0).any():
        raise DataContractError("Gold zone_summary contains negative trip_count.")

    logger.info("Gold zone_summary schema contract verified.")
