from __future__ import annotations

import logging
import pandas as pd
from src.config import (
    MAX_DURATION_MINUTES,
    MAX_PASSENGERS,
    MAX_TRIP_DISTANCE_MILES,
    MIN_DURATION_MINUTES,
    MIN_FARE,
    MIN_PASSENGERS,
    MIN_TOTAL,
    NYC_MAX_LAT,
    NYC_MAX_LON,
    NYC_MIN_LAT,
    NYC_MIN_LON,
    REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS,
    REQUIRED_GOLD_DAILY_ARGO_COLUMNS,
    REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS,
    REQUIRED_GOLD_OD_ROUTE_COLUMNS,
    REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
)

logger = logging.getLogger(__name__)


class DataContractError(Exception):
    """Raised when data violates structural schema or business rules."""
    pass


def _assert_required_columns(df: pd.DataFrame, required_cols: list[str], contract_name: str) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise DataContractError(f"{contract_name} schema violation: missing columns {missing}")


def validate_bronze_schema(df: pd.DataFrame) -> None:
    """Validate that all 19 required raw trip columns exist in the DataFrame."""
    df.columns = [c.lower().strip() for c in df.columns]
    _assert_required_columns(df, REQUIRED_RAW_TRIP_COLUMNS, "Bronze")
    logger.info("Bronze schema contract verified (all 19 required columns present).")


def clean_and_filter_trips(
    df: pd.DataFrame,
    valid_year: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply strict Silver business rules and data contract filters:
    - fare_amount >= MIN_FARE ($2.50) and total_amount >= MIN_TOTAL ($2.50)
    - 0 < trip_distance <= 500 miles
    - 1.0 <= trip_duration_minutes <= 1440 minutes
    - 1 <= passenger_count <= 6 (clean for passenger demand & corporate forecasting)
    - valid timestamps (optionally pinned to `valid_year`) and location IDs [1..265]
    """
    df = df.copy()
    validate_bronze_schema(df)
    initial_count = len(df)
    drop_reasons = {
        "initial_count": initial_count,
        "negative_fare_or_total": 0,
        "invalid_distance": 0,
        "invalid_duration": 0,
        "invalid_passenger_count": 0,
        "out_of_period": 0,
        "parse_error": 0,
        "final_valid_count": 0,
    }

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")

    valid_dt_mask = df["tpep_pickup_datetime"].notna() & df["tpep_dropoff_datetime"].notna()
    drop_reasons["parse_error"] += int((~valid_dt_mask).sum())
    df = df[valid_dt_mask].copy()

    if valid_year is not None:
        mask_year = df["tpep_pickup_datetime"].dt.year == int(valid_year)
        drop_reasons["out_of_period"] += int((~mask_year).sum())
        df = df[mask_year].copy()

    df["trip_duration_minutes"] = (
        (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    )

    for col in ["fare_amount", "total_amount", "trip_distance", "passenger_count", "pulocationid", "dolocationid"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter 1: Minimum legal base fare & total
    mask_fare = (df["fare_amount"] >= MIN_FARE) & (df["total_amount"] >= MIN_TOTAL)
    drop_reasons["negative_fare_or_total"] += int((~mask_fare).sum())
    df = df[mask_fare].copy()

    # Filter 2: Realistic trip distance
    mask_dist = (df["trip_distance"] > 0) & (df["trip_distance"] <= MAX_TRIP_DISTANCE_MILES)
    drop_reasons["invalid_distance"] += int((~mask_dist).sum())
    df = df[mask_dist].copy()

    # Filter 3: Strict duration >= 1.0 min (eliminaates corrupt <60s micro-trips)
    mask_duration = (df["trip_duration_minutes"] >= MIN_DURATION_MINUTES) & (
        df["trip_duration_minutes"] <= MAX_DURATION_MINUTES
    )
    drop_reasons["invalid_duration"] += int((~mask_duration).sum())
    df = df[mask_duration].copy()

    # Filter 4: Clean passenger count [1..6]
    mask_pax = (
        df["passenger_count"].notna()
        & (df["passenger_count"] >= MIN_PASSENGERS)
        & (df["passenger_count"] <= MAX_PASSENGERS)
    )
    drop_reasons["invalid_passenger_count"] += int((~mask_pax).sum())
    df = df[mask_pax].copy()

    # Filter 5: Valid Location IDs (1 to 265)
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
    """Validate that taxi zone reference lookup is non-empty and has required columns."""
    _assert_required_columns(df_zones, ["locationid", "zone", "borough"], "Taxi zones")
    if df_zones.empty:
        raise DataContractError("Taxi zones reference table cannot be empty.")

    if "centroid_lat" in df_zones.columns and "centroid_lon" in df_zones.columns:
        valid_centroids = df_zones.dropna(subset=["centroid_lat", "centroid_lon"])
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
    """Validate that the Silver enriched table matches the Synapse SQL & ML schema contract."""
    _assert_required_columns(df_enriched, REQUIRED_SILVER_COLUMNS, "Silver")
    if df_enriched.empty:
        raise DataContractError("Silver enriched table cannot be empty.")
    logger.info(f"Silver schema contract verified ({len(REQUIRED_SILVER_COLUMNS)} required columns present).")


def validate_gold_zone_summary_contract(df_summary: pd.DataFrame) -> None:
    """Validate Gold zone_summary schema contract."""
    _assert_required_columns(df_summary, REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS, "Gold zone_summary")
    if (df_summary["trip_count"] < 0).any():
        raise DataContractError("Gold zone_summary contains negative trip_count.")
    logger.info("Gold zone_summary schema contract verified.")


def validate_gold_daily_argo_contract(df_daily: pd.DataFrame) -> None:
    """Validate Gold daily_corporate_argo schema contract."""
    _assert_required_columns(df_daily, REQUIRED_GOLD_DAILY_ARGO_COLUMNS, "Gold daily_corporate_argo")
    if df_daily.empty:
        raise DataContractError("Gold daily_corporate_argo cannot be empty.")


def validate_gold_od_route_contract(df_od: pd.DataFrame) -> None:
    """Validate Gold od_route_summary schema contract."""
    _assert_required_columns(df_od, REQUIRED_GOLD_OD_ROUTE_COLUMNS, "Gold od_route_summary")
    if df_od.empty:
        raise DataContractError("Gold od_route_summary cannot be empty.")


def validate_gold_hourly_demand_contract(df_hourly: pd.DataFrame) -> None:
    """Validate Gold hourly_demand schema contract."""
    _assert_required_columns(df_hourly, REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS, "Gold hourly_demand")
    if df_hourly.empty:
        raise DataContractError("Gold hourly_demand cannot be empty.")


def validate_gold_corporate_forecast_contract(df_fc: pd.DataFrame) -> None:
    """Validate Gold corporate_forecast schema contract."""
    _assert_required_columns(df_fc, REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS, "Gold corporate_forecast")
    if df_fc.empty:
        raise DataContractError("Gold corporate_forecast cannot be empty.")
