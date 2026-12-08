from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_VENDOR_IDS,
    BUSINESS_TIMEZONE,
    MAX_DURATION_MINUTES,
    MAX_PASSENGERS,
    MAX_TRIP_DISTANCE_MILES,
    MIN_DURATION_MINUTES,
    MIN_PASSENGERS,
    MIN_SILVER_VALID_ROWS,
    NYC_MAX_LAT,
    NYC_MAX_LON,
    NYC_MIN_LAT,
    NYC_MIN_LON,
    RAW_COLUMN_ALIASES,
    REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS,
    REQUIRED_GOLD_DAILY_ARGO_COLUMNS,
    REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS,
    REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS,
    REQUIRED_GOLD_OD_ROUTE_COLUMNS,
    REQUIRED_GOLD_RETRAINING_HISTORY_COLUMNS,
    REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
    TAXI_TYPES,
)

logger = logging.getLogger(__name__)


class DataContractError(Exception):
    """Raised when data violates structural schema, lineage, or quality gate contracts."""


def _assert_required_columns(df: pd.DataFrame, required_cols: list[str], contract_name: str) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise DataContractError(f"{contract_name} schema violation: missing columns {missing}")


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, trim whitespace, and apply canonical TLC/Socrata column aliases."""
    out = df.copy()
    renamed = []
    for col in out.columns:
        clean = str(col).lower().strip()
        renamed.append(RAW_COLUMN_ALIASES.get(clean, clean))
    out.columns = renamed
    return out


def validate_bronze_schema(df: pd.DataFrame, taxi_type: str | None = None) -> pd.DataFrame:
    """Validate required raw trip columns exist without synthesizing missing core metrics."""
    normalized = normalize_raw_columns(df)
    is_green = (taxi_type == "green") or (
        "taxi_type" in normalized.columns
        and (normalized["taxi_type"].dropna().astype(str).str.lower().str.strip() == "green").all()
        and len(normalized) > 0
    )
    if is_green and "airport_fee" not in normalized.columns:
        normalized["airport_fee"] = np.nan
    _assert_required_columns(normalized, REQUIRED_RAW_TRIP_COLUMNS, "Bronze")
    logger.info("Bronze schema contract verified (all 19 required columns present).")
    return normalized


def parse_business_timestamps(series: pd.Series, tz: str = BUSINESS_TIMEZONE) -> pd.Series:
    """
    Parse timestamps and normalize them to the NYC business timezone (`America/New_York`).
    - Naive timestamps are interpreted as NYC local wall-clock time.
    - Tz-aware timestamps (e.g. UTC) are converted to `America/New_York`.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = series
    else:
        parsed = pd.to_datetime(series, errors="coerce")

    if getattr(parsed.dt, "tz", None) is None:
        return parsed.dt.tz_localize(tz, nonexistent="NaT", ambiguous="NaT")
    return parsed.dt.tz_convert(tz)


def compute_deterministic_record_keys(
    df: pd.DataFrame,
    source_file_col: str = "source_file",
) -> tuple[pd.Series, int]:
    """
    Build deterministic `source_record_key` using SHA-256 over canonical fields plus a
    per-(source_file, fingerprint) occurrence index (`#<idx>`).

    Note: NYC TLC data does not provide an external trip primary key. This key
    deterministically identifies each record occurrence across Parquet/ORC/Delta
    without dropping identical-attribute trips silently.
    """
    if df.empty:
        return pd.Series([], dtype="object", index=df.index), 0

    src = (
        df[source_file_col].fillna("unknown").astype(str)
        if source_file_col in df.columns
        else pd.Series("unknown", index=df.index)
    )
    pu_dt = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    do_dt = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    pu_str = pu_dt.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("NaT")
    do_str = do_dt.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("NaT")

    def _num_str(col: str, decimals: int | None = None) -> pd.Series:
        vals = pd.to_numeric(df[col], errors="coerce")
        if decimals is None:
            return vals.map(lambda v: "" if pd.isna(v) or not np.isfinite(v) else str(int(v)))
        return vals.map(lambda v: "" if pd.isna(v) or not np.isfinite(v) else f"{float(v):.{decimals}f}")

    canonical = (
        src
        + "|"
        + _num_str("vendorid")
        + "|"
        + pu_str
        + "|"
        + do_str
        + "|"
        + _num_str("pulocationid")
        + "|"
        + _num_str("dolocationid")
        + "|"
        + _num_str("passenger_count")
        + "|"
        + _num_str("trip_distance", 4)
        + "|"
        + _num_str("fare_amount", 2)
        + "|"
        + _num_str("total_amount", 2)
    )
    base_hash = canonical.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())

    tmp = pd.DataFrame({"src": src, "hash": base_hash}, index=df.index)
    occ_idx = tmp.groupby(["src", "hash"], sort=False).cumcount()
    duplicate_candidate_count = int((occ_idx > 0).sum())
    keys = base_hash + "_" + occ_idx.astype(str)
    return keys, duplicate_candidate_count


def prepare_silver_trips(
    df: pd.DataFrame,
    run_id: str = "local",
    source_file: str = "bronze_input",
    valid_year: int | None = None,
    valid_months: list[int] | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    valid_years: list[int] | None = None,
    allowed_vendors: tuple[int, ...] | list[int] | None = ALLOWED_VENDOR_IDS,
    default_taxi_type: str = "yellow",
) -> tuple[pd.DataFrame, dict]:
    """
    Canonical Silver preprocessing & metric-specific quality flagging.

    Rules:
    - Schema violation raises `DataContractError`.
    - Unparseable pickup timestamps, out-of-period records, or unsupported `vendorid` values
      outside `allowed_vendors` (default `(1, 2)`) are dropped in Medallion Silver.
    - Missing/invalid `passenger_count`, `trip_distance`, or `dropoff_datetime` never drop
      valid trip orders or observed revenue; they are marked via metric-specific flags.
    - Identical-attribute rows are preserved with deterministic occurrence indices.
    """
    clean_default_type = str(default_taxi_type or "yellow").strip().lower()
    if clean_default_type not in TAXI_TYPES:
        clean_default_type = "yellow"
    work = validate_bronze_schema(df, taxi_type=clean_default_type if "taxi_type" not in df.columns else None)
    initial_count = len(work)

    if "taxi_type" not in work.columns:
        work["taxi_type"] = clean_default_type
    else:
        work["taxi_type"] = (
            work["taxi_type"].fillna(clean_default_type).astype(str).str.lower().str.strip()
        )
        work.loc[~work["taxi_type"].isin(TAXI_TYPES), "taxi_type"] = clean_default_type

    if "source_file" not in work.columns:
        work["source_file"] = source_file
    else:
        work["source_file"] = work["source_file"].fillna(source_file).astype(str)
    work["run_id"] = str(run_id)

    pu_dt = parse_business_timestamps(work["tpep_pickup_datetime"])
    do_dt = parse_business_timestamps(work["tpep_dropoff_datetime"])
    work["tpep_pickup_datetime"] = pu_dt
    work["tpep_dropoff_datetime"] = do_dt

    valid_pickup_mask = pu_dt.notna()
    parse_error_count = int((~valid_pickup_mask).sum())
    work = work.loc[valid_pickup_mask].copy()

    out_of_period_count = 0
    if not work.empty:
        pu_local = work["tpep_pickup_datetime"]
        period_mask = pd.Series(True, index=work.index)
        if valid_years:
            period_mask &= pu_local.dt.year.isin([int(y) for y in valid_years])
        elif valid_year is not None:
            period_mask &= pu_local.dt.year == int(valid_year)
        if valid_months:
            period_mask &= pu_local.dt.month.isin([int(m) for m in valid_months])
        if period_start:
            ps_raw = pd.Timestamp(period_start)
            start_dt = (
                ps_raw.tz_localize(BUSINESS_TIMEZONE)
                if ps_raw.tzinfo is None
                else ps_raw.tz_convert(BUSINESS_TIMEZONE)
            )
            period_mask &= pu_local >= start_dt
        if period_end:
            end_ts = pd.Timestamp(period_end)
            if end_ts.tzinfo is None:
                # Inclusive end-of-day if only YYYY-MM-DD is provided
                if len(str(period_end).strip()) == 10:
                    end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
                end_dt = end_ts.tz_localize(BUSINESS_TIMEZONE)
            else:
                end_dt = end_ts.tz_convert(BUSINESS_TIMEZONE)
            period_mask &= pu_local <= end_dt

        out_of_period_count = int((~period_mask).sum())
        work = work.loc[period_mask].copy()

    # Numeric casting with non-finite sanitization
    float_cols = [
        "passenger_count",
        "trip_distance",
        "ratecodeid",
        "payment_type",
        "fare_amount",
        "extra",
        "mta_tax",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "congestion_surcharge",
        "airport_fee",
    ]
    for col in float_cols:
        vals = pd.to_numeric(work[col], errors="coerce").astype(float)
        vals = vals.where(np.isfinite(vals), np.nan)
        work[col] = vals

    for id_col in ("vendorid", "pulocationid", "dolocationid"):
        vals = pd.to_numeric(work[id_col], errors="coerce")
        vals = vals.where(np.isfinite(vals), np.nan)
        work[id_col] = vals.round().astype("Int64")

    # Drop minority/unsupported/null vendors outside allowed corporate vendor IDs in Medallion Silver
    allowed_list = [int(v) for v in allowed_vendors] if allowed_vendors else None
    unsupported_vendor_count = 0
    if allowed_list is not None and not work.empty:
        valid_vendor_mask = work["vendorid"].notna() & work["vendorid"].isin(allowed_list)
        unsupported_vendor_count = int((~valid_vendor_mask).sum())
        work = work.loc[valid_vendor_mask].copy()

    # Duration (nullable when dropoff missing or < pickup)
    raw_dur = (work["tpep_dropoff_datetime"] - work["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    valid_raw_dur = work["tpep_dropoff_datetime"].notna() & raw_dur.notna() & np.isfinite(raw_dur) & (raw_dur >= 0.0)
    work["trip_duration_minutes"] = raw_dur.where(valid_raw_dur, np.nan)

    # Metric-specific quality flags
    work["is_valid_order"] = True
    work["revenue_observed"] = work["total_amount"].notna() & np.isfinite(work["total_amount"])
    work["amount_adjustment_flag"] = work["revenue_observed"] & (work["total_amount"] <= 0.0)
    work["passenger_count_observed"] = (
        work["passenger_count"].notna()
        & (work["passenger_count"] >= MIN_PASSENGERS)
        & (work["passenger_count"] <= MAX_PASSENGERS)
    )
    work["distance_observed"] = (
        work["trip_distance"].notna()
        & (work["trip_distance"] > 0.0)
        & (work["trip_distance"] <= MAX_TRIP_DISTANCE_MILES)
    )
    work["duration_observed"] = (
        work["trip_duration_minutes"].notna()
        & (work["trip_duration_minutes"] >= MIN_DURATION_MINUTES)
        & (work["trip_duration_minutes"] <= MAX_DURATION_MINUTES)
    )
    work["is_outlier_flagged"] = (
        (~work["distance_observed"])
        | (~work["duration_observed"])
        | work["amount_adjustment_flag"]
    )

    keys, duplicate_candidate_count = compute_deterministic_record_keys(work)
    work["source_record_key"] = keys

    quality_report = {
        "initial_count": int(initial_count),
        "quarantined_parse_error": parse_error_count,
        "quarantined_out_of_period": out_of_period_count,
        "quarantined_unsupported_vendor": unsupported_vendor_count,
        "rejected_total": parse_error_count + out_of_period_count + unsupported_vendor_count,
        "final_valid_orders": int(len(work)),
        "distinct_record_keys": int(work["source_record_key"].nunique()),
        "duplicate_candidate_count": duplicate_candidate_count,
        "duplicate_removed_count": 0,
        "revenue_observed_count": int(work["revenue_observed"].sum()),
        "nonpositive_amount_count": int(work["amount_adjustment_flag"].sum()),
        "passenger_observed_count": int(work["passenger_count_observed"].sum()),
        "distance_observed_count": int(work["distance_observed"].sum()),
        "duration_observed_count": int(work["duration_observed"].sum()),
        "outlier_flagged_count": int(work["is_outlier_flagged"].sum()),
        "unknown_vendor_count": int(work["vendorid"].isna().sum()),
    }
    logger.info(
        f"Silver canonical cleaning finished: {quality_report['final_valid_orders']}/{initial_count} valid orders. "
        f"Report: {quality_report}"
    )
    return work.reset_index(drop=True), quality_report


def validate_zones_contract(df_zones: pd.DataFrame) -> None:
    """Validate that taxi zone reference lookup is non-empty and has unique locationid after processing."""
    normalized = normalize_raw_columns(df_zones)
    _assert_required_columns(normalized, ["locationid", "zone", "borough"], "Taxi zones")
    if normalized.empty:
        raise DataContractError("Taxi zones reference table cannot be empty.")

    if "centroid_lat" in normalized.columns and "centroid_lon" in normalized.columns:
        if normalized["locationid"].duplicated().any():
            raise DataContractError("Processed zones lookup contains duplicate locationid values.")
        valid_centroids = normalized.dropna(subset=["centroid_lat", "centroid_lon"])
        nyc_zones = valid_centroids[~valid_centroids["borough"].astype(str).str.lower().isin(["unknown", "n/a"])]
        if not nyc_zones.empty:
            out_lat = nyc_zones[(nyc_zones["centroid_lat"] < NYC_MIN_LAT) | (nyc_zones["centroid_lat"] > NYC_MAX_LAT)]
            out_lon = nyc_zones[(nyc_zones["centroid_lon"] < NYC_MIN_LON) | (nyc_zones["centroid_lon"] > NYC_MAX_LON)]
            if len(out_lat) > 0 or len(out_lon) > 0:
                logger.warning(
                    f"Found {len(out_lat)} lat and {len(out_lon)} lon coordinates outside standard NYC bounds."
                )

    logger.info("Taxi zones reference contract verified.")


def validate_silver_contract(df_enriched: pd.DataFrame) -> None:
    """Validate that the Silver enriched table matches the canonical Silver schema contract."""
    _assert_required_columns(df_enriched, REQUIRED_SILVER_COLUMNS, "Silver")
    if df_enriched.empty:
        raise DataContractError("Silver enriched table cannot be empty.")
    if df_enriched["source_record_key"].duplicated().any():
        raise DataContractError("Silver enriched table contains duplicate source_record_key values.")
    logger.info(f"Silver schema contract verified ({len(REQUIRED_SILVER_COLUMNS)} required columns present).")


def validate_silver_readback_gate(
    parquet_df: pd.DataFrame,
    orc_df: pd.DataFrame,
    delta_df: pd.DataFrame | None = None,
    min_distinct_trips: int = MIN_SILVER_VALID_ROWS,
) -> dict:
    """
    Silver Quality Gate:
    - Verifies Parquet & ORC (and optional Delta) have identical row counts and schemas.
    - Verifies distinct `source_record_key` >= `min_distinct_trips` (without summing across formats!).
    """
    validate_silver_contract(parquet_df)
    _assert_required_columns(orc_df, REQUIRED_SILVER_COLUMNS, "Silver ORC")

    pq_count = int(len(parquet_df))
    orc_count = int(len(orc_df))
    distinct_keys = int(parquet_df["source_record_key"].nunique())

    if pq_count != orc_count:
        raise DataContractError(
            f"Silver format mismatch: Parquet has {pq_count} rows, ORC has {orc_count} rows."
        )
    if set(parquet_df.columns) != set(orc_df.columns):
        raise DataContractError("Silver Parquet and ORC schemas do not match.")

    delta_count = None
    if delta_df is not None:
        _assert_required_columns(delta_df, REQUIRED_SILVER_COLUMNS, "Silver Delta")
        delta_count = int(len(delta_df))
        if delta_count != pq_count:
            raise DataContractError(
                f"Silver Delta mismatch: Parquet has {pq_count} rows, Delta has {delta_count} rows."
            )

    if distinct_keys < int(min_distinct_trips):
        raise DataContractError(
            f"Silver distinct valid trips ({distinct_keys:,}) below gate threshold ({min_distinct_trips:,})."
        )

    return {
        "silver_status": "Succeeded",
        "parquet_row_count": pq_count,
        "orc_row_count": orc_count,
        "delta_row_count": delta_count,
        "silver_distinct_trip_rows": distinct_keys,
        "gate_passed": True,
    }


def validate_gold_daily_argo_contract(df_daily: pd.DataFrame) -> None:
    _assert_required_columns(df_daily, REQUIRED_GOLD_DAILY_ARGO_COLUMNS, "Gold daily_corporate_argo")
    if df_daily.empty:
        raise DataContractError("Gold daily_corporate_argo cannot be empty.")
    if (df_daily["trip_orders"] < 0).any():
        raise DataContractError("Gold daily_corporate_argo contains negative trip_orders.")
    for num_col in ("trip_orders", "total_passengers", "total_km", "total_revenue_usd"):
        vals = pd.to_numeric(df_daily[num_col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise DataContractError(f"Gold daily_corporate_argo column `{num_col}` contains non-finite values.")


def validate_gold_od_route_contract(df_od: pd.DataFrame) -> None:
    _assert_required_columns(df_od, REQUIRED_GOLD_OD_ROUTE_COLUMNS, "Gold od_route_summary")
    if df_od.empty:
        raise DataContractError("Gold od_route_summary cannot be empty.")
    if (df_od["trip_count"] < 0).any():
        raise DataContractError("Gold od_route_summary contains negative trip_count.")


def validate_gold_route_daily_demand_contract(df_route_daily: pd.DataFrame) -> None:
    _assert_required_columns(df_route_daily, REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS, "Gold route_daily_demand")
    if df_route_daily.empty:
        raise DataContractError("Gold route_daily_demand cannot be empty.")


def validate_gold_hourly_demand_contract(df_hourly: pd.DataFrame) -> None:
    _assert_required_columns(df_hourly, REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS, "Gold hourly_demand")
    if df_hourly.empty:
        raise DataContractError("Gold hourly_demand cannot be empty.")


def validate_gold_corporate_forecast_contract(df_fc: pd.DataFrame) -> None:
    _assert_required_columns(df_fc, REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS, "Gold corporate_forecast")
    if df_fc.empty:
        raise DataContractError("Gold corporate_forecast cannot be empty.")
    preds = pd.to_numeric(df_fc["predicted_value"], errors="coerce")
    if preds.isna().any() or not np.isfinite(preds.to_numpy(dtype=float)).all() or (preds < 0).any():
        raise DataContractError("Gold corporate_forecast contains invalid or negative predicted_value.")


def validate_gold_retraining_history_contract(df_hist: pd.DataFrame) -> None:
    _assert_required_columns(df_hist, REQUIRED_GOLD_RETRAINING_HISTORY_COLUMNS, "Gold retraining_history")


def validate_gold_model_diagnostics_contract(df_diag: pd.DataFrame) -> None:
    _assert_required_columns(df_diag, REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS, "Gold model_diagnostics")


def validate_gold_reconciliation(
    df_silver: pd.DataFrame,
    df_daily: pd.DataFrame,
    revenue_tolerance: float = 0.5,
) -> dict:
    """Reconcile Gold `daily_corporate_argo` totals against validated Silver."""
    silver_orders = (
        int(df_silver["is_valid_order"].sum()) if "is_valid_order" in df_silver.columns else int(len(df_silver))
    )
    gold_orders = int(df_daily["trip_orders"].sum())
    if silver_orders != gold_orders:
        raise DataContractError(
            f"Gold reconciliation failed for trip_orders: Silver={silver_orders}, Gold={gold_orders}."
        )

    rev_mask = (
        df_silver["revenue_observed"].astype(bool)
        if "revenue_observed" in df_silver.columns
        else df_silver["total_amount"].notna()
    )
    silver_rev = float(pd.to_numeric(df_silver.loc[rev_mask, "total_amount"], errors="coerce").sum())
    gold_rev = float(pd.to_numeric(df_daily["total_revenue_usd"], errors="coerce").sum())
    rev_diff = abs(silver_rev - gold_rev)
    if rev_diff > revenue_tolerance:
        raise DataContractError(
            f"Gold reconciliation failed for total_revenue_usd: "
            f"Silver={silver_rev:.2f}, Gold={gold_rev:.2f}, diff={rev_diff:.2f}."
        )

    return {
        "silver_orders": silver_orders,
        "gold_orders": gold_orders,
        "silver_revenue_usd": round(silver_rev, 2),
        "gold_revenue_usd": round(gold_rev, 2),
        "revenue_diff_usd": round(rev_diff, 4),
        "reconciled": True,
    }
