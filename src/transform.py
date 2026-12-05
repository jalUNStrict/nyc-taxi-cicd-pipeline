import json
import logging
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq

from src.config import EARTH_RADIUS_MILES, MILES_TO_KM, PROCESSED_DATA_DIR, VENDOR_NAMES
from src.validate import (
    validate_gold_daily_argo_contract,
    validate_gold_hourly_demand_contract,
    validate_gold_od_route_contract,
    validate_gold_zone_summary_contract,
)

logger = logging.getLogger(__name__)


def extract_coordinates(geom_dict) -> list[tuple[float, float]]:
    """
    Recursively extract (lon, lat) pairs from GeoJSON geometry coordinate arrays.
    """
    coords = []
    if not geom_dict or not isinstance(geom_dict, dict):
        return coords

    raw_coords = geom_dict.get("coordinates", [])

    def _traverse(item):
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], (int, float)):
            coords.append((float(item[0]), float(item[1])))
        elif isinstance(item, list):
            for sub in item:
                _traverse(sub)

    _traverse(raw_coords)
    return coords


def process_zones_lookup(df_zones: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate zones (keeping largest shape_area), extract polygon bounding centroids.
    """
    df = df_zones.copy()
    df.columns = [c.lower().strip() for c in df.columns]

    df["locationid"] = pd.to_numeric(df["locationid"], errors="coerce")
    df["shape_area"] = pd.to_numeric(df.get("shape_area", 0), errors="coerce").fillna(0)

    # Sort by shape_area descending and drop duplicates by locationid
    df = df.sort_values(by="shape_area", ascending=False).drop_duplicates(subset=["locationid"]).copy()

    centroids_lat = []
    centroids_lon = []

    for _, row in df.iterrows():
        geom = row.get("the_geom")
        if isinstance(geom, str):
            try:
                geom = json.loads(geom)
            except Exception:
                geom = None

        coords = extract_coordinates(geom)
        if coords:
            # Bounding-mean centroid
            lons = [c[0] for c in coords]
            lats = [c[1] for c in coords]
            centroids_lon.append(round(float(np.mean(lons)), 6))
            centroids_lat.append(round(float(np.mean(lats)), 6))
        else:
            # Fallback for Unknown / Newark / outside NYC
            centroids_lat.append(None)
            centroids_lon.append(None)

    df["centroid_lat"] = centroids_lat
    df["centroid_lon"] = centroids_lon

    cols = ["locationid", "zone", "borough", "centroid_lat", "centroid_lon"]
    available_cols = [c for c in cols if c in df.columns]
    result_df = df[available_cols].reset_index(drop=True)
    logger.info(f"Processed {len(result_df)} unique taxi zones with spatial centroids.")
    return result_df


def haversine_np(lat1, lon1, lat2, lon2) -> np.ndarray:
    """
    Vectorized Haversine distance in miles between two coordinate sets.
    """
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    # Clip to avoid float precision domain error in sqrt/arcsin
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return EARTH_RADIUS_MILES * c


def enrich_trips(df_trips: pd.DataFrame, df_zones: pd.DataFrame) -> pd.DataFrame:
    """
    Merge spatial zones, calculate temporal and geographic features, and return Silver enriched table.
    """
    df = df_trips.copy()
    zones = df_zones.copy()

    # Cast IDs to match
    df["pulocationid"] = pd.to_numeric(df["pulocationid"], errors="coerce")
    df["dolocationid"] = pd.to_numeric(df["dolocationid"], errors="coerce")
    zones["locationid"] = pd.to_numeric(zones["locationid"], errors="coerce")

    # Broadcast Join on Pickup Zone
    pu_zones = zones.rename(
        columns={
            "locationid": "pulocationid",
            "zone": "pu_zone",
            "borough": "pu_borough",
            "centroid_lat": "pu_centroid_lat",
            "centroid_lon": "pu_centroid_lon",
        }
    )
    df = df.merge(pu_zones, on="pulocationid", how="left")

    # Broadcast Join on Dropoff Zone
    do_zones = zones.rename(
        columns={
            "locationid": "dolocationid",
            "zone": "do_zone",
            "borough": "do_borough",
            "centroid_lat": "do_centroid_lat",
            "centroid_lon": "do_centroid_lon",
        }
    )
    df = df.merge(do_zones, on="dolocationid", how="left")

    # Temporal feature engineering
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["pickup_date"] = df["tpep_pickup_datetime"].dt.date.astype(str)
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["day_of_week"] = df["tpep_pickup_datetime"].dt.day_of_week

    # Rush hour indicator (Mon-Fri 7-10 AM and 4-8 PM)
    is_weekday = df["day_of_week"] < 5
    morning_rush = (df["pickup_hour"] >= 7) & (df["pickup_hour"] < 10)
    evening_rush = (df["pickup_hour"] >= 16) & (df["pickup_hour"] < 20)
    df["is_rush_hour"] = (is_weekday & (morning_rush | evening_rush)).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Airport sub-flags: JFK (132), LGA (138), EWR (1). These are part of
    # ML_FEATURE_COLUMNS, so they must exist in the Silver contract as well.
    pu_id = pd.to_numeric(df["pulocationid"], errors="coerce").fillna(-1).astype(int)
    do_id = pd.to_numeric(df["dolocationid"], errors="coerce").fillna(-1).astype(int)
    df["is_jfk_trip"] = ((pu_id == 132) | (do_id == 132)).astype(int)
    df["is_lga_trip"] = ((pu_id == 138) | (do_id == 138)).astype(int)
    df["is_ewr_trip"] = ((pu_id == 1) | (do_id == 1)).astype(int)
    df["is_airport_trip"] = (
        (df["is_jfk_trip"] == 1) | (df["is_lga_trip"] == 1) | (df["is_ewr_trip"] == 1)
    ).astype(int)

    # Speed and Tip metrics
    df["trip_duration_minutes"] = np.clip(df["trip_duration_minutes"], 0.1, 1440.0)
    df["avg_speed_mph"] = (df["trip_distance"] / df["trip_duration_minutes"]) * 60.0
    df["avg_speed_mph"] = np.clip(df["avg_speed_mph"], 0.0, 120.0)

    fare_denom = np.where(df["fare_amount"] > 0, df["fare_amount"], 1.0)
    df["tip_percentage"] = np.clip((df["tip_amount"] / fare_denom) * 100.0, 0.0, 100.0)

    # Spatial Haversine distance
    has_coords = (
        df["pu_centroid_lat"].notna()
        & df["pu_centroid_lon"].notna()
        & df["do_centroid_lat"].notna()
        & df["do_centroid_lon"].notna()
    )

    haversine_col = np.zeros(len(df), dtype=float)
    if has_coords.any():
        haversine_col[has_coords] = haversine_np(
            df.loc[has_coords, "pu_centroid_lat"].values,
            df.loc[has_coords, "pu_centroid_lon"].values,
            df.loc[has_coords, "do_centroid_lat"].values,
            df.loc[has_coords, "do_centroid_lon"].values,
        )

    df["haversine_distance_miles"] = np.round(haversine_col, 4)

    # Detour Distance Ratio: argo distance / haversine
    denom_dist = np.maximum(df["haversine_distance_miles"].values, 0.5)
    df["distance_ratio"] = np.round(df["trip_distance"].values / denom_dist, 2)

    logger.info(f"Enriched {len(df)} trip records with spatial & temporal attributes.")
    return df


def generate_zone_summary(df_enriched: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate pickup zone statistics for Gold layer analysis and reporting.
    """
    summary = (
        df_enriched.groupby(["pulocationid", "pu_zone", "pu_borough"], as_index=False)
        .agg(
            trip_count=("vendorid", "count"),
            total_passengers=("passenger_count", "sum"),
            avg_trip_distance=("trip_distance", "mean"),
            avg_duration_minutes=("trip_duration_minutes", "mean"),
            avg_fare_amount=("fare_amount", "mean"),
            avg_tip_amount=("tip_amount", "mean"),
            total_revenue=("total_amount", "sum"),
        )
        .sort_values(by="total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def save_columnar_formats(
    df_enriched: pd.DataFrame,
    df_zones: pd.DataFrame,
    run_id: str,
) -> dict:
    """
    Convert and save data to Apache Parquet (Snappy) and Apache ORC (ZLIB)
    in Silver and Gold layers. Returns metrics comparing storage size.
    """
    silver_parquet_dir = PROCESSED_DATA_DIR / "silver" / "parquet" / f"run={run_id}"
    silver_orc_dir = PROCESSED_DATA_DIR / "silver" / "orc" / f"run={run_id}"
    gold_dir = PROCESSED_DATA_DIR / "gold" / f"run={run_id}"

    for d in [silver_parquet_dir, silver_orc_dir, gold_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Save Silver Parquet
    parquet_path = silver_parquet_dir / "trips_enriched.parquet"
    arrow_table = pa.Table.from_pandas(df_enriched)
    pq.write_table(arrow_table, parquet_path, compression="snappy")

    # 2. Save Silver ORC (Convert timestamps to ISO string for cross-platform Windows/Linux ORC compatibility)
    orc_path = silver_orc_dir / "trips_enriched.orc"
    orc_df = df_enriched.copy()
    for col in orc_df.select_dtypes(include=["datetime64", "datetimetz"]).columns:
        orc_df[col] = orc_df[col].astype(str)
    orc_table = pa.Table.from_pandas(orc_df)
    orc.write_table(orc_table, orc_path, compression="zlib")

    # 3. Save Gold Zone Summary (Parquet & CSV)
    zone_summary = generate_zone_summary(df_enriched)
    validate_gold_zone_summary_contract(zone_summary)
    gold_summary_parquet = gold_dir / "zone_summary.parquet"
    pq.write_table(pa.Table.from_pandas(zone_summary), gold_summary_parquet, compression="snappy")

    gold_summary_csv = gold_dir / "zone_summary.csv"
    zone_summary.to_csv(gold_summary_csv, index=False)

    # Calculate file sizes for RQ1 benchmark
    parquet_size_bytes = parquet_path.stat().st_size
    orc_size_bytes = orc_path.stat().st_size

    # Estimate CSV equivalent size
    csv_temp_path = gold_dir / "temp_comparison.csv"
    df_enriched.to_csv(csv_temp_path, index=False)
    csv_size_bytes = csv_temp_path.stat().st_size
    csv_temp_path.unlink()  # remove temp file

    stats = {
        "run_id": run_id,
        "row_count": len(df_enriched),
        "csv_size_kb": round(csv_size_bytes / 1024, 2),
        "parquet_size_kb": round(parquet_size_bytes / 1024, 2),
        "orc_size_kb": round(orc_size_bytes / 1024, 2),
        "parquet_compression_saving_pct": round((1 - parquet_size_bytes / csv_size_bytes) * 100, 2),
        "orc_compression_saving_pct": round((1 - orc_size_bytes / csv_size_bytes) * 100, 2),
        "parquet_path": str(parquet_path),
        "orc_path": str(orc_path),
    }

    logger.info(
        f"Columnar conversion complete: CSV={stats['csv_size_kb']} KB, "
        f"Parquet={stats['parquet_size_kb']} KB ({stats['parquet_compression_saving_pct']}% saved), "
        f"ORC={stats['orc_size_kb']} KB ({stats['orc_compression_saving_pct']}% saved)."
    )
    return stats


def generate_daily_corporate_argo(df_daily_raw: pd.DataFrame) -> pd.DataFrame:
    """Bangun Gold `daily_corporate_argo` dari agregat harian populasi (Income, Penumpang, KM per Argo)."""
    df = df_daily_raw.copy()
    df["pickup_date"] = pd.to_datetime(df["pickup_date"], errors="coerce")
    df = df.dropna(subset=["pickup_date"]).copy()

    # Gabungkan ulang per (pickup_date, vendorid) bila berasal dari banyak file bulanan
    grouped = (
        df.groupby(["pickup_date", "vendorid"], as_index=False)
        .agg(
            trip_orders=("trip_orders", "sum"),
            total_passengers=("total_passengers", "sum"),
            total_distance_miles=("total_distance_miles", "sum"),
            total_km=("total_km", "sum"),
            total_fare_usd=("total_fare_usd", "sum"),
            total_revenue_usd=("total_revenue_usd", "sum"),
        )
        .sort_values(["pickup_date", "vendorid"])
        .reset_index(drop=True)
    )
    grouped["vendor_name"] = grouped["vendorid"].map(lambda v: VENDOR_NAMES.get(int(v), f"Vendor {v}"))
    orders_safe = np.maximum(grouped["trip_orders"].to_numpy(dtype=float), 1.0)
    grouped["avg_passengers_per_trip"] = np.round(grouped["total_passengers"] / orders_safe, 3)
    grouped["avg_revenue_per_trip"] = np.round(grouped["total_revenue_usd"] / orders_safe, 2)
    grouped["avg_km_per_trip"] = np.round(grouped["total_km"] / orders_safe, 3)
    grouped["day_of_week"] = grouped["pickup_date"].dt.day_of_week.astype(int)
    grouped["is_weekend"] = (grouped["day_of_week"] >= 5).astype(int)
    grouped["pickup_date"] = grouped["pickup_date"].dt.strftime("%Y-%m-%d")

    for col in ("total_distance_miles", "total_km", "total_fare_usd", "total_revenue_usd"):
        grouped[col] = np.round(grouped[col], 2)
    grouped["trip_orders"] = grouped["trip_orders"].astype(int)
    grouped["total_passengers"] = grouped["total_passengers"].astype(int)

    cols = [
        "pickup_date",
        "vendorid",
        "vendor_name",
        "trip_orders",
        "total_passengers",
        "avg_passengers_per_trip",
        "total_distance_miles",
        "total_km",
        "total_fare_usd",
        "total_revenue_usd",
        "avg_revenue_per_trip",
        "avg_km_per_trip",
        "day_of_week",
        "is_weekend",
    ]
    out = grouped[cols]
    validate_gold_daily_argo_contract(out)
    return out


def generate_od_route_summary(df_od_raw: pd.DataFrame, df_zones: pd.DataFrame) -> pd.DataFrame:
    """Bangun Gold `od_route_summary` lengkap dengan jarak tempuh, Haversine, & klasifikasi Rame/Sedang/Sepi."""
    grouped = (
        df_od_raw.groupby(["pulocationid", "dolocationid"], as_index=False)
        .agg(
            trip_count=("trip_count", "sum"),
            total_passengers=("total_passengers", "sum"),
            sum_distance_miles=("sum_distance_miles", "sum"),
            sum_duration_minutes=("sum_duration_minutes", "sum"),
            sum_fare_usd=("sum_fare_usd", "sum"),
            total_revenue_usd=("total_revenue_usd", "sum"),
        )
    )
    pu_map = df_zones.rename(
        columns={
            "locationid": "pulocationid",
            "zone": "pu_zone",
            "borough": "pu_borough",
            "centroid_lat": "pu_lat",
            "centroid_lon": "pu_lon",
        }
    )[["pulocationid", "pu_zone", "pu_borough", "pu_lat", "pu_lon"]]
    do_map = df_zones.rename(
        columns={
            "locationid": "dolocationid",
            "zone": "do_zone",
            "borough": "do_borough",
            "centroid_lat": "do_lat",
            "centroid_lon": "do_lon",
        }
    )[["dolocationid", "do_zone", "do_borough", "do_lat", "do_lon"]]

    merged = grouped.merge(pu_map, on="pulocationid", how="left").merge(do_map, on="dolocationid", how="left")
    merged["pu_zone"] = merged["pu_zone"].fillna("Unknown")
    merged["pu_borough"] = merged["pu_borough"].fillna("Unknown")
    merged["do_zone"] = merged["do_zone"].fillna("Unknown")
    merged["do_borough"] = merged["do_borough"].fillna("Unknown")

    cnt_safe = np.maximum(merged["trip_count"].to_numpy(dtype=float), 1.0)
    merged["avg_trip_distance_miles"] = np.round(merged["sum_distance_miles"] / cnt_safe, 3)
    merged["avg_trip_km"] = np.round(merged["avg_trip_distance_miles"] * MILES_TO_KM, 3)
    merged["avg_duration_minutes"] = np.round(merged["sum_duration_minutes"] / cnt_safe, 2)
    merged["avg_fare_usd"] = np.round(merged["sum_fare_usd"] / cnt_safe, 2)
    merged["total_revenue_usd"] = np.round(merged["total_revenue_usd"], 2)

    valid_geo = (
        merged["pu_lat"].notna()
        & merged["pu_lon"].notna()
        & merged["do_lat"].notna()
        & merged["do_lon"].notna()
    )
    hav = np.zeros(len(merged), dtype=float)
    if valid_geo.any():
        hav[valid_geo] = haversine_np(
            merged.loc[valid_geo, "pu_lat"].values,
            merged.loc[valid_geo, "pu_lon"].values,
            merged.loc[valid_geo, "do_lat"].values,
            merged.loc[valid_geo, "do_lon"].values,
        )
    merged["avg_haversine_miles"] = np.round(hav, 3)

    if len(merged) >= 3:
        q80 = float(merged["trip_count"].quantile(0.80))
        q30 = float(merged["trip_count"].quantile(0.30))
        merged["route_density_tier"] = np.where(
            merged["trip_count"] >= q80,
            "Rame",
            np.where(merged["trip_count"] >= q30, "Sedang", "Sepi"),
        )
    else:
        merged["route_density_tier"] = "Sedang"

    merged["trip_count"] = merged["trip_count"].astype(int)
    merged["total_passengers"] = merged["total_passengers"].astype(int)
    cols = [
        "pulocationid",
        "pu_zone",
        "pu_borough",
        "dolocationid",
        "do_zone",
        "do_borough",
        "trip_count",
        "total_passengers",
        "avg_trip_distance_miles",
        "avg_trip_km",
        "avg_haversine_miles",
        "avg_duration_minutes",
        "avg_fare_usd",
        "total_revenue_usd",
        "route_density_tier",
    ]
    out = merged[cols].sort_values("trip_count", ascending=False).reset_index(drop=True)
    validate_gold_od_route_contract(out)
    return out


def generate_hourly_demand(df_hourly_raw: pd.DataFrame, df_zones: pd.DataFrame) -> pd.DataFrame:
    """Bangun Gold `hourly_demand` untuk menjawab berapa orang yang pesan per zona & jam."""
    grouped = (
        df_hourly_raw.groupby(["pulocationid", "pickup_hour", "is_weekend"], as_index=False)
        .agg(
            trip_orders=("trip_orders", "sum"),
            total_passengers=("total_passengers", "sum"),
        )
    )
    pu_map = df_zones.rename(
        columns={"locationid": "pulocationid", "zone": "pu_zone", "borough": "pu_borough"}
    )[["pulocationid", "pu_zone", "pu_borough"]]
    merged = grouped.merge(pu_map, on="pulocationid", how="left")
    merged["pu_zone"] = merged["pu_zone"].fillna("Unknown")
    merged["pu_borough"] = merged["pu_borough"].fillna("Unknown")
    orders_safe = np.maximum(merged["trip_orders"].to_numpy(dtype=float), 1.0)
    merged["avg_passengers_per_trip"] = np.round(merged["total_passengers"] / orders_safe, 3)
    merged["trip_orders"] = merged["trip_orders"].astype(int)
    merged["total_passengers"] = merged["total_passengers"].astype(int)
    cols = [
        "pulocationid",
        "pu_zone",
        "pu_borough",
        "pickup_hour",
        "is_weekend",
        "trip_orders",
        "total_passengers",
        "avg_passengers_per_trip",
    ]
    out = merged[cols].sort_values(["trip_orders", "pulocationid"], ascending=[False, True]).reset_index(drop=True)
    validate_gold_hourly_demand_contract(out)
    return out
