from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq

from src.config import (
    AIRPORT_ZONE_IDS,
    BUSINESS_TIMEZONE,
    EARTH_RADIUS_MILES,
    MILES_TO_KM,
    REQUIRED_GOLD_DAILY_ARGO_COLUMNS,
    REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS,
    REQUIRED_GOLD_OD_ROUTE_COLUMNS,
    REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS,
    TAXI_TYPE_NAMES,
    TAXI_TYPE_SEGMENT_IDS,
    VENDOR_NAMES,
)
from src.validate import (
    parse_business_timestamps,
    validate_gold_daily_argo_contract,
    validate_gold_hourly_demand_contract,
    validate_gold_od_route_contract,
    validate_gold_route_daily_demand_contract,
)

logger = logging.getLogger(__name__)


def extract_coordinates(geom_dict) -> list[tuple[float, float]]:
    """Recursively extract (lon, lat) pairs from GeoJSON geometry coordinate arrays."""
    coords: list[tuple[float, float]] = []
    if not geom_dict or not isinstance(geom_dict, dict):
        return coords

    def _traverse(item):
        if (
            isinstance(item, list)
            and len(item) >= 2
            and isinstance(item[0], (int, float))
            and isinstance(item[1], (int, float))
        ):
            coords.append((float(item[0]), float(item[1])))
        elif isinstance(item, list):
            for sub in item:
                _traverse(sub)

    _traverse(geom_dict.get("coordinates", []))
    return coords


def _ring_signed_area_and_centroid(ring: list) -> tuple[float, float, float]:
    """Compute signed planar area and centroid (cx, cy) of a closed polygon ring via Shoelace."""
    if not isinstance(ring, list):
        return 0.0, 0.0, 0.0
    pts = [
        (float(p[0]), float(p[1]))
        for p in ring
        if isinstance(p, (list, tuple)) and len(p) >= 2 and p[0] is not None and p[1] is not None
    ]
    if len(pts) < 3:
        return 0.0, 0.0, 0.0
    if pts[0] != pts[-1]:
        pts.append(pts[0])

    cross_sum = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        cross = x0 * y1 - x1 * y0
        cross_sum += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross

    signed_area = 0.5 * cross_sum
    if abs(signed_area) < 1e-18:
        return 0.0, 0.0, 0.0
    return signed_area, cx_acc / (6.0 * signed_area), cy_acc / (6.0 * signed_area)


def _polygon_area_and_centroid(rings: list) -> tuple[float, float, float]:
    """Compute net area and area-weighted centroid of a Polygon (exterior ring minus holes)."""
    if not isinstance(rings, list) or not rings:
        return 0.0, 0.0, 0.0

    ext_area_signed, ext_cx, ext_cy = _ring_signed_area_and_centroid(rings[0])
    ext_area = abs(ext_area_signed)
    if ext_area < 1e-18:
        return 0.0, 0.0, 0.0

    net_area = ext_area
    wx = ext_area * ext_cx
    wy = ext_area * ext_cy

    for hole in rings[1:]:
        h_area_signed, h_cx, h_cy = _ring_signed_area_and_centroid(hole)
        h_area = abs(h_area_signed)
        if h_area > 0.0:
            net_area -= h_area
            wx -= h_area * h_cx
            wy -= h_area * h_cy

    if net_area <= 1e-18:
        return 0.0, 0.0, 0.0
    return net_area, wx / net_area, wy / net_area


def compute_geojson_centroid(geom) -> tuple[float | None, float | None]:
    """
    Compute Shoelace area-weighted centroid (lat, lon) without Shapely.
    Supports GeoJSON Polygon (with holes) and MultiPolygon.
    Returns (None, None) when geometry is missing or empty.
    """
    if isinstance(geom, str):
        try:
            geom = json.loads(geom)
        except Exception:
            return None, None

    if not isinstance(geom, dict):
        return None, None

    geom_type = str(geom.get("type") or "").strip().lower()
    raw_coords = geom.get("coordinates")
    if not raw_coords:
        return None, None

    polygons: list[list] = []
    if geom_type == "polygon":
        polygons = [raw_coords]
    elif geom_type == "multipolygon":
        polygons = raw_coords if isinstance(raw_coords, list) else []

    total_area = 0.0
    total_wx = 0.0
    total_wy = 0.0
    for poly in polygons:
        area, cx, cy = _polygon_area_and_centroid(poly)
        if area > 0.0:
            total_area += area
            total_wx += area * cx
            total_wy += area * cy

    if total_area > 1e-18:
        lon = round(float(total_wx / total_area), 6)
        lat = round(float(total_wy / total_area), 6)
        return lat, lon

    # Degenerate zero-area fallback: average extracted vertices if present
    pts = extract_coordinates(geom)
    if pts:
        lon = round(float(np.mean([p[0] for p in pts])), 6)
        lat = round(float(np.mean([p[1] for p in pts])), 6)
        return lat, lon
    return None, None


def _normalize_unknown_zones(
    df: pd.DataFrame,
    id_col: str,
    zone_col: str,
    borough_col: str,
) -> None:
    """Normalize missing or raw TLC placeholder strings ('Unknown', 'NV', 'N/A') for #264/#265."""
    loc_ids = pd.to_numeric(df[id_col], errors="coerce")
    z_clean = df[zone_col].fillna("").astype(str).str.strip().str.lower()
    is_placeholder = z_clean.isin(["", "unknown", "nv", "n/a", "nan", "none"])
    mask_264 = is_placeholder & (loc_ids == 264)
    mask_265 = (is_placeholder | z_clean.eq("outside of nyc")) & (loc_ids == 265)
    if mask_264.any():
        df.loc[mask_264, [zone_col, borough_col]] = ["Unknown Zone (TLC #264)", "Unknown"]
    if mask_265.any():
        df.loc[mask_265, [zone_col, borough_col]] = ["Outside of NYC (TLC #265)", "Outside NYC"]
    df[zone_col] = df[zone_col].fillna("Unknown")
    df[borough_col] = df[borough_col].fillna("Unknown")


def process_zones_lookup(df_zones: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate zones (keeping largest shape_area), validate 1-row-per-locationid,
    and compute Shoelace area-weighted centroids (Polygon, MultiPolygon, holes).
    """
    df = df_zones.copy()
    df.columns = [str(c).lower().strip() for c in df.columns]

    df["locationid"] = pd.to_numeric(df["locationid"], errors="coerce")
    df = df[df["locationid"].notna()].copy()
    df["locationid"] = df["locationid"].astype(int)
    if "shape_area" in df.columns:
        df["shape_area"] = pd.to_numeric(df["shape_area"], errors="coerce").fillna(0.0)
    else:
        df["shape_area"] = 0.0

    df = df.sort_values(by="shape_area", ascending=False).drop_duplicates(subset=["locationid"]).copy()

    centroids_lat: list[float | None] = []
    centroids_lon: list[float | None] = []
    for _, row in df.iterrows():
        lat, lon = compute_geojson_centroid(row.get("the_geom"))
        centroids_lat.append(lat)
        centroids_lon.append(lon)

    df["centroid_lat"] = pd.to_numeric(centroids_lat, errors="coerce").astype("float64")
    df["centroid_lon"] = pd.to_numeric(centroids_lon, errors="coerce").astype("float64")
    df["zone"] = df.get("zone", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    df["borough"] = df.get("borough", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    _normalize_unknown_zones(df, "locationid", "zone", "borough")

    cols = ["locationid", "zone", "borough", "centroid_lat", "centroid_lon"]
    result_df = df[cols].sort_values("locationid").reset_index(drop=True)
    logger.info(f"Processed {len(result_df)} unique taxi zones with Shoelace area-weighted centroids.")
    return result_df


def haversine_np(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized Haversine straight-line distance in miles between coordinate pairs."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return EARTH_RADIUS_MILES * c


def enrich_trips(df_trips: pd.DataFrame, df_zones: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join taxi zones, derive NYC business-timezone temporal columns, airport flags,
    and nullable Haversine straight-line centroid distance.
    """
    df = df_trips.copy()
    zones = df_zones.copy()

    df["pulocationid"] = pd.to_numeric(df["pulocationid"], errors="coerce").astype("Int64")
    df["dolocationid"] = pd.to_numeric(df["dolocationid"], errors="coerce").astype("Int64")
    zones["locationid"] = pd.to_numeric(zones["locationid"], errors="coerce").astype("Int64")

    pu_zones = zones.rename(
        columns={
            "locationid": "pulocationid",
            "zone": "pu_zone",
            "borough": "pu_borough",
            "centroid_lat": "pu_centroid_lat",
            "centroid_lon": "pu_centroid_lon",
        }
    )[["pulocationid", "pu_zone", "pu_borough", "pu_centroid_lat", "pu_centroid_lon"]]

    do_zones = zones.rename(
        columns={
            "locationid": "dolocationid",
            "zone": "do_zone",
            "borough": "do_borough",
            "centroid_lat": "do_centroid_lat",
            "centroid_lon": "do_centroid_lon",
        }
    )[["dolocationid", "do_zone", "do_borough", "do_centroid_lat", "do_centroid_lon"]]

    df = df.merge(pu_zones, on="pulocationid", how="left").merge(do_zones, on="dolocationid", how="left")
    _normalize_unknown_zones(df, "pulocationid", "pu_zone", "pu_borough")
    _normalize_unknown_zones(df, "dolocationid", "do_zone", "do_borough")

    pu_local = parse_business_timestamps(df["tpep_pickup_datetime"], tz=BUSINESS_TIMEZONE)
    df["pickup_date"] = pu_local.dt.strftime("%Y-%m-%d")
    df["pickup_hour"] = pu_local.dt.hour.astype(int)
    df["day_of_week"] = pu_local.dt.day_of_week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    pu_id = df["pulocationid"].fillna(-1).astype(int)
    do_id = df["dolocationid"].fillna(-1).astype(int)
    df["is_jfk_trip"] = ((pu_id == 132) | (do_id == 132)).astype(int)
    df["is_lga_trip"] = ((pu_id == 138) | (do_id == 138)).astype(int)
    df["is_ewr_trip"] = ((pu_id == 1) | (do_id == 1)).astype(int)
    df["is_airport_trip"] = (
        pu_id.isin(AIRPORT_ZONE_IDS) | do_id.isin(AIRPORT_ZONE_IDS)
    ).astype(int)

    has_coords = (
        df["pu_centroid_lat"].notna()
        & df["pu_centroid_lon"].notna()
        & df["do_centroid_lat"].notna()
        & df["do_centroid_lon"].notna()
    )
    haversine_col = np.full(len(df), np.nan, dtype=float)
    if has_coords.any():
        haversine_col[has_coords.to_numpy()] = np.round(
            haversine_np(
                df.loc[has_coords, "pu_centroid_lat"].to_numpy(dtype=float),
                df.loc[has_coords, "pu_centroid_lon"].to_numpy(dtype=float),
                df.loc[has_coords, "do_centroid_lat"].to_numpy(dtype=float),
                df.loc[has_coords, "do_centroid_lon"].to_numpy(dtype=float),
            ),
            4,
        )
    df["haversine_distance_miles"] = haversine_col

    logger.info(f"Enriched {len(df)} trip records with NYC temporal & spatial attributes.")
    return df


def _vendor_label(vendor_id) -> str:
    if pd.isna(vendor_id):
        return "Unknown"
    vid = int(vendor_id)
    return VENDOR_NAMES.get(vid, f"Vendor {vid}")


def _extract_observed_metric_series(
    work: pd.DataFrame,
    include_revenue: bool = True,
    include_distance: bool = True,
) -> pd.DataFrame:
    """Attach metric-specific observed indicator & value columns without mutating missing values."""
    out = work.copy()
    pax_mask = (
        out["passenger_count_observed"].astype(bool)
        if "passenger_count_observed" in out.columns
        else out["passenger_count"].notna()
    )
    out["_obs_pax"] = np.where(pax_mask, pd.to_numeric(out["passenger_count"], errors="coerce"), 0.0)
    out["_obs_pax_cnt"] = pax_mask.astype(int)

    if include_revenue:
        rev_mask = (
            out["revenue_observed"].astype(bool)
            if "revenue_observed" in out.columns
            else out["total_amount"].notna()
        )
        out["_obs_rev"] = np.where(rev_mask, pd.to_numeric(out["total_amount"], errors="coerce"), 0.0)
        out["_obs_rev_cnt"] = rev_mask.astype(int)

    if include_distance:
        dist_mask = (
            out["distance_observed"].astype(bool)
            if "distance_observed" in out.columns
            else out["trip_distance"].notna()
        )
        raw_dist = pd.to_numeric(out["trip_distance"], errors="coerce")
        out["_obs_dist_zero"] = np.where(dist_mask, raw_dist, 0.0)
        out["_obs_dist_nan"] = np.where(dist_mask, raw_dist, np.nan)
        out["_obs_dist_cnt"] = dist_mask.astype(int)
    return out


def generate_daily_corporate_argo(
    df_silver: pd.DataFrame,
    group_by: str | None = None,
) -> pd.DataFrame:
    """
    Build Gold daily time-series table strictly from validated Silver records,
    grouping by `taxi_type` (Yellow Taxi / Green Taxi) when `taxi_type` is present,
    or legacy `vendorid` when absent.
    """
    work = df_silver.copy()
    if "is_valid_order" in work.columns:
        work = work[work["is_valid_order"].astype(bool)].copy()

    mode = group_by or ("taxi_type" if "taxi_type" in work.columns else "vendor")
    if mode == "taxi_type":
        clean_types = work["taxi_type"].fillna("yellow").astype(str).str.lower().str.strip()
        work["_vendor_group"] = clean_types.map(lambda t: int(TAXI_TYPE_SEGMENT_IDS.get(t, -1)))
        seg_name_map = {int(seg_id): TAXI_TYPE_NAMES[t] for t, seg_id in TAXI_TYPE_SEGMENT_IDS.items()}
    else:
        # Legacy direct calls without taxi_type: keep missing vendorid distinct (-1 -> "Unknown")
        work["_vendor_group"] = pd.to_numeric(work["vendorid"], errors="coerce").fillna(-1).astype(int)
        seg_name_map = None

    work = _extract_observed_metric_series(work, include_revenue=True, include_distance=True)

    grouped = (
        work.groupby(["pickup_date", "_vendor_group", "day_of_week", "is_weekend"], as_index=False)
        .agg(
            trip_orders=("source_record_key", "count"),
            total_passengers=("_obs_pax", "sum"),
            orders_with_known_passengers=("_obs_pax_cnt", "sum"),
            income_observed_count=("_obs_rev_cnt", "sum"),
            total_distance_miles=("_obs_dist_zero", "sum"),
            distance_observed_count=("_obs_dist_cnt", "sum"),
            total_revenue_usd=("_obs_rev", "sum"),
        )
        .rename(columns={"_vendor_group": "vendorid"})
        .sort_values(["pickup_date", "vendorid"])
        .reset_index(drop=True)
    )

    if seg_name_map is not None:
        grouped["vendor_name"] = grouped["vendorid"].map(lambda v: seg_name_map.get(int(v), "Unknown"))
    else:
        grouped["vendor_name"] = grouped["vendorid"].map(lambda v: "Unknown" if int(v) == -1 else _vendor_label(v))
    grouped["total_km"] = np.round(grouped["total_distance_miles"] * MILES_TO_KM, 2)
    grouped["total_distance_miles"] = np.round(grouped["total_distance_miles"], 2)
    grouped["total_revenue_usd"] = np.round(grouped["total_revenue_usd"], 2)

    inc_denom = np.where(
        grouped["income_observed_count"] > 0, grouped["income_observed_count"].astype(float), np.nan
    )
    dist_denom = np.where(
        grouped["distance_observed_count"] > 0, grouped["distance_observed_count"].astype(float), np.nan
    )
    grouped["avg_revenue_per_trip"] = np.round(grouped["total_revenue_usd"] / inc_denom, 2)
    grouped["avg_km_per_trip"] = np.round(grouped["total_km"] / dist_denom, 3)

    for int_col in (
        "vendorid",
        "trip_orders",
        "total_passengers",
        "orders_with_known_passengers",
        "income_observed_count",
        "distance_observed_count",
        "day_of_week",
        "is_weekend",
    ):
        grouped[int_col] = grouped[int_col].astype(int)

    out = grouped[REQUIRED_GOLD_DAILY_ARGO_COLUMNS].copy()
    validate_gold_daily_argo_contract(out)
    return out


def generate_od_route_summary(
    df_silver: pd.DataFrame,
    period_start: str | None = None,
    period_end: str | None = None,
) -> pd.DataFrame:
    """Build historical OD route rankings from validated Silver (not a future route forecast)."""
    work = df_silver.copy()
    if "is_valid_order" in work.columns:
        work = work[work["is_valid_order"].astype(bool)].copy()

    p_start = period_start or str(work["pickup_date"].min())
    p_end = period_end or str(work["pickup_date"].max())

    work["pulocationid"] = pd.to_numeric(work["pulocationid"], errors="coerce").fillna(-1).astype(int)
    work["dolocationid"] = pd.to_numeric(work["dolocationid"], errors="coerce").fillna(-1).astype(int)
    work = _extract_observed_metric_series(work, include_revenue=True, include_distance=True)

    grouped = (
        work.groupby(
            ["pulocationid", "pu_zone", "pu_borough", "dolocationid", "do_zone", "do_borough"],
            as_index=False,
        )
        .agg(
            trip_count=("source_record_key", "count"),
            total_passengers=("_obs_pax", "sum"),
            avg_trip_distance_miles=("_obs_dist_nan", "mean"),
            avg_haversine_miles=("haversine_distance_miles", "mean"),
            total_revenue_usd=("_obs_rev", "sum"),
        )
    )
    grouped["period_start"] = p_start
    grouped["period_end"] = p_end
    grouped["avg_trip_distance_miles"] = np.round(grouped["avg_trip_distance_miles"], 3)
    grouped["avg_trip_km"] = np.round(grouped["avg_trip_distance_miles"] * MILES_TO_KM, 3)
    grouped["avg_haversine_miles"] = np.round(grouped["avg_haversine_miles"], 3)
    grouped["total_revenue_usd"] = np.round(grouped["total_revenue_usd"], 2)
    grouped["trip_count"] = grouped["trip_count"].astype(int)
    grouped["total_passengers"] = grouped["total_passengers"].astype(int)

    if len(grouped) >= 3:
        q80 = float(grouped["trip_count"].quantile(0.80))
        q30 = float(grouped["trip_count"].quantile(0.30))
        grouped["route_density_tier"] = np.where(
            grouped["trip_count"] >= q80,
            "Rame",
            np.where(grouped["trip_count"] >= q30, "Sedang", "Sepi"),
        )
    else:
        grouped["route_density_tier"] = "Sedang"

    out = grouped[REQUIRED_GOLD_OD_ROUTE_COLUMNS].sort_values("trip_count", ascending=False).reset_index(drop=True)
    validate_gold_od_route_contract(out)
    return out


def generate_route_daily_demand(df_silver: pd.DataFrame) -> pd.DataFrame:
    """Build date-grain OD demand table (`pickup_date x pulocationid x dolocationid`) from Silver."""
    work = df_silver.copy()
    if "is_valid_order" in work.columns:
        work = work[work["is_valid_order"].astype(bool)].copy()

    work["pulocationid"] = pd.to_numeric(work["pulocationid"], errors="coerce").fillna(-1).astype(int)
    work["dolocationid"] = pd.to_numeric(work["dolocationid"], errors="coerce").fillna(-1).astype(int)
    work = _extract_observed_metric_series(work, include_revenue=True, include_distance=True)

    grouped = (
        work.groupby(["pickup_date", "pulocationid", "dolocationid"], as_index=False)
        .agg(
            trip_count=("source_record_key", "count"),
            total_passengers=("_obs_pax", "sum"),
            total_miles=("_obs_dist_zero", "sum"),
            total_revenue_usd=("_obs_rev", "sum"),
        )
    )
    grouped["total_km"] = np.round(grouped["total_miles"] * MILES_TO_KM, 2)
    grouped["total_revenue_usd"] = np.round(grouped["total_revenue_usd"], 2)
    grouped["trip_count"] = grouped["trip_count"].astype(int)
    grouped["total_passengers"] = grouped["total_passengers"].astype(int)

    out = grouped[REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS].sort_values(
        ["pickup_date", "trip_count"], ascending=[True, False]
    ).reset_index(drop=True)
    validate_gold_route_daily_demand_contract(out)
    return out


def generate_hourly_demand(df_silver: pd.DataFrame) -> pd.DataFrame:
    """Build date-preserving Gold `hourly_demand` (`pickup_date x pickup_hour x pulocationid`)."""
    work = df_silver.copy()
    if "is_valid_order" in work.columns:
        work = work[work["is_valid_order"].astype(bool)].copy()

    work["pulocationid"] = pd.to_numeric(work["pulocationid"], errors="coerce").fillna(-1).astype(int)
    work = _extract_observed_metric_series(work, include_revenue=False, include_distance=False)

    grouped = (
        work.groupby(
            ["pickup_date", "pulocationid", "pu_zone", "pu_borough", "pickup_hour", "is_weekend"],
            as_index=False,
        )
        .agg(
            trip_orders=("source_record_key", "count"),
            total_passengers=("_obs_pax", "sum"),
            orders_with_known_passengers=("_obs_pax_cnt", "sum"),
        )
    )
    int_cols = (
        "pulocationid",
        "pickup_hour",
        "is_weekend",
        "trip_orders",
        "total_passengers",
        "orders_with_known_passengers",
    )
    for col in int_cols:
        grouped[col] = grouped[col].astype(int)

    out = grouped[REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS].sort_values(
        ["pickup_date", "pickup_hour", "trip_orders"], ascending=[True, True, False]
    ).reset_index(drop=True)
    validate_gold_hourly_demand_contract(out)
    return out


def save_silver_columnar_formats(
    df_enriched: pd.DataFrame,
    silver_root: Path,
    dataset_name: str = "trips_enriched",
) -> dict:
    """Write identical logical Silver DataFrame to Parquet (Snappy) and ORC (ZLIB)."""
    parquet_dir = silver_root / "parquet" / dataset_name
    orc_dir = silver_root / "orc" / dataset_name
    parquet_dir.mkdir(parents=True, exist_ok=True)
    orc_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = parquet_dir / f"{dataset_name}.parquet"
    pq.write_table(pa.Table.from_pandas(df_enriched, preserve_index=False), parquet_path, compression="snappy")

    orc_df = df_enriched.copy()
    for col in orc_df.columns:
        if pd.api.types.is_datetime64_any_dtype(orc_df[col]):
            orc_df[col] = orc_df[col].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        elif str(orc_df[col].dtype) in ("category", "object", "string", "str"):
            orc_df[col] = orc_df[col].astype("object")

    orc_table = pa.Table.from_pandas(orc_df, preserve_index=False)
    # ORC writer does not support Arrow `null` type (occurs when a column is all-None in small fixtures)
    safe_fields = [
        pa.field(f.name, pa.string(), nullable=True) if pa.types.is_null(f.type) else f
        for f in orc_table.schema
    ]
    orc_table = orc_table.cast(pa.schema(safe_fields))
    orc_path = orc_dir / f"{dataset_name}.orc"
    orc.write_table(orc_table, orc_path, compression="zlib")

    return {
        "row_count": int(len(df_enriched)),
        "parquet_path": str(parquet_path),
        "orc_path": str(orc_path),
        "parquet_size_kb": round(parquet_path.stat().st_size / 1024.0, 2),
        "orc_size_kb": round(orc_path.stat().st_size / 1024.0, 2),
    }
