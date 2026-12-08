"""
Azure Synapse Spark 3.5 Pipeline: Separated Silver & Gold Stages.

Entrypoints orchestrated sequentially by Azure Data Factory (PL_NYCTAXI_DAILY_FORECAST):
1. `run_silver(...)` -> executed by `NB_NYCTAXI_SILVER`
   - Reads raw Bronze TLC Parquet (+ optional separate Socrata CSV namespace) & zones_raw.json
   - Applies canonical metric-specific cleaning, NYC business timezone, Shoelace zone centroids,
     and deterministic SHA-256 + occurrence index `source_record_key`
   - Writes Silver Parquet, ORC, and optional Delta, then performs Read-back Quality Gate
2. `run_gold(...)` -> executed by `NB_NYCTAXI_GOLD` ONLY after Silver Quality Gate Succeeded
   - Verifies Silver manifest (`silver_status == "Succeeded"`) and matching `run_id`
   - Reads ONLY validated Silver (never `raw/population_aggregates`)
   - Builds Gold forecasting & analytics tables, runs reconciliation & Gold Quality Gate
"""

from __future__ import annotations

import calendar
import json
import re
import time
from datetime import datetime, timezone

import numpy as np
from delta.tables import DeltaTable
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, Window, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

# ==============================================================================
# 1. Storage & Schema Contracts (Synchronized with src/config.py)
# ==============================================================================
STORAGE_ACCOUNT = "nyctaxil0224"
CONTAINER = "nyc-taxi-data"
BASE_URI = f"abfss://{CONTAINER}@{STORAGE_ACCOUNT}.dfs.core.windows.net"

BUSINESS_TIMEZONE = "America/New_York"
EARTH_RADIUS_MILES = 3958.8
MILES_TO_KM = 1.60934
AIRPORT_ZONE_IDS = [1, 132, 138]

MIN_DURATION_MINUTES = 1.0
MAX_DURATION_MINUTES = 1440.0
MAX_TRIP_DISTANCE_MILES = 500.0
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6
MIN_SILVER_VALID_ROWS = 100000

ALLOWED_VENDOR_IDS = [1, 2]
VENDOR_NAMES = {
    1: "Creative Mobile Technologies (CMT)",
    2: "VeriFone Inc. (Curb)",
}
TAXI_TYPE_NAMES = {
    "yellow": "Yellow Taxi",
    "green": "Green Taxi",
}
TAXI_TYPE_SEGMENT_IDS = {
    "yellow": 1,
    "green": 2,
}

REQUIRED_RAW_TRIP_COLUMNS = [
    "vendorid",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "ratecodeid",
    "store_and_fwd_flag",
    "pulocationid",
    "dolocationid",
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

RAW_COLUMN_ALIASES = {
    "vendor_id": "vendorid",
    "pu_location_id": "pulocationid",
    "do_location_id": "dolocationid",
    "pickup_datetime": "tpep_pickup_datetime",
    "dropoff_datetime": "tpep_dropoff_datetime",
    "lpep_pickup_datetime": "tpep_pickup_datetime",
    "lpep_dropoff_datetime": "tpep_dropoff_datetime",
}

REQUIRED_SILVER_COLUMNS = REQUIRED_RAW_TRIP_COLUMNS + [
    "taxi_type",
    "source_file",
    "source_record_key",
    "run_id",
    "trip_duration_minutes",
    "pickup_date",
    "pickup_hour",
    "day_of_week",
    "is_weekend",
    "is_airport_trip",
    "is_jfk_trip",
    "is_lga_trip",
    "is_ewr_trip",
    "pu_zone",
    "pu_borough",
    "pu_centroid_lat",
    "pu_centroid_lon",
    "do_zone",
    "do_borough",
    "do_centroid_lat",
    "do_centroid_lon",
    "haversine_distance_miles",
    "is_valid_order",
    "revenue_observed",
    "passenger_count_observed",
    "distance_observed",
    "duration_observed",
    "amount_adjustment_flag",
    "is_outlier_flagged",
]

REQUIRED_GOLD_DAILY_ARGO_COLUMNS = [
    "pickup_date",
    "vendorid",
    "vendor_name",
    "trip_orders",
    "total_passengers",
    "orders_with_known_passengers",
    "income_observed_count",
    "total_distance_miles",
    "distance_observed_count",
    "total_km",
    "total_revenue_usd",
    "avg_revenue_per_trip",
    "avg_km_per_trip",
    "day_of_week",
    "is_weekend",
]

REQUIRED_GOLD_OD_ROUTE_COLUMNS = [
    "period_start",
    "period_end",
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
    "total_revenue_usd",
    "route_density_tier",
]

REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS = [
    "pickup_date",
    "pulocationid",
    "dolocationid",
    "trip_count",
    "total_passengers",
    "total_km",
    "total_revenue_usd",
]

REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS = [
    "pickup_date",
    "pulocationid",
    "pu_zone",
    "pu_borough",
    "pickup_hour",
    "is_weekend",
    "trip_orders",
    "total_passengers",
    "orders_with_known_passengers",
]


def create_spark_session(app_name: str = "NYCTaxi-Silver-Gold-Pipeline") -> SparkSession:
    """Initialize SparkSession with AQE, Delta Lake, and NYC business timezone."""
    existing = globals().get("spark")
    if isinstance(existing, SparkSession):
        existing.conf.set("spark.sql.adaptive.enabled", "true")
        existing.conf.set("spark.sql.session.timeZone", BUSINESS_TIMEZONE)
        return existing

    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", BUSINESS_TIMEZONE)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .getOrCreate()
    )
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.set("spark.sql.session.timeZone", BUSINESS_TIMEZONE)
    return spark


# ==============================================================================
# 2. Hadoop FS Helpers
# ==============================================================================
def _path_exists(spark: SparkSession, uri: str) -> bool:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    return bool(jpath.getFileSystem(conf).exists(jpath))


def _delete_path_if_exists(spark: SparkSession, uri: str) -> None:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    if fs.exists(jpath):
        fs.delete(jpath, True)


def _write_json_text(spark: SparkSession, uri: str, payload: dict) -> None:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    out_stream = fs.create(jpath, True)
    try:
        out_stream.write(json.dumps(payload, indent=2).encode("utf-8"))
    finally:
        out_stream.close()


def _read_json_text(spark: SparkSession, uri: str) -> dict:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    in_stream = fs.open(jpath)
    try:
        reader = jvm.java.io.BufferedReader(jvm.java.io.InputStreamReader(in_stream, "UTF-8"))
        lines = []
        line = reader.readLine()
        while line is not None:
            lines.append(line)
            line = reader.readLine()
        return json.loads("\n".join(lines))
    finally:
        in_stream.close()


def _path_size_mb(spark: SparkSession, uri: str) -> float:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    if not fs.exists(jpath):
        return 0.0
    return round(fs.getContentSummary(jpath).getLength() / (1024.0 * 1024.0), 4)


# ==============================================================================
# 3. Shoelace Area-Weighted Centroid (Polygon, MultiPolygon, Holes — No Shapely)
# ==============================================================================
def _ring_signed_area_and_centroid(ring: list) -> tuple[float, float, float]:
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
        h_signed, h_cx, h_cy = _ring_signed_area_and_centroid(hole)
        h_area = abs(h_signed)
        if h_area > 0.0:
            net_area -= h_area
            wx -= h_area * h_cx
            wy -= h_area * h_cy

    if net_area <= 1e-18:
        return 0.0, 0.0, 0.0
    return net_area, wx / net_area, wy / net_area


def _compute_geojson_centroid(geom) -> tuple[float | None, float | None]:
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
        return round(float(total_wy / total_area), 6), round(float(total_wx / total_area), 6)

    # Degenerate zero-area fallback
    pts: list[tuple[float, float]] = []

    def _traverse(item):
        if isinstance(item, list) and len(item) >= 2 and isinstance(item[0], (int, float)):
            pts.append((float(item[0]), float(item[1])))
        elif isinstance(item, list):
            for sub in item:
                _traverse(sub)

    _traverse(raw_coords)
    if pts:
        return round(float(np.mean([p[1] for p in pts])), 6), round(float(np.mean([p[0] for p in pts])), 6)
    return None, None


def build_zones_lookup(spark: SparkSession, zones_path: str) -> DataFrame:
    """Load zones_raw.json, deduplicate by largest shape_area, and compute Shoelace centroids."""
    raw_df = spark.read.option("multiline", "true").json(zones_path)
    rows = [r.asDict(recursive=True) for r in raw_df.collect()]

    normalized = []
    for r in rows:
        norm = {str(k).lower().strip(): v for k, v in r.items()}
        try:
            loc_id = int(float(norm.get("locationid")))
        except (TypeError, ValueError):
            continue
        try:
            shape_area = float(norm.get("shape_area") or 0.0)
        except (TypeError, ValueError):
            shape_area = 0.0

        cent_lat, cent_lon = _compute_geojson_centroid(norm.get("the_geom"))
        normalized.append(
            (
                loc_id,
                str(norm.get("zone") or "Unknown"),
                str(norm.get("borough") or "Unknown"),
                cent_lat,
                cent_lon,
                shape_area,
            )
        )

    best_by_id = {}
    for item in sorted(normalized, key=lambda x: x[5], reverse=True):
        if item[0] not in best_by_id:
            best_by_id[item[0]] = item[:5]

    schema = StructType(
        [
            StructField("locationid", IntegerType(), False),
            StructField("zone", StringType(), True),
            StructField("borough", StringType(), True),
            StructField("centroid_lat", DoubleType(), True),
            StructField("centroid_lon", DoubleType(), True),
        ]
    )
    return spark.createDataFrame(list(best_by_id.values()), schema=schema)


# ==============================================================================
# 4. Canonical Silver Transformation & Quality Gate
# ==============================================================================
def _normalize_period_end(period_end: str | None) -> str | None:
    """Clamp YYYY-MM-DD (e.g. ADF's 'YYYY-MM-31') to the actual last valid day of that month."""
    if not period_end:
        return None
    raw = str(period_end)[:10]
    parts = raw.split("-")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        if 1 <= m <= 12:
            last_day = calendar.monthrange(y, m)[1]
            return f"{y:04d}-{m:02d}-{min(max(1, d), last_day):02d}"
    return raw


def _parse_years_spec(years_arg) -> list[int] | None:
    """Parse '2022..2025', '2022,2023', or list[int] into sorted distinct years."""
    if years_arg is None:
        return None
    if isinstance(years_arg, (list, tuple)):
        vals = [int(y) for y in years_arg]
        return sorted(dict.fromkeys(vals)) if vals else None
    raw = str(years_arg).strip()
    if not raw or raw.lower() == "all":
        return None
    out: list[int] = []
    for tok in raw.split(","):
        part = tok.strip()
        if not part:
            continue
        sep = ".." if ".." in part else ("-" if "-" in part else None)
        if sep:
            a, b = part.split(sep, 1)
            out.extend(range(int(a.strip()), int(b.strip()) + 1))
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out)) if out else None


def _resolve_silver_year_filter_and_glob(
    bronze_root: str,
    year: int | None,
    years=None,
    period_start: str | None = None,
    period_end: str | None = None,
) -> tuple[str, int | None, list[int] | None]:
    """Resolve Bronze TLC glob & year filter supporting multi-year periods seamlessly."""
    root = str(bronze_root).rstrip("/")
    parsed_years = _parse_years_spec(years)
    if parsed_years:
        if len(parsed_years) == 1:
            y0 = parsed_years[0]
            return f"{root}/tlc_trips/year={y0}/month=*/yellow_tripdata_*.parquet", y0, None
        return f"{root}/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet", None, parsed_years

    if period_start and period_end and len(str(period_start)) >= 4 and len(str(period_end)) >= 4:
        sy = int(str(period_start)[:4])
        ey = int(str(period_end)[:4])
        if sy != ey:
            return f"{root}/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet", None, list(range(sy, ey + 1))

    if year is None or int(year) <= 0:
        return f"{root}/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet", None, None

    year = int(year)
    return f"{root}/tlc_trips/year={year}/month=*/yellow_tripdata_*.parquet", year, None


def _union_balanced(frames: list[DataFrame]) -> DataFrame:
    """Balanced binary-tree union to keep Catalyst plan depth O(log N) across many monthly files."""
    if len(frames) == 1:
        return frames[0]
    current = list(frames)
    while len(current) > 1:
        nxt: list[DataFrame] = []
        for idx in range(0, len(current), 2):
            if idx + 1 < len(current):
                nxt.append(current[idx].union(current[idx + 1]))
            else:
                nxt.append(current[idx])
        current = nxt
    return current[0]


def _normalize_raw_trip_df(df_file: DataFrame, taxi_type: str, source_file: str) -> DataFrame:
    """Cast a single TLC Parquet file onto canonical Bronze types to avoid cross-year Parquet schema conflicts."""
    renamed = [RAW_COLUMN_ALIASES.get(c.lower().strip(), c.lower().strip()) for c in df_file.columns]
    df_norm = df_file.toDF(*renamed)
    if "airport_fee" not in df_norm.columns and taxi_type == "green":
        df_norm = df_norm.withColumn("airport_fee", F.lit(None).cast("double"))

    missing = [c for c in REQUIRED_RAW_TRIP_COLUMNS if c not in df_norm.columns]
    if missing:
        raise ValueError(f"Bronze schema violation in {source_file}: missing columns {missing}")

    int_cols = {"vendorid", "pulocationid", "dolocationid"}
    ts_cols = {"tpep_pickup_datetime", "tpep_dropoff_datetime"}
    str_cols = {"store_and_fwd_flag"}
    proj = []
    for c in REQUIRED_RAW_TRIP_COLUMNS:
        if c in ts_cols:
            proj.append(F.col(c).cast("timestamp").alias(c))
        elif c in str_cols:
            proj.append(F.col(c).cast("string").alias(c))
        elif c in int_cols:
            proj.append(F.col(c).cast("double").cast("long").alias(c))
        else:
            proj.append(F.col(c).cast("double").alias(c))
    proj.append(F.lit(str(taxi_type)).cast("string").alias("taxi_type"))
    proj.append(F.lit(str(source_file)).cast("string").alias("source_file"))
    return df_norm.select(*proj)


def _read_canonical_bronze_parquet_glob(
    spark_sess: SparkSession,
    glob_pattern: str,
    taxi_type: str,
    allowed_years: list[int] | None = None,
    required: bool = True,
) -> DataFrame | None:
    """Expand Bronze Parquet glob and normalize each file individually so INT32/INT64/DOUBLE drift never fails."""
    jvm = spark_sess._jvm
    conf = spark_sess._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(glob_pattern)
    fs = jpath.getFileSystem(conf)
    statuses = fs.globStatus(jpath)
    file_uris: list[str] = []
    if statuses:
        allowed_set = {int(y) for y in allowed_years} if allowed_years else None
        for st in statuses:
            uri = str(st.getPath().toString())
            name = uri.rstrip("/").rsplit("/", 1)[-1]
            if name.startswith(("_", ".")):
                continue
            if allowed_set is not None:
                ym_match = re.search(r"year=(\d{4})", uri)
                if ym_match and int(ym_match.group(1)) not in allowed_set:
                    continue
            file_uris.append(uri)

    if not file_uris:
        if required:
            raise FileNotFoundError(f"No Bronze Parquet files found matching: {glob_pattern}")
        return None

    frames = [
        _normalize_raw_trip_df(
            spark_sess.read.parquet(uri),
            taxi_type=taxi_type,
            source_file=uri.rstrip("/").rsplit("/", 1)[-1],
        )
        for uri in sorted(file_uris)
    ]
    return _union_balanced(frames)


def clean_and_enrich_trips(
    df_raw: DataFrame,
    df_zones: DataFrame,
    run_id: str = "local",
    valid_year: int | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    valid_years: list[int] | None = None,
) -> tuple[DataFrame, dict]:
    """
    Canonical Silver preprocessing synchronized with `src/validate.py` & `src/transform.py`:
    - Schema normalization & strict missing-column failure
    - Business timezone `America/New_York`
    - Metric-specific quality flags (no universal drop on passenger_count/fare)
    - Deterministic `source_record_key` (SHA-256 + occurrence index, without Spark partition-ID)
    - Nullable Haversine straight-line centroid distance (never 0.0 when missing)
    """
    renamed_cols = [RAW_COLUMN_ALIASES.get(c.lower().strip(), c.lower().strip()) for c in df_raw.columns]
    df = df_raw.toDF(*renamed_cols)

    if "taxi_type" in df.columns:
        df = df.withColumn(
            "taxi_type",
            F.coalesce(F.lower(F.trim(F.col("taxi_type").cast("string"))), F.lit("yellow")),
        )
        if "airport_fee" not in df.columns:
            df = df.withColumn("airport_fee", F.lit(None).cast("double"))
    else:
        df = df.withColumn("taxi_type", F.lit("yellow"))

    missing_bronze = [c for c in REQUIRED_RAW_TRIP_COLUMNS if c not in df.columns]
    if missing_bronze:
        raise ValueError(f"Bronze schema violation: missing columns {missing_bronze}")

    if "source_file" not in df.columns:
        df = df.withColumn("source_file", F.regexp_replace(F.input_file_name(), r"^.*/", ""))
    df = df.withColumn("run_id", F.lit(str(run_id)))

    # Parse timestamps and cast core numeric/ID columns lazily before single-pass count aggregation
    df = df.withColumn("tpep_pickup_datetime", F.to_timestamp(F.col("tpep_pickup_datetime")))
    df = df.withColumn("tpep_dropoff_datetime", F.to_timestamp(F.col("tpep_dropoff_datetime")))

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
    for col_name in float_cols:
        col_d = F.col(col_name).cast("double")
        df = df.withColumn(col_name, F.when(F.isnan(col_d), F.lit(None).cast("double")).otherwise(col_d))

    for id_col in ("vendorid", "pulocationid", "dolocationid"):
        df = df.withColumn(id_col, F.col(id_col).cast("double").cast("int"))

    pu_cond = F.col("tpep_pickup_datetime").isNotNull()
    period_cond = pu_cond
    if valid_years:
        period_cond = period_cond & F.year("tpep_pickup_datetime").isin([int(y) for y in valid_years])
    elif valid_year is not None:
        period_cond = period_cond & (F.year("tpep_pickup_datetime") == int(valid_year))
    if period_start:
        period_cond = period_cond & (F.to_date("tpep_pickup_datetime") >= F.lit(str(period_start)[:10]))
    if period_end:
        norm_end = _normalize_period_end(period_end)
        period_cond = period_cond & (F.to_date("tpep_pickup_datetime") <= F.lit(norm_end))

    vendor_cond = period_cond & F.col("vendorid").isNotNull() & F.col("vendorid").isin(ALLOWED_VENDOR_IDS)

    counts = df.agg(
        F.count(F.lit(1)).alias("initial_count"),
        F.coalesce(F.sum(F.when(pu_cond, F.lit(1)).otherwise(F.lit(0))), F.lit(0)).alias("after_pu_count"),
        F.coalesce(F.sum(F.when(period_cond, F.lit(1)).otherwise(F.lit(0))), F.lit(0)).alias("after_period_count"),
        F.coalesce(F.sum(F.when(vendor_cond, F.lit(1)).otherwise(F.lit(0))), F.lit(0)).alias("after_vendor_count"),
    ).collect()[0]

    initial_count = int(counts["initial_count"])
    after_pu_count = int(counts["after_pu_count"])
    after_period_count = int(counts["after_period_count"])
    after_vendor_count = int(counts["after_vendor_count"])
    parse_error_count = initial_count - after_pu_count
    out_of_period_count = after_pu_count - after_period_count
    unsupported_vendor_count = after_period_count - after_vendor_count

    df = df.filter(vendor_cond)

    raw_dur = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60.0
    df = df.withColumn(
        "trip_duration_minutes",
        F.when(F.col("tpep_dropoff_datetime").isNotNull() & (raw_dur >= 0.0), raw_dur).otherwise(
            F.lit(None).cast("double")
        ),
    )

    # Metric-specific quality flags
    df = (
        df.withColumn("is_valid_order", F.lit(True))
        .withColumn("revenue_observed", F.col("total_amount").isNotNull())
        .withColumn("amount_adjustment_flag", F.col("revenue_observed") & (F.col("total_amount") <= 0.0))
        .withColumn(
            "passenger_count_observed",
            F.col("passenger_count").isNotNull()
            & (F.col("passenger_count") >= MIN_PASSENGERS)
            & (F.col("passenger_count") <= MAX_PASSENGERS),
        )
        .withColumn(
            "distance_observed",
            F.col("trip_distance").isNotNull()
            & (F.col("trip_distance") > 0.0)
            & (F.col("trip_distance") <= MAX_TRIP_DISTANCE_MILES),
        )
        .withColumn(
            "duration_observed",
            F.col("trip_duration_minutes").isNotNull()
            & (F.col("trip_duration_minutes") >= MIN_DURATION_MINUTES)
            & (F.col("trip_duration_minutes") <= MAX_DURATION_MINUTES),
        )
        .withColumn(
            "is_outlier_flagged",
            (~F.col("distance_observed")) | (~F.col("duration_observed")) | F.col("amount_adjustment_flag"),
        )
    )

    # Deterministic SHA-256 fingerprint + occurrence index (without Spark partition-ID)
    base_fingerprint = F.sha2(
        F.concat_ws(
            "|",
            F.coalesce(F.col("source_file"), F.lit("unknown")),
            F.coalesce(F.col("vendorid").cast("string"), F.lit("")),
            F.coalesce(F.date_format(F.col("tpep_pickup_datetime"), "yyyy-MM-dd'T'HH:mm:ss"), F.lit("NaT")),
            F.coalesce(F.date_format(F.col("tpep_dropoff_datetime"), "yyyy-MM-dd'T'HH:mm:ss"), F.lit("NaT")),
            F.coalesce(F.col("pulocationid").cast("string"), F.lit("")),
            F.coalesce(F.col("dolocationid").cast("string"), F.lit("")),
            F.coalesce(F.col("passenger_count").cast("int").cast("string"), F.lit("")),
            F.coalesce(F.format_number(F.col("trip_distance"), 4), F.lit("")),
            F.coalesce(F.format_number(F.col("fare_amount"), 2), F.lit("")),
            F.coalesce(F.format_number(F.col("total_amount"), 2), F.lit("")),
        ),
        256,
    )
    df = df.withColumn("_base_hash", base_fingerprint)
    occ_win = Window.partitionBy("source_file", "_base_hash").orderBy(F.lit(1))
    df = df.withColumn("_occ_idx", F.row_number().over(occ_win) - F.lit(1))
    df = df.withColumn(
        "source_record_key",
        F.concat(F.col("_base_hash"), F.lit("_"), F.col("_occ_idx").cast("string")),
    )

    # Left-join zones (enrich official TLC #264/#265 codes cleanly; missing coords stay null)
    pu_zones = F.broadcast(
        df_zones.select(
            F.col("locationid").alias("pulocationid"),
            F.col("zone").alias("pu_zone"),
            F.col("borough").alias("pu_borough"),
            F.col("centroid_lat").alias("pu_centroid_lat"),
            F.col("centroid_lon").alias("pu_centroid_lon"),
        )
    )
    do_zones = F.broadcast(
        df_zones.select(
            F.col("locationid").alias("dolocationid"),
            F.col("zone").alias("do_zone"),
            F.col("borough").alias("do_borough"),
            F.col("centroid_lat").alias("do_centroid_lat"),
            F.col("centroid_lon").alias("do_centroid_lon"),
        )
    )
    df = df.join(pu_zones, on="pulocationid", how="left").join(do_zones, on="dolocationid", how="left")
    for prefix, id_col in (("pu", "pulocationid"), ("do", "dolocationid")):
        z_col, b_col = f"{prefix}_zone", f"{prefix}_borough"
        z_low = F.lower(F.trim(F.coalesce(F.col(z_col), F.lit(""))))
        is_placeholder = z_low.isin("", "unknown", "nv", "n/a", "nan", "none")
        is_outside = is_placeholder | (z_low == F.lit("outside of nyc"))
        df = df.withColumn(
            z_col,
            F.when(is_placeholder & (F.col(id_col) == 264), F.lit("Unknown Zone (TLC #264)"))
            .when(is_outside & (F.col(id_col) == 265), F.lit("Outside of NYC (TLC #265)"))
            .when(z_low == F.lit(""), F.lit("Unknown"))
            .otherwise(F.col(z_col)),
        ).withColumn(
            b_col,
            F.when(is_outside & (F.col(id_col) == 265), F.lit("Outside NYC"))
            .otherwise(F.coalesce(F.col(b_col), F.lit("Unknown"))),
        )

    # Temporal features (day_of_week aligned with pandas: 0=Monday .. 6=Sunday)
    df = (
        df.withColumn("pickup_date", F.to_date("tpep_pickup_datetime").cast("string"))
        .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .withColumn("day_of_week", F.pmod(F.dayofweek("tpep_pickup_datetime") + F.lit(5), F.lit(7)))
        .withColumn("is_weekend", F.when(F.col("day_of_week") >= 5, 1).otherwise(0))
        .withColumn(
            "is_jfk_trip",
            F.when((F.col("pulocationid") == 132) | (F.col("dolocationid") == 132), 1).otherwise(0),
        )
        .withColumn(
            "is_lga_trip",
            F.when((F.col("pulocationid") == 138) | (F.col("dolocationid") == 138), 1).otherwise(0),
        )
        .withColumn(
            "is_ewr_trip",
            F.when((F.col("pulocationid") == 1) | (F.col("dolocationid") == 1), 1).otherwise(0),
        )
        .withColumn(
            "is_airport_trip",
            F.when(F.col("pulocationid").isin(AIRPORT_ZONE_IDS) | F.col("dolocationid").isin(AIRPORT_ZONE_IDS), 1)
            .otherwise(0),
        )
    )

    # Nullable Haversine centroid straight-line distance
    has_coords = (
        F.col("pu_centroid_lat").isNotNull()
        & F.col("pu_centroid_lon").isNotNull()
        & F.col("do_centroid_lat").isNotNull()
        & F.col("do_centroid_lon").isNotNull()
    )
    phi1 = F.radians(F.col("pu_centroid_lat"))
    phi2 = F.radians(F.col("do_centroid_lat"))
    d_phi = F.radians(F.col("do_centroid_lat") - F.col("pu_centroid_lat"))
    d_lam = F.radians(F.col("do_centroid_lon") - F.col("pu_centroid_lon"))
    hav_a = F.pow(F.sin(d_phi / 2.0), 2) + F.cos(phi1) * F.cos(phi2) * F.pow(F.sin(d_lam / 2.0), 2)
    hav_a_clipped = F.greatest(F.least(hav_a, F.lit(1.0)), F.lit(0.0))
    hav_miles = F.lit(EARTH_RADIUS_MILES) * (F.lit(2.0) * F.asin(F.sqrt(hav_a_clipped)))

    df = df.withColumn(
        "haversine_distance_miles",
        F.when(has_coords, F.round(hav_miles, 4)).otherwise(F.lit(None).cast("double")),
    )

    df_silver = df.select(*REQUIRED_SILVER_COLUMNS)
    quality_summary = {
        "initial_count": int(initial_count),
        "quarantined_parse_error": int(parse_error_count),
        "quarantined_out_of_period": int(out_of_period_count),
        "quarantined_unsupported_vendor": int(unsupported_vendor_count),
        "final_valid_orders": int(after_vendor_count),
    }
    return df_silver, quality_summary


def _try_incremental_silver(
    spark_sess: SparkSession,
    run_id: str,
    data_mode: str,
    period_start: str | None,
    period_end: str | None,
    resolved_year: int | None,
    resolved_years: list[int] | None,
    min_silver_valid_rows: int,
    bronze_root: str,
    silver_root: str,
    write_delta: bool,
    df_zones: DataFrame,
) -> dict | None:
    """Safely process ONLY a newly arrived month into Silver Parquet/ORC/Delta, or reuse on idempotent retry."""
    norm_end = _normalize_period_end(period_end)
    target_ym = norm_end[:7] if norm_end and len(norm_end) >= 7 else None
    silver_pq_path = f"{silver_root}/parquet/trips_enriched"
    silver_orc_path = f"{silver_root}/orc/trips_enriched"
    silver_delta_path = f"{silver_root}/delta/trips_enriched"
    silver_manifest_uri = f"{silver_root}/silver_manifest.json"

    if not (
        target_ym
        and re.match(r"^\d{4}-\d{2}$", target_ym)
        and _path_exists(spark_sess, silver_manifest_uri)
        and _path_exists(spark_sess, silver_pq_path)
        and _path_exists(spark_sess, silver_orc_path)
        and (not write_delta or _path_exists(spark_sess, silver_delta_path))
    ):
        return None

    try:
        prev_manifest = _read_json_text(spark_sess, silver_manifest_uri)
    except Exception:
        return None

    if not (
        prev_manifest
        and prev_manifest.get("silver_status") == "Succeeded"
        and int(prev_manifest.get("parquet_row_count") or 0) > 0
        and int(prev_manifest.get("parquet_row_count") or 0)
        == int(prev_manifest.get("silver_distinct_trip_rows") or -1)
    ):
        return None

    y_str, m_str = target_ym.split("-")
    m_yellow_name = f"yellow_tripdata_{y_str}-{m_str}.parquet"
    m_green_name = f"green_tripdata_{y_str}-{m_str}.parquet"
    b_root = str(bronze_root).rstrip("/")
    m_yellow_uri = f"{b_root}/tlc_trips/year={int(y_str)}/month={m_str}/{m_yellow_name}"
    m_green_uri = f"{b_root}/tlc_green_trips/year={int(y_str)}/month={m_str}/{m_green_name}"
    existing_sources = {
        str(r[0])
        for r in spark_sess.read.parquet(silver_pq_path).select("source_file").distinct().collect()
    }

    incremental_reuse = (
        m_yellow_name in existing_sources
        and str(prev_manifest.get("date_max", ""))[:7] >= target_ym
    )
    if incremental_reuse:
        expected_count = int(prev_manifest["parquet_row_count"])
        quality_summary = prev_manifest.get("quality_summary") or {
            "initial_count": expected_count,
            "quarantined_parse_error": 0,
            "quarantined_out_of_period": 0,
            "quarantined_unsupported_vendor": 0,
            "final_valid_orders": expected_count,
        }
        distinct_override = int(prev_manifest["silver_distinct_trip_rows"])
    elif (
        m_yellow_name not in existing_sources
        and m_green_name not in existing_sources
        and _path_exists(spark_sess, m_yellow_uri)
    ):
        df_raw_trips = _normalize_raw_trip_df(
            spark_sess.read.parquet(m_yellow_uri),
            taxi_type="yellow",
            source_file=m_yellow_name,
        )
        if _path_exists(spark_sess, m_green_uri):
            df_green = _normalize_raw_trip_df(
                spark_sess.read.parquet(m_green_uri),
                taxi_type="green",
                source_file=m_green_name,
            )
            df_raw_trips = df_raw_trips.union(df_green)

        df_silver, new_quality = clean_and_enrich_trips(
            df_raw_trips,
            df_zones,
            run_id=run_id,
            valid_year=resolved_year,
            valid_years=resolved_years,
            period_start=period_start,
            period_end=period_end,
        )
        df_silver = df_silver.persist(StorageLevel.MEMORY_AND_DISK)
        new_rows_expected = int(new_quality["final_valid_orders"])
        new_distinct = int(df_silver.select("source_record_key").distinct().count())
        if new_distinct != new_rows_expected:
            df_silver.unpersist()
            raise RuntimeError(
                f"Incremental Silver uniqueness failed for {target_ym}: "
                f"distinct={new_distinct}, rows={new_rows_expected}"
            )
        df_silver.write.mode("append").option("compression", "snappy").parquet(silver_pq_path)
        df_silver.write.mode("append").option("compression", "zlib").orc(silver_orc_path)
        if write_delta:
            if DeltaTable.isDeltaTable(spark_sess, silver_delta_path):
                silver_dt = DeltaTable.forPath(spark_sess, silver_delta_path)
                (
                    silver_dt.alias("t")
                    .merge(df_silver.alias("s"), "t.source_record_key = s.source_record_key")
                    .whenMatchedUpdateAll()
                    .whenNotMatchedInsertAll()
                    .execute()
                )
                silver_dt.vacuum(168)
            else:
                df_silver.write.format("delta").mode("append").save(silver_delta_path)
        df_silver.unpersist()

        df_zones.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(
            f"{silver_root}/parquet/zones_lookup"
        )
        df_zones.coalesce(1).write.mode("overwrite").option("compression", "zlib").orc(
            f"{silver_root}/orc/zones_lookup"
        )
        prev_q = prev_manifest.get("quality_summary") or {}
        quality_summary = {
            "initial_count": int(prev_q.get("initial_count", 0)) + int(new_quality["initial_count"]),
            "quarantined_parse_error": (
                int(prev_q.get("quarantined_parse_error", 0))
                + int(new_quality["quarantined_parse_error"])
            ),
            "quarantined_out_of_period": (
                int(prev_q.get("quarantined_out_of_period", 0))
                + int(new_quality["quarantined_out_of_period"])
            ),
            "quarantined_unsupported_vendor": (
                int(prev_q.get("quarantined_unsupported_vendor", 0))
                + int(new_quality["quarantined_unsupported_vendor"])
            ),
            "final_valid_orders": int(prev_manifest["parquet_row_count"]) + new_rows_expected,
        }
        expected_count = int(quality_summary["final_valid_orders"])
        distinct_override = expected_count
    else:
        return None

    pq_df = spark_sess.read.parquet(silver_pq_path)
    orc_df = spark_sess.read.orc(silver_orc_path)
    pq_count = int(pq_df.count())
    orc_count = int(orc_df.count())
    if set(pq_df.columns) != set(REQUIRED_SILVER_COLUMNS) or set(orc_df.columns) != set(REQUIRED_SILVER_COLUMNS):
        raise RuntimeError("Silver schema read-back mismatch against REQUIRED_SILVER_COLUMNS.")
    if pq_count != expected_count or orc_count != pq_count:
        raise RuntimeError(
            f"Incremental Silver row-count mismatch: expected={expected_count}, parquet={pq_count}, orc={orc_count}"
        )
    delta_count = None
    if write_delta:
        delta_count = int(spark_sess.read.format("delta").load(silver_delta_path).count())
        if delta_count != pq_count:
            raise RuntimeError(f"Incremental Silver Delta mismatch: parquet={pq_count}, delta={delta_count}")
    if distinct_override < int(min_silver_valid_rows):
        raise RuntimeError(
            f"Silver Quality Gate FAILED: distinct valid trips {distinct_override:,} < {min_silver_valid_rows:,}"
        )

    date_bounds = pq_df.agg(F.min("pickup_date").alias("dmin"), F.max("pickup_date").alias("dmax")).collect()[0]
    manifest = {
        "run_id": str(run_id),
        "data_mode": data_mode,
        "silver_status": "Succeeded",
        "incremental_mode": "reuse" if incremental_reuse else "append",
        "silver_valid_trip_rows": int(pq_count),
        "silver_distinct_trip_rows": int(distinct_override),
        "parquet_row_count": int(pq_count),
        "orc_row_count": int(orc_count),
        "delta_row_count": int(delta_count) if delta_count is not None else None,
        "socrata_csv_converted_rows": 0,
        "date_min": str(date_bounds["dmin"]),
        "date_max": str(date_bounds["dmax"]),
        "quality_summary": quality_summary,
        "parquet_path": silver_pq_path,
        "orc_path": silver_orc_path,
        "delta_path": silver_delta_path if write_delta else None,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_text(spark_sess, silver_manifest_uri, manifest)
    return manifest


def run_silver(
    spark: SparkSession | None = None,
    year: int = 2024,
    run_id: str = "manual",
    data_mode: str = "production",
    period_start: str | None = None,
    period_end: str | None = None,
    min_silver_valid_rows: int = MIN_SILVER_VALID_ROWS,
    bronze_root: str = f"{BASE_URI}/raw",
    silver_root: str = f"{BASE_URI}/silver",
    write_delta: bool = True,
    stop_session: bool = True,
    years: str | list[int] | None = None,
) -> dict:
    """
    ADF Activity: NB_NYCTAXI_SILVER
    Writes Silver Parquet, ORC, optional Delta, zones_lookup, and separate Socrata CSV conversion;
    supports safe idempotent incremental monthly append when prior Silver state is verified;
    executes full read-back validation + Silver Quality Gate; writes `silver_manifest.json`.
    """
    spark_sess = spark or create_spark_session("NB_NYCTAXI_SILVER")
    try:
        tlc_glob, resolved_year, resolved_years = _resolve_silver_year_filter_and_glob(
            bronze_root=bronze_root,
            year=year,
            years=years,
            period_start=period_start,
            period_end=period_end,
        )
        zones_path = f"{bronze_root}/zones/zones_raw.json"
        df_zones = build_zones_lookup(spark_sess, zones_path)

        inc_manifest = _try_incremental_silver(
            spark_sess=spark_sess,
            run_id=run_id,
            data_mode=data_mode,
            period_start=period_start,
            period_end=period_end,
            resolved_year=resolved_year,
            resolved_years=resolved_years,
            min_silver_valid_rows=min_silver_valid_rows,
            bronze_root=bronze_root,
            silver_root=silver_root,
            write_delta=write_delta,
            df_zones=df_zones,
        )
        if inc_manifest is not None:
            return inc_manifest

        silver_pq_path = f"{silver_root}/parquet/trips_enriched"
        silver_orc_path = f"{silver_root}/orc/trips_enriched"
        silver_delta_path = f"{silver_root}/delta/trips_enriched"

        df_raw_trips = _read_canonical_bronze_parquet_glob(
            spark_sess,
            tlc_glob,
            taxi_type="yellow",
            allowed_years=resolved_years,
            required=True,
        )

        green_glob = tlc_glob.replace("/tlc_trips/", "/tlc_green_trips/").replace(
            "yellow_tripdata_", "green_tripdata_"
        )
        df_green = _read_canonical_bronze_parquet_glob(
            spark_sess,
            green_glob,
            taxi_type="green",
            allowed_years=resolved_years,
            required=False,
        )
        if df_green is not None:
            df_raw_trips = df_raw_trips.union(df_green)

        df_silver, quality_summary = clean_and_enrich_trips(
            df_raw_trips,
            df_zones,
            run_id=run_id,
            valid_year=resolved_year,
            valid_years=resolved_years,
            period_start=period_start,
            period_end=period_end,
        )

        expected_count = int(quality_summary["final_valid_orders"])

        df_silver.write.mode("overwrite").option("compression", "snappy").parquet(silver_pq_path)
        pq_df_for_exports = spark_sess.read.parquet(silver_pq_path)
        pq_df_for_exports.write.mode("overwrite").option("compression", "zlib").orc(silver_orc_path)

        df_zones.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(
            f"{silver_root}/parquet/zones_lookup"
        )
        df_zones.coalesce(1).write.mode("overwrite").option("compression", "zlib").orc(
            f"{silver_root}/orc/zones_lookup"
        )

        if write_delta:
            pq_df_for_exports.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
                silver_delta_path
            )
            if expected_count <= 20_000_000:
                DeltaTable.forPath(spark_sess, silver_delta_path).optimize().executeCompaction()

        # Optional separate Socrata CSV conversion proof (never merged into main trips_enriched)
        socrata_glob = f"{bronze_root}/socrata_csv/run_id={run_id}/batch=*/*.csv"
        socrata_converted_rows = 0
        try:
            if _path_exists(spark_sess, f"{bronze_root}/socrata_csv/run_id={run_id}"):
                df_soc_raw = spark_sess.read.option("header", True).option("inferSchema", True).csv(socrata_glob)
                df_soc_silver, _ = clean_and_enrich_trips(df_soc_raw, df_zones, run_id=run_id)
                socrata_converted_rows = df_soc_silver.count()
                df_soc_silver.write.mode("overwrite").option("compression", "snappy").parquet(
                    f"{silver_root}/parquet/socrata_csv_sample"
                )
                df_soc_silver.write.mode("overwrite").option("compression", "zlib").orc(
                    f"{silver_root}/orc/socrata_csv_sample"
                )
        except Exception as exc:
            print(f"[Silver] Optional Socrata CSV conversion skipped/note: {exc}")

        # Mandatory Read-back Verification & Silver Quality Gate
        pq_df = spark_sess.read.parquet(silver_pq_path)
        orc_df = spark_sess.read.orc(silver_orc_path)
        pq_count = pq_df.count()
        orc_count = orc_df.count()
        distinct_keys = pq_df.select("source_record_key").distinct().count()

        if set(pq_df.columns) != set(REQUIRED_SILVER_COLUMNS) or set(orc_df.columns) != set(REQUIRED_SILVER_COLUMNS):
            raise RuntimeError("Silver schema read-back mismatch against REQUIRED_SILVER_COLUMNS.")
        if pq_count != expected_count or orc_count != pq_count:
            raise RuntimeError(
                f"Silver row-count read-back mismatch: expected={expected_count}, parquet={pq_count}, orc={orc_count}"
            )

        delta_count = None
        if write_delta:
            delta_df = spark_sess.read.format("delta").load(silver_delta_path)
            delta_count = delta_df.count()
            if delta_count != pq_count:
                raise RuntimeError(f"Silver Delta row-count mismatch: parquet={pq_count}, delta={delta_count}")

        if distinct_keys < int(min_silver_valid_rows):
            raise RuntimeError(
                f"Silver Quality Gate FAILED: distinct valid trips {distinct_keys:,} < {min_silver_valid_rows:,}"
            )

        date_bounds = pq_df.agg(F.min("pickup_date").alias("dmin"), F.max("pickup_date").alias("dmax")).collect()[0]
        manifest = {
            "run_id": str(run_id),
            "data_mode": data_mode,
            "silver_status": "Succeeded",
            "silver_valid_trip_rows": int(pq_count),
            "silver_distinct_trip_rows": int(distinct_keys),
            "parquet_row_count": int(pq_count),
            "orc_row_count": int(orc_count),
            "delta_row_count": int(delta_count) if delta_count is not None else None,
            "socrata_csv_converted_rows": int(socrata_converted_rows),
            "date_min": str(date_bounds["dmin"]),
            "date_max": str(date_bounds["dmax"]),
            "quality_summary": quality_summary,
            "parquet_path": silver_pq_path,
            "orc_path": silver_orc_path,
            "delta_path": silver_delta_path if write_delta else None,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_text(spark_sess, f"{silver_root}/silver_manifest.json", manifest)
        return manifest
    finally:
        if stop_session and spark is None:
            spark_sess.stop()


# ==============================================================================
# 5. Gold Stage (Strictly After Silver Gate Succeeded — Never Reads Bronze Aggregates)
# ==============================================================================
def run_spark_format_benchmark(spark: SparkSession, silver_root: str, gold_root: str) -> DataFrame:
    """Compare storage size & query latency across Silver CSV baseline, Parquet, ORC, and Delta."""
    pq_path = f"{silver_root}/parquet/trips_enriched"
    orc_path = f"{silver_root}/orc/trips_enriched"
    delta_path = f"{silver_root}/delta/trips_enriched"
    tmp_csv_uri = f"{gold_root}/_tmp_benchmark_silver_csv"

    try:
        spark.read.parquet(pq_path).coalesce(2).write.mode("overwrite").option("header", "true").csv(tmp_csv_uri)
        csv_total_mb = _path_size_mb(spark, tmp_csv_uri)

        targets = [
            ("Silver CSV (Baseline)", "csv", tmp_csv_uri, csv_total_mb),
            ("Silver Parquet (Snappy)", "parquet", pq_path, _path_size_mb(spark, pq_path)),
            ("Silver ORC (ZLIB)", "orc", orc_path, _path_size_mb(spark, orc_path)),
        ]
        if _path_exists(spark, delta_path):
            targets.append(("Silver Delta Lake", "delta", delta_path, _path_size_mb(spark, delta_path)))

        results = []
        for label, fmt, path, size_mb in targets:
            spark.catalog.clearCache()
            t0 = time.perf_counter()
            if fmt == "csv":
                df_fmt = (
                    spark.read.option("header", "true")
                    .csv(path)
                    .withColumn("trip_distance", F.col("trip_distance").cast("double"))
                    .withColumn("total_amount", F.col("total_amount").cast("double"))
                    .withColumn("pulocationid", F.col("pulocationid").cast("int"))
                )
            else:
                df_fmt = spark.read.format(fmt).load(path)

            df_fmt.createOrReplaceTempView("bench_trips")
            _ = spark.sql(
                "SELECT pulocationid, COUNT(*) AS n, AVG(trip_distance) AS avg_dist, "
                "SUM(total_amount) AS rev FROM bench_trips WHERE pulocationid BETWEEN 100 AND 240 "
                "GROUP BY pulocationid"
            ).collect()
            elapsed_s = round(time.perf_counter() - t0, 3)
            saving_pct = round((1.0 - (size_mb / csv_total_mb)) * 100.0, 2) if csv_total_mb > 0 else 0.0
            results.append((label, size_mb, saving_pct, elapsed_s))

        schema = StructType(
            [
                StructField("format_name", StringType(), False),
                StructField("storage_size_mb", DoubleType(), False),
                StructField("compression_saving_pct", DoubleType(), False),
                StructField("spark_query_latency_sec", DoubleType(), False),
            ]
        )
        bench_df = spark.createDataFrame(results, schema=schema)
        bench_path = f"{gold_root}/spark_format_benchmark"
        bench_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{bench_path}/csv")
        bench_df.coalesce(1).write.mode("overwrite").parquet(f"{bench_path}/parquet")
        return bench_df
    finally:
        _delete_path_if_exists(spark, tmp_csv_uri)


def run_gold(
    spark: SparkSession | None = None,
    run_id: str = "manual",
    period_start: str | None = None,
    period_end: str | None = None,
    silver_root: str = f"{BASE_URI}/silver",
    gold_root: str = f"{BASE_URI}/gold",
    stop_session: bool = True,
    run_benchmark: bool | None = None,
) -> dict:
    """
    ADF Activity: NB_NYCTAXI_GOLD
    Runs ONLY after Silver Quality Gate has `silver_status == "Succeeded"`.
    Reads ONLY validated Silver Parquet; never touches `raw/population_aggregates/`.
    """
    spark_sess = spark or create_spark_session("NB_NYCTAXI_GOLD")
    df_silver = None
    df_od_base = None
    try:
        silver_manifest_uri = f"{silver_root}/silver_manifest.json"
        if not _path_exists(spark_sess, silver_manifest_uri):
            raise RuntimeError(f"Silver manifest missing at {silver_manifest_uri}; Gold aborted.")
        silver_manifest = _read_json_text(spark_sess, silver_manifest_uri)
        if silver_manifest.get("silver_status") != "Succeeded":
            raise RuntimeError(f"Silver Quality Gate not Succeeded: {silver_manifest.get('silver_status')}")
        if str(silver_manifest.get("run_id")) != str(run_id):
            raise RuntimeError(
                f"Run ID mismatch: Gold expected {run_id}, Silver manifest has {silver_manifest.get('run_id')}"
            )

        silver_pq_path = f"{silver_root}/parquet/trips_enriched"
        gold_silver_cols = [
            "taxi_type",
            "vendorid",
            "pickup_date",
            "day_of_week",
            "is_weekend",
            "pickup_hour",
            "pulocationid",
            "dolocationid",
            "pu_zone",
            "pu_borough",
            "do_zone",
            "do_borough",
            "source_record_key",
            "passenger_count_observed",
            "passenger_count",
            "revenue_observed",
            "total_amount",
            "distance_observed",
            "trip_distance",
            "haversine_distance_miles",
        ]
        df_silver = (
            spark_sess.read.parquet(silver_pq_path)
            .filter(F.col("is_valid_order") == F.lit(True))
            .select(*gold_silver_cols)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        # 1. Gold: daily_corporate_argo (grouped by taxi_type: 1=Yellow Taxi, 2=Green Taxi)
        seg_col = (
            F.when(F.lower(F.trim(F.col("taxi_type"))) == F.lit("green"), F.lit(2))
            .otherwise(F.lit(1))
            if "taxi_type" in df_silver.columns
            else F.coalesce(F.col("vendorid"), F.lit(-1))
        )
        obs_rev = F.when(F.col("revenue_observed"), F.col("total_amount")).otherwise(F.lit(0.0))
        obs_pax = F.when(F.col("passenger_count_observed"), F.col("passenger_count")).otherwise(F.lit(0.0))
        obs_dist = F.when(F.col("distance_observed"), F.col("trip_distance")).otherwise(F.lit(0.0))

        df_daily = (
            df_silver.withColumn("_vid", seg_col)
            .groupBy("pickup_date", F.col("_vid").alias("vendorid"), "day_of_week", "is_weekend")
            .agg(
                F.count("source_record_key").cast("long").alias("trip_orders"),
                F.sum(obs_pax).cast("long").alias("total_passengers"),
                F.sum(F.col("passenger_count_observed").cast("long")).alias("orders_with_known_passengers"),
                F.sum(F.col("revenue_observed").cast("long")).alias("income_observed_count"),
                F.round(F.sum(obs_dist), 2).alias("total_distance_miles"),
                F.sum(F.col("distance_observed").cast("long")).alias("distance_observed_count"),
                F.round(F.sum(obs_dist) * F.lit(MILES_TO_KM), 2).alias("total_km"),
                F.round(F.sum(obs_rev), 2).alias("total_revenue_usd"),
            )
            .withColumn(
                "vendor_name",
                F.when(F.col("vendorid") == 1, F.lit(TAXI_TYPE_NAMES["yellow"]))
                .when(F.col("vendorid") == 2, F.lit(TAXI_TYPE_NAMES["green"]))
                .when(F.col("vendorid") == -1, F.lit("Unknown"))
                .otherwise(F.concat(F.lit("Segment "), F.col("vendorid").cast("string"))),
            )
            .withColumn(
                "avg_revenue_per_trip",
                F.when(
                    F.col("income_observed_count") > 0,
                    F.round(F.col("total_revenue_usd") / F.col("income_observed_count"), 2),
                ).otherwise(F.lit(None).cast("double")),
            )
            .withColumn(
                "avg_km_per_trip",
                F.when(
                    F.col("distance_observed_count") > 0,
                    F.round(F.col("total_km") / F.col("distance_observed_count"), 3),
                ).otherwise(F.lit(None).cast("double")),
            )
            .select(*REQUIRED_GOLD_DAILY_ARGO_COLUMNS)
            .orderBy("pickup_date", "vendorid")
        )

        daily_path = f"{gold_root}/daily_corporate_argo"
        df_daily.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(daily_path)

        # Flat single-file Parquet ML input per run_id for Azure ML v2 Batch Endpoint
        ml_input_dir = f"{gold_root}/ml_timeseries_input/run_id={run_id}"
        df_daily.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(ml_input_dir)

        # 2. Gold: od_route_summary (historical ranking)
        p_start = period_start or silver_manifest.get("date_min")
        p_end = _normalize_period_end(period_end) or silver_manifest.get("date_max")
        df_od_base = (
            df_silver.withColumn("pulocationid", F.coalesce(F.col("pulocationid"), F.lit(-1)))
            .withColumn("dolocationid", F.coalesce(F.col("dolocationid"), F.lit(-1)))
            .groupBy("pulocationid", "pu_zone", "pu_borough", "dolocationid", "do_zone", "do_borough")
            .agg(
                F.count("source_record_key").cast("long").alias("trip_count"),
                F.sum(obs_pax).cast("long").alias("total_passengers"),
                F.round(
                    F.avg(F.when(F.col("distance_observed"), F.col("trip_distance"))), 3
                ).alias("avg_trip_distance_miles"),
                F.round(
                    F.avg(F.when(F.col("distance_observed"), F.col("trip_distance"))) * F.lit(MILES_TO_KM), 3
                ).alias("avg_trip_km"),
                F.round(F.avg("haversine_distance_miles"), 3).alias("avg_haversine_miles"),
                F.round(F.sum(obs_rev), 2).alias("total_revenue_usd"),
            )
            .withColumn("period_start", F.lit(str(p_start)))
            .withColumn("period_end", F.lit(str(p_end)))
        ).persist(StorageLevel.MEMORY_AND_DISK)

        od_count = df_od_base.count()
        if od_count >= 3:
            q30, q80 = df_od_base.approxQuantile("trip_count", [0.30, 0.80], 0.001)
            tier_expr = (
                F.when(F.col("trip_count") >= F.lit(q80), F.lit("Rame"))
                .when(F.col("trip_count") >= F.lit(q30), F.lit("Sedang"))
                .otherwise(F.lit("Sepi"))
            )
        else:
            tier_expr = F.lit("Sedang")

        df_od = (
            df_od_base.withColumn("route_density_tier", tier_expr)
            .select(*REQUIRED_GOLD_OD_ROUTE_COLUMNS)
            .orderBy(F.col("trip_count").desc())
        )
        df_od.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(
            f"{gold_root}/od_route_summary"
        )

        # 3. Gold: route_daily_demand
        df_route_daily = (
            df_silver.withColumn("pulocationid", F.coalesce(F.col("pulocationid"), F.lit(-1)))
            .withColumn("dolocationid", F.coalesce(F.col("dolocationid"), F.lit(-1)))
            .groupBy("pickup_date", "pulocationid", "dolocationid")
            .agg(
                F.count("source_record_key").cast("long").alias("trip_count"),
                F.sum(obs_pax).cast("long").alias("total_passengers"),
                F.round(F.sum(obs_dist) * F.lit(MILES_TO_KM), 2).alias("total_km"),
                F.round(F.sum(obs_rev), 2).alias("total_revenue_usd"),
            )
            .select(*REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS)
        )
        df_route_daily.write.mode("overwrite").option("compression", "snappy").parquet(
            f"{gold_root}/route_daily_demand"
        )

        # 4. Gold: hourly_demand (retaining pickup_date)
        df_hourly = (
            df_silver.withColumn("pulocationid", F.coalesce(F.col("pulocationid"), F.lit(-1)))
            .groupBy("pickup_date", "pulocationid", "pu_zone", "pu_borough", "pickup_hour", "is_weekend")
            .agg(
                F.count("source_record_key").cast("long").alias("trip_orders"),
                F.sum(obs_pax).cast("long").alias("total_passengers"),
                F.sum(F.col("passenger_count_observed").cast("long")).alias("orders_with_known_passengers"),
            )
            .select(*REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS)
        )
        df_hourly.write.mode("overwrite").option("compression", "snappy").parquet(f"{gold_root}/hourly_demand")

        # 4b. Gold Delta Lake tables (ACID MERGE on daily_corporate_argo + OPTIMIZE + VACUUM)
        gold_delta_paths: list[str] = []
        gold_delta_root = f"{gold_root}/delta"
        daily_delta_path = f"{gold_delta_root}/daily_corporate_argo"
        if DeltaTable.isDeltaTable(spark_sess, daily_delta_path):
            dt_daily = DeltaTable.forPath(spark_sess, daily_delta_path)
            (
                dt_daily.alias("t")
                .merge(df_daily.alias("s"), "t.pickup_date = s.pickup_date AND t.vendorid = s.vendorid")
                .whenMatchedUpdateAll()
                .whenNotMatchedInsertAll()
                .execute()
            )
            dt_daily.optimize().executeCompaction()
            dt_daily.vacuum(168)
        else:
            (
                df_daily.coalesce(1)
                .write.format("delta")
                .mode("overwrite")
                .option("overwriteSchema", "true")
                .save(daily_delta_path)
            )
            DeltaTable.forPath(spark_sess, daily_delta_path).optimize().executeCompaction()
        gold_delta_paths.append(daily_delta_path)

        for tbl_name, df_tbl in (("od_route_summary", df_od), ("hourly_demand", df_hourly)):
            tbl_delta_path = f"{gold_delta_root}/{tbl_name}"
            (
                df_tbl.coalesce(1)
                .write.format("delta")
                .mode("overwrite")
                .option("overwriteSchema", "true")
                .save(tbl_delta_path)
            )
            dt_tbl = DeltaTable.forPath(spark_sess, tbl_delta_path)
            dt_tbl.optimize().executeCompaction()
            dt_tbl.vacuum(168)
            gold_delta_paths.append(tbl_delta_path)

        # 5. Gold Format Benchmark (skip 68GB temp CSV rewrite when benchmark output already exists)
        bench_done = _path_exists(spark_sess, f"{gold_root}/spark_format_benchmark/parquet/_SUCCESS")
        if run_benchmark is True or (run_benchmark is None and not bench_done):
            run_spark_format_benchmark(spark_sess, silver_root=silver_root, gold_root=gold_root)

        # 6. Gold Quality Gate & Silver Reconciliation
        silver_totals = df_silver.agg(
            F.count("source_record_key").alias("orders"),
            F.sum(obs_rev).alias("rev"),
        ).collect()[0]
        gold_totals = spark_sess.read.parquet(daily_path).agg(
            F.sum("trip_orders").alias("orders"),
            F.sum("total_revenue_usd").alias("rev"),
        ).collect()[0]

        s_orders = int(silver_totals["orders"] or 0)
        g_orders = int(gold_totals["orders"] or 0)
        s_rev = float(silver_totals["rev"] or 0.0)
        g_rev = float(gold_totals["rev"] or 0.0)
        if s_orders != g_orders:
            raise RuntimeError(f"Gold reconciliation failed for trip_orders: Silver={s_orders}, Gold={g_orders}")
        if abs(s_rev - g_rev) > 1.0:
            raise RuntimeError(f"Gold reconciliation failed for revenue: Silver={s_rev:.2f}, Gold={g_rev:.2f}")

        if df_od_base is not None:
            df_od_base.unpersist()
        if df_silver is not None:
            df_silver.unpersist()

        gold_manifest = {
            "run_id": str(run_id),
            "gold_status": "Succeeded",
            "gold_source_paths": [silver_pq_path],
            "gold_delta_paths": gold_delta_paths,
            "reconciled_orders": g_orders,
            "reconciled_revenue_usd": round(g_rev, 2),
            "ml_timeseries_input_uri": ml_input_dir,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_text(spark_sess, f"{gold_root}/gold_manifest.json", gold_manifest)
        return gold_manifest
    finally:
        if df_od_base is not None:
            df_od_base.unpersist()
        if df_silver is not None:
            df_silver.unpersist()
        if stop_session and spark is None:
            spark_sess.stop()
