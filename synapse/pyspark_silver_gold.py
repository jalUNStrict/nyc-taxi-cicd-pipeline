"""
Azure Synapse Spark 3.5 (Delta Lake 3.2) Pipeline: Bronze -> Silver -> Gold.

Jalankan script ini di Apache Spark Pool `sparknyctaxi` pada Synapse Workspace `syn-nyctaxi-ea`
untuk data 1 tahun penuh (`year=2024/month=01..12`) pada container `nyc-taxi-data`.

Outputs di ADLS Gen2 (`nyctaxil0224`):
- Silver Parquet : silver/parquet/trips_enriched/
- Silver ORC     : silver/orc/trips_enriched/
- Silver Delta   : silver/delta/trips_enriched/ (idempotent via MERGE INTO)
- Gold ML        : gold/ml_features/ (bebas data leakage)
- Gold Summary   : gold/zone_summary/ (Parquet & CSV)
- Gold Analytics : gold/daily_corporate_argo/, gold/od_route_summary/, gold/hourly_demand/
- Gold Benchmark : gold/spark_format_benchmark/ (kompresi & latensi Spark 4 format)
"""

from __future__ import annotations

import json
import time

import numpy as np
from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

# ==============================================================================
# 1. Konfigurasi Storage & Kontrak Skema (Sinkron dengan src/config.py)
# ==============================================================================
STORAGE_ACCOUNT = "nyctaxil0224"
CONTAINER = "nyc-taxi-data"
BASE_URI = f"abfss://{CONTAINER}@{STORAGE_ACCOUNT}.dfs.core.windows.net"

BRONZE_TRIPS_PATH = f"{BASE_URI}/raw/trips/year=*/month=*/trips_raw.parquet"
BRONZE_BENCHMARK_CSV_PATH = f"{BASE_URI}/raw/trips_benchmark_csv/trips_sample.csv"
BRONZE_ZONES_PATH = f"{BASE_URI}/raw/zones/zones_raw.json"
BRONZE_AGG_DAILY_PATH = f"{BASE_URI}/raw/population_aggregates/daily_corporate_raw.parquet"
BRONZE_AGG_OD_PATH = f"{BASE_URI}/raw/population_aggregates/od_route_raw.parquet"
BRONZE_AGG_HOURLY_PATH = f"{BASE_URI}/raw/population_aggregates/hourly_demand_raw.parquet"

SILVER_PARQUET_PATH = f"{BASE_URI}/silver/parquet/trips_enriched"
SILVER_ORC_PATH = f"{BASE_URI}/silver/orc/trips_enriched"
SILVER_DELTA_PATH = f"{BASE_URI}/silver/delta/trips_enriched"

GOLD_ML_FEATURES_PATH = f"{BASE_URI}/gold/ml_features"
GOLD_ZONE_SUMMARY_PATH = f"{BASE_URI}/gold/zone_summary"
GOLD_DAILY_ARGO_PATH = f"{BASE_URI}/gold/daily_corporate_argo"
GOLD_OD_ROUTE_PATH = f"{BASE_URI}/gold/od_route_summary"
GOLD_HOURLY_DEMAND_PATH = f"{BASE_URI}/gold/hourly_demand"
GOLD_BENCHMARK_PATH = f"{BASE_URI}/gold/spark_format_benchmark"

EARTH_RADIUS_MILES = 3958.8
MILES_TO_KM = 1.60934
MIN_FARE = 2.5
MIN_TOTAL = 2.5
MIN_DURATION_MINUTES = 1.0
MAX_TRIP_DISTANCE_MILES = 500.0
MAX_DURATION_MINUTES = 1440.0
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6
AIRPORT_IDS = [1, 132, 138]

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

REQUIRED_SILVER_COLUMNS = REQUIRED_RAW_TRIP_COLUMNS + [
    "trip_duration_minutes",
    "pu_zone",
    "pu_borough",
    "pu_centroid_lat",
    "pu_centroid_lon",
    "do_zone",
    "do_borough",
    "do_centroid_lat",
    "do_centroid_lon",
    "pickup_date",
    "pickup_hour",
    "day_of_week",
    "is_rush_hour",
    "is_weekend",
    "is_airport_trip",
    "is_jfk_trip",
    "is_lga_trip",
    "is_ewr_trip",
    "avg_speed_mph",
    "tip_percentage",
    "haversine_distance_miles",
    "distance_ratio",
]

POST_TRIP_LEAKAGE_COLUMNS = [
    "total_amount",
    "tip_amount",
    "tolls_amount",
    "tip_percentage",
    "fare_deviation",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "airport_fee",
    "payment_type",
    "ratecodeid",
]

# Fitur input X Set C (21 fitur murni rute, spasial, bandara, waktu; bebas kebocoran pasca-trip)
ML_FEATURE_COLUMNS = [
    "vendorid",
    "passenger_count",
    "trip_distance",
    "pulocationid",
    "dolocationid",
    "trip_duration_minutes",
    "pu_centroid_lat",
    "pu_centroid_lon",
    "do_centroid_lat",
    "do_centroid_lon",
    "pickup_hour",
    "day_of_week",
    "is_rush_hour",
    "is_weekend",
    "is_airport_trip",
    "is_jfk_trip",
    "is_lga_trip",
    "is_ewr_trip",
    "avg_speed_mph",
    "haversine_distance_miles",
    "distance_ratio",
]

REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS = [
    "pulocationid",
    "pu_zone",
    "pu_borough",
    "trip_count",
    "total_passengers",
    "avg_trip_distance",
    "avg_duration_minutes",
    "avg_fare_amount",
    "avg_tip_amount",
    "total_revenue",
]

REQUIRED_GOLD_OD_ROUTE_COLUMNS = [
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


def create_spark_session(app_name: str = "NYCTaxi-Silver-Gold-Pipeline") -> SparkSession:
    """Inisialisasi atau ambil SparkSession dengan AQE dan dukungan Delta Lake."""
    existing = globals().get("spark")
    if isinstance(existing, SparkSession):
        existing.conf.set("spark.sql.adaptive.enabled", "true")
        return existing

    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .getOrCreate()
    )
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    return spark


def _extract_coordinates(geom_dict) -> list[tuple[float, float]]:
    coords: list[tuple[float, float]] = []
    if not geom_dict or not isinstance(geom_dict, dict):
        return coords

    def _traverse(item):
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], (int, float)):
            coords.append((float(item[0]), float(item[1])))
        elif isinstance(item, list):
            for sub in item:
                _traverse(sub)

    _traverse(geom_dict.get("coordinates", []))
    return coords


def build_zones_lookup(spark: SparkSession, zones_path: str = BRONZE_ZONES_PATH) -> DataFrame:
    """
    Baca zones_raw.json (multiline array), deduplikasi berdasarkan shape_area terbesar,
    dan ekstrak bounding-mean centroid poligon tiap zona.
    """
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

        geom = norm.get("the_geom")
        if isinstance(geom, str):
            try:
                geom = json.loads(geom)
            except Exception:
                geom = None

        coords = _extract_coordinates(geom)
        if coords:
            cent_lon = round(float(np.mean([c[0] for c in coords])), 6)
            cent_lat = round(float(np.mean([c[1] for c in coords])), 6)
        else:
            cent_lon = None
            cent_lat = None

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

    # Deduplikasi: simpan entri dengan shape_area terbesar untuk setiap locationid
    best_by_id = {}
    for item in sorted(normalized, key=lambda x: x[5], reverse=True):
        loc_id = item[0]
        if loc_id not in best_by_id:
            best_by_id[loc_id] = item[:5]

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


def clean_and_enrich_trips(df_raw: DataFrame, df_zones: DataFrame) -> DataFrame:
    """Terapkan Bronze Data Contract, Broadcast Join zona, fitur temporal, dan Haversine."""
    df = df_raw.toDF(*[c.lower().strip() for c in df_raw.columns])

    missing_bronze = [c for c in REQUIRED_RAW_TRIP_COLUMNS if c not in df.columns]
    if missing_bronze:
        raise ValueError(f"Bronze schema violation: missing columns {missing_bronze}")

    # Ekstrak nomor batch/bulan (1..12) dari jalur file sumber untuk pelacakan siklus RQ2
    df = df.withColumn("source_file", F.input_file_name()).withColumn(
        "batch_wave",
        F.coalesce(
            F.nullif(F.regexp_extract(F.col("source_file"), r"month=(\d+)", 1), F.lit("")).cast("int"),
            F.nullif(F.regexp_extract(F.col("source_file"), r"batch=(\d+)", 1), F.lit("")).cast("int"),
            F.lit(1),
        ),
    )

    numeric_float_cols = [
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
    for col_name in numeric_float_cols:
        df = df.withColumn(col_name, F.col(col_name).cast("double"))

    df = (
        df.withColumn("vendorid", F.col("vendorid").cast("int"))
        .withColumn("pulocationid", F.col("pulocationid").cast("int"))
        .withColumn("dolocationid", F.col("dolocationid").cast("int"))
        .withColumn("tpep_pickup_datetime", F.to_timestamp(F.col("tpep_pickup_datetime")))
        .withColumn("tpep_dropoff_datetime", F.to_timestamp(F.col("tpep_dropoff_datetime")))
    )

    df = df.withColumn(
        "trip_duration_minutes",
        (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60.0,
    )

    # Filter Data Contract Ketat (termasuk passenger 1..6 & durasi >= 1 menit)
    df = df.filter(
        F.col("tpep_pickup_datetime").isNotNull()
        & F.col("tpep_dropoff_datetime").isNotNull()
        & (F.col("fare_amount") >= MIN_FARE)
        & (F.col("total_amount") >= MIN_TOTAL)
        & (F.col("trip_distance") > 0.0)
        & (F.col("trip_distance") <= MAX_TRIP_DISTANCE_MILES)
        & (F.col("trip_duration_minutes") >= MIN_DURATION_MINUTES)
        & (F.col("trip_duration_minutes") <= MAX_DURATION_MINUTES)
        & F.col("passenger_count").isNotNull()
        & (F.col("passenger_count") >= MIN_PASSENGERS)
        & (F.col("passenger_count") <= MAX_PASSENGERS)
        & F.col("pulocationid").between(1, 265)
        & F.col("dolocationid").between(1, 265)
    )

    # Broadcast Join Pickup & Dropoff Zones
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

    # Fitur temporal & indikator bandara Set C (day_of_week diselaraskan dengan pandas: 0=Senin .. 6=Minggu)
    df = (
        df.withColumn("pickup_date", F.to_date("tpep_pickup_datetime").cast("string"))
        .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
        .withColumn("day_of_week", F.pmod(F.dayofweek("tpep_pickup_datetime") + F.lit(5), F.lit(7)))
        .withColumn(
            "is_rush_hour",
            F.when(
                (F.col("day_of_week") < 5)
                & (
                    ((F.col("pickup_hour") >= 7) & (F.col("pickup_hour") < 10))
                    | ((F.col("pickup_hour") >= 16) & (F.col("pickup_hour") < 20))
                ),
                1,
            ).otherwise(0),
        )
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
            F.when(F.col("pulocationid").isin(AIRPORT_IDS) | F.col("dolocationid").isin(AIRPORT_IDS), 1).otherwise(0),
        )
    )

    # Kecepatan & persentase tip (dibatasi agar stabil terhadap outlier)
    clipped_duration = F.greatest(F.least(F.col("trip_duration_minutes"), F.lit(MAX_DURATION_MINUTES)), F.lit(0.1))
    df = df.withColumn("trip_duration_minutes", clipped_duration).withColumn(
        "avg_speed_mph",
        F.greatest(F.least((F.col("trip_distance") / clipped_duration) * 60.0, F.lit(120.0)), F.lit(0.0)),
    )

    fare_denom = F.when(F.col("fare_amount") > 0.0, F.col("fare_amount")).otherwise(1.0)
    df = df.withColumn(
        "tip_percentage",
        F.greatest(F.least((F.col("tip_amount") / fare_denom) * 100.0, F.lit(100.0)), F.lit(0.0)),
    )

    # Haversine distance (mil) & Detour ratio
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
        F.round(F.when(has_coords, hav_miles).otherwise(0.0), 4),
    ).withColumn(
        "distance_ratio",
        F.round(F.col("trip_distance") / F.greatest(F.col("haversine_distance_miles"), F.lit(0.5)), 2),
    )

    # Kunci unik deterministik untuk Delta MERGE INTO anti-duplikat
    df = df.withColumn(
        "trip_record_key",
        F.sha2(
            F.concat_ws(
                "|",
                F.coalesce(F.col("vendorid").cast("string"), F.lit("")),
                F.date_format(F.col("tpep_pickup_datetime"), "yyyy-MM-dd'T'HH:mm:ss"),
                F.date_format(F.col("tpep_dropoff_datetime"), "yyyy-MM-dd'T'HH:mm:ss"),
                F.col("pulocationid").cast("string"),
                F.col("dolocationid").cast("string"),
                F.round(F.col("trip_distance"), 3).cast("string"),
                F.round(F.col("fare_amount"), 2).cast("string"),
                F.round(F.col("total_amount"), 2).cast("string"),
            ),
            256,
        ),
    )

    ordered_cols = REQUIRED_SILVER_COLUMNS + ["batch_wave", "trip_record_key"]
    df_silver = df.select(*ordered_cols).dropDuplicates(["trip_record_key"])

    missing_silver = [c for c in REQUIRED_SILVER_COLUMNS if c not in df_silver.columns]
    if missing_silver:
        raise ValueError(f"Silver schema sync violation: missing columns {missing_silver}")

    return df_silver


def write_silver_layers(spark: SparkSession, df_silver: DataFrame) -> None:
    """Tulis tabel Silver ke Parquet (Snappy), ORC (ZLIB), dan Delta Lake (MERGE INTO)."""
    df_silver_cached = df_silver.cache()
    total_rows = df_silver_cached.count()
    print(f"[Silver] Total curated unique rows: {total_rows}")

    # 1. Silver Parquet (Snappy)
    df_silver_cached.coalesce(2).write.mode("overwrite").option("compression", "snappy").parquet(SILVER_PARQUET_PATH)

    # 2. Silver ORC (ZLIB)
    df_silver_cached.coalesce(2).write.mode("overwrite").option("compression", "zlib").orc(SILVER_ORC_PATH)

    # 3. Silver Delta Lake (Idempotent MERGE INTO)
    if DeltaTable.isDeltaTable(spark, SILVER_DELTA_PATH):
        delta_tbl = DeltaTable.forPath(spark, SILVER_DELTA_PATH)
        (
            delta_tbl.alias("target")
            .merge(df_silver_cached.alias("source"), "target.trip_record_key = source.trip_record_key")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        df_silver_cached.coalesce(2).write.format("delta").mode("overwrite").save(SILVER_DELTA_PATH)

    df_silver_cached.unpersist()


def verify_delta_advanced(spark: SparkSession) -> None:
    """Jalankan Delta Lake OPTIMIZE (compaction), audit history, dan Time Travel (versionAsOf=0)."""
    delta_tbl = DeltaTable.forPath(spark, SILVER_DELTA_PATH)
    print("[Delta] Menjalankan OPTIMIZE compaction...")
    delta_tbl.optimize().executeCompaction()

    print("[Delta] Riwayat versi (DESCRIBE HISTORY):")
    delta_tbl.history().select("version", "timestamp", "operation").show(10, truncate=False)

    v0_count = spark.read.format("delta").option("versionAsOf", 0).load(SILVER_DELTA_PATH).count()
    print(f"[Delta Time Travel] Jumlah baris pada versionAsOf=0: {v0_count}")


def _path_exists(spark: SparkSession, uri: str) -> bool:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    return bool(fs.exists(jpath))


def _delete_path_if_exists(spark: SparkSession, uri: str) -> None:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    if fs.exists(jpath):
        fs.delete(jpath, True)


def _spark_haversine_miles(lat1_col, lon1_col, lat2_col, lon2_col):
    phi1 = F.radians(lat1_col)
    phi2 = F.radians(lat2_col)
    d_phi = F.radians(lat2_col - lat1_col)
    d_lam = F.radians(lon2_col - lon1_col)
    hav_a = F.pow(F.sin(d_phi / 2.0), 2) + F.cos(phi1) * F.cos(phi2) * F.pow(F.sin(d_lam / 2.0), 2)
    hav_a_clipped = F.greatest(F.least(hav_a, F.lit(1.0)), F.lit(0.0))
    return F.lit(EARTH_RADIUS_MILES) * (F.lit(2.0) * F.asin(F.sqrt(hav_a_clipped)))


def build_and_write_gold_layers(
    spark: SparkSession,
    df_silver: DataFrame,
    df_zones: DataFrame | None = None,
) -> tuple[DataFrame, DataFrame]:
    """Bentuk Gold ML Features (Set C), Zone Summary, Daily Corporate Argo, OD Route (Rame/Sepi), & Hourly Demand."""
    leaked = set(ML_FEATURE_COLUMNS).intersection(set(POST_TRIP_LEAKAGE_COLUMNS) | {"fare_amount"})
    if leaked:
        raise ValueError(f"Data leakage detected in ML_FEATURE_COLUMNS: {sorted(leaked)}")

    ml_cols = ["trip_record_key", "batch_wave", "tpep_pickup_datetime"] + ML_FEATURE_COLUMNS + ["fare_amount"]
    df_ml = df_silver.select(*ml_cols).dropna(subset=ML_FEATURE_COLUMNS + ["fare_amount"])
    df_ml.coalesce(2).write.mode("overwrite").option("compression", "snappy").parquet(GOLD_ML_FEATURES_PATH)

    df_zone_summary = (
        df_silver.groupBy("pulocationid", "pu_zone", "pu_borough")
        .agg(
            F.count("vendorid").alias("trip_count"),
            F.sum("passenger_count").alias("total_passengers"),
            F.avg("trip_distance").alias("avg_trip_distance"),
            F.avg("trip_duration_minutes").alias("avg_duration_minutes"),
            F.avg("fare_amount").alias("avg_fare_amount"),
            F.avg("tip_amount").alias("avg_tip_amount"),
            F.sum("total_amount").alias("total_revenue"),
        )
        .orderBy(F.col("total_revenue").desc())
    )
    df_zone_summary.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(
        f"{GOLD_ZONE_SUMMARY_PATH}/parquet"
    )
    df_zone_summary.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{GOLD_ZONE_SUMMARY_PATH}/csv")

    has_pop_aggs = (
        _path_exists(spark, BRONZE_AGG_DAILY_PATH)
        and _path_exists(spark, BRONZE_AGG_OD_PATH)
        and _path_exists(spark, BRONZE_AGG_HOURLY_PATH)
    )

    if has_pop_aggs:
        zones_resolved = df_zones if df_zones is not None else build_zones_lookup(spark, BRONZE_ZONES_PATH)
        pu_ref = F.broadcast(
            zones_resolved.select(
                F.col("locationid").alias("pulocationid"),
                F.col("zone").alias("pu_zone"),
                F.col("borough").alias("pu_borough"),
                F.col("centroid_lat").alias("pu_lat"),
                F.col("centroid_lon").alias("pu_lon"),
            )
        )
        do_ref = F.broadcast(
            zones_resolved.select(
                F.col("locationid").alias("dolocationid"),
                F.col("zone").alias("do_zone"),
                F.col("borough").alias("do_borough"),
                F.col("centroid_lat").alias("do_lat"),
                F.col("centroid_lon").alias("do_lon"),
            )
        )

        df_daily_raw = spark.read.parquet(BRONZE_AGG_DAILY_PATH)
        df_daily_grouped = (
            df_daily_raw.groupBy("pickup_date", "vendorid")
            .agg(
                F.sum("trip_orders").cast("long").alias("trip_orders"),
                F.sum("total_passengers").cast("long").alias("total_passengers"),
                F.round(F.sum("total_distance_miles"), 2).alias("total_distance_miles"),
                F.round(F.sum("total_km"), 2).alias("total_km"),
                F.round(F.sum("total_fare_usd"), 2).alias("total_fare_usd"),
                F.round(F.sum("total_revenue_usd"), 2).alias("total_revenue_usd"),
            )
            .withColumn("day_of_week", F.pmod(F.dayofweek(F.to_date("pickup_date")) + F.lit(5), F.lit(7)))
            .withColumn("is_weekend", F.when(F.col("day_of_week") >= 5, 1).otherwise(0))
        )

        df_od_raw = spark.read.parquet(BRONZE_AGG_OD_PATH)
        df_od_grouped = (
            df_od_raw.groupBy("pulocationid", "dolocationid")
            .agg(
                F.sum("trip_count").cast("long").alias("trip_count"),
                F.sum("total_passengers").cast("long").alias("total_passengers"),
                F.sum("sum_distance_miles").alias("sum_dist"),
                F.sum("sum_duration_minutes").alias("sum_dur"),
                F.sum("sum_fare_usd").alias("sum_fare"),
                F.round(F.sum("total_revenue_usd"), 2).alias("total_revenue_usd"),
            )
            .join(pu_ref, on="pulocationid", how="left")
            .join(do_ref, on="dolocationid", how="left")
            .fillna({"pu_zone": "Unknown", "pu_borough": "Unknown", "do_zone": "Unknown", "do_borough": "Unknown"})
        )
        cnt_safe = F.greatest(F.col("trip_count").cast("double"), F.lit(1.0))
        has_geo = (
            F.col("pu_lat").isNotNull()
            & F.col("pu_lon").isNotNull()
            & F.col("do_lat").isNotNull()
            & F.col("do_lon").isNotNull()
        )
        df_od_base = (
            df_od_grouped.withColumn("avg_trip_distance_miles", F.round(F.col("sum_dist") / cnt_safe, 3))
            .withColumn("avg_trip_km", F.round((F.col("sum_dist") / cnt_safe) * F.lit(MILES_TO_KM), 3))
            .withColumn(
                "avg_haversine_miles",
                F.round(
                    F.when(has_geo, _spark_haversine_miles(F.col("pu_lat"), F.col("pu_lon"), F.col("do_lat"), F.col("do_lon"))).otherwise(0.0),  # noqa: E501
                    3,
                ),
            )
            .withColumn("avg_duration_minutes", F.round(F.col("sum_dur") / cnt_safe, 2))
            .withColumn("avg_fare_usd", F.round(F.col("sum_fare") / cnt_safe, 2))
        )

        df_hourly_raw = spark.read.parquet(BRONZE_AGG_HOURLY_PATH)
        df_hourly = (
            df_hourly_raw.groupBy("pulocationid", "pickup_hour", "is_weekend")
            .agg(
                F.sum("trip_orders").cast("long").alias("trip_orders"),
                F.sum("total_passengers").cast("long").alias("total_passengers"),
            )
            .join(pu_ref.select("pulocationid", "pu_zone", "pu_borough"), on="pulocationid", how="left")
            .fillna({"pu_zone": "Unknown", "pu_borough": "Unknown"})
            .withColumn("avg_passengers_per_trip", F.round(F.col("total_passengers") / F.greatest(F.col("trip_orders"), F.lit(1)), 3))  # noqa: E501
            .orderBy(F.col("trip_orders").desc())
        )
    else:
        df_daily_grouped = (
            df_silver.groupBy("pickup_date", "vendorid", "day_of_week", "is_weekend")
            .agg(
                F.count("trip_record_key").alias("trip_orders"),
                F.sum("passenger_count").cast("long").alias("total_passengers"),
                F.round(F.sum("trip_distance"), 2).alias("total_distance_miles"),
                F.round(F.sum("trip_distance") * F.lit(MILES_TO_KM), 2).alias("total_km"),
                F.round(F.sum("fare_amount"), 2).alias("total_fare_usd"),
                F.round(F.sum("total_amount"), 2).alias("total_revenue_usd"),
            )
        )
        df_od_base = (
            df_silver.groupBy("pulocationid", "pu_zone", "pu_borough", "dolocationid", "do_zone", "do_borough")
            .agg(
                F.count("trip_record_key").alias("trip_count"),
                F.sum("passenger_count").cast("long").alias("total_passengers"),
                F.round(F.avg("trip_distance"), 3).alias("avg_trip_distance_miles"),
                F.round(F.avg("trip_distance") * F.lit(MILES_TO_KM), 3).alias("avg_trip_km"),
                F.round(F.avg("haversine_distance_miles"), 3).alias("avg_haversine_miles"),
                F.round(F.avg("trip_duration_minutes"), 2).alias("avg_duration_minutes"),
                F.round(F.avg("fare_amount"), 2).alias("avg_fare_usd"),
                F.round(F.sum("total_amount"), 2).alias("total_revenue_usd"),
            )
        )
        df_hourly = (
            df_silver.groupBy("pulocationid", "pu_zone", "pu_borough", "pickup_hour", "is_weekend")
            .agg(
                F.count("trip_record_key").alias("trip_orders"),
                F.sum("passenger_count").cast("long").alias("total_passengers"),
            )
            .withColumn("avg_passengers_per_trip", F.round(F.col("total_passengers") / F.greatest(F.col("trip_orders"), F.lit(1)), 3))  # noqa: E501
            .orderBy(F.col("trip_orders").desc())
        )

    df_daily_argo = (
        df_daily_grouped.withColumn(
            "vendor_name",
            F.when(F.col("vendorid") == 1, F.lit("Creative Mobile Technologies (CMT)")).otherwise(
                F.lit("VeriFone Inc. (Curb)")
            ),
        )
        .withColumn("avg_passengers_per_trip", F.round(F.col("total_passengers") / F.greatest(F.col("trip_orders"), F.lit(1)), 3))  # noqa: E501
        .withColumn("avg_revenue_per_trip", F.round(F.col("total_revenue_usd") / F.greatest(F.col("trip_orders"), F.lit(1)), 2))  # noqa: E501
        .withColumn("avg_km_per_trip", F.round(F.col("total_km") / F.greatest(F.col("trip_orders"), F.lit(1)), 3))
        .orderBy("pickup_date", "vendorid")
    )
    df_daily_argo.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(GOLD_DAILY_ARGO_PATH)

    # Klasifikasi Rame / Sedang / Sepi via kuantil (konsisten dengan src/transform.py)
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
    df_od.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(GOLD_OD_ROUTE_PATH)
    df_hourly.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(GOLD_HOURLY_DEMAND_PATH)
    return df_ml, df_zone_summary


def _path_size_mb(spark: SparkSession, uri: str) -> float:
    jvm = spark._jvm
    conf = spark._jsc.hadoopConfiguration()
    jpath = jvm.org.apache.hadoop.fs.Path(uri)
    fs = jpath.getFileSystem(conf)
    if not fs.exists(jpath):
        return 0.0
    total_bytes = fs.getContentSummary(jpath).getLength()
    return round(total_bytes / (1024.0 * 1024.0), 4)


def run_spark_format_benchmark(spark: SparkSession) -> DataFrame:
    """
    Benchmark ukuran penyimpanan & latensi Spark across Silver CSV Baseline, Parquet, ORC, dan Delta Lake
    pada baris dan kolom Silver yang identik (apple-to-apple RQ1).
    """
    tmp_csv_uri = f"{BASE_URI}/_tmp_benchmark_silver_csv"
    try:
        spark.read.format("delta").load(SILVER_DELTA_PATH).coalesce(2).write.mode("overwrite").option(
            "header", "true"
        ).csv(tmp_csv_uri)
        csv_total_mb = _path_size_mb(spark, tmp_csv_uri)

        formats = [
            ("Silver CSV (Baseline)", "csv", tmp_csv_uri, csv_total_mb),
            ("Silver Parquet (Snappy)", "parquet", SILVER_PARQUET_PATH, _path_size_mb(spark, SILVER_PARQUET_PATH)),
            ("Silver ORC (ZLIB)", "orc", SILVER_ORC_PATH, _path_size_mb(spark, SILVER_ORC_PATH)),
            ("Silver Delta Lake", "delta", SILVER_DELTA_PATH, _path_size_mb(spark, SILVER_DELTA_PATH)),
        ]

        results = []
        for label, fmt, path, size_mb in formats:
            spark.catalog.clearCache()
            t0 = time.perf_counter()
            if fmt == "csv":
                df_fmt = (
                    spark.read.option("header", "true")
                    .csv(path)
                    .withColumn("trip_distance", F.col("trip_distance").cast("double"))
                    .withColumn("fare_amount", F.col("fare_amount").cast("double"))
                    .withColumn("total_amount", F.col("total_amount").cast("double"))
                    .withColumn("pulocationid", F.col("pulocationid").cast("int"))
                )
            else:
                df_fmt = spark.read.format(fmt).load(path)

            df_fmt.createOrReplaceTempView("bench_trips")
            _ = spark.sql(
                "SELECT pulocationid, COUNT(*) AS n, AVG(fare_amount) AS avg_fare, "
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
        bench_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{GOLD_BENCHMARK_PATH}/csv")
        bench_df.coalesce(1).write.mode("overwrite").parquet(f"{GOLD_BENCHMARK_PATH}/parquet")
        bench_df.show(truncate=False)
        return bench_df
    finally:
        _delete_path_if_exists(spark, tmp_csv_uri)


def run_all(stop_session: bool = True) -> None:
    spark = create_spark_session()
    try:
        df_raw_trips = spark.read.parquet(BRONZE_TRIPS_PATH)
        df_zones = build_zones_lookup(spark, BRONZE_ZONES_PATH)

        df_silver = clean_and_enrich_trips(df_raw_trips, df_zones)
        write_silver_layers(spark, df_silver)
        verify_delta_advanced(spark)

        # Baca ulang dari Delta Lake terkurasi untuk membentuk Gold layer yang konsisten (sekuensial)
        df_silver_delta = spark.read.format("delta").load(SILVER_DELTA_PATH)
        build_and_write_gold_layers(spark, df_silver_delta, df_zones)

        run_spark_format_benchmark(spark)
    finally:
        # Penting untuk FinOps: lepaskan session segera setelah job selesai
        if stop_session:
            spark.stop()


if __name__ == "__main__":
    run_all()
