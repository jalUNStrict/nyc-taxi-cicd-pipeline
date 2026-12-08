import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

# Ensure runtime directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Socrata NYC Open Data & Official TLC CloudFront Parquet Endpoints
TRIPS_ENDPOINT_DEFAULT = "https://data.cityofnewyork.us/resource/4b4i-vvec.csv"
TRIPS_ENDPOINT_2024 = "https://data.cityofnewyork.us/resource/rwwi-khbc.csv"
ZONES_ENDPOINT = "https://data.cityofnewyork.us/resource/8meu-9t5y.json?$limit=300"
TLC_PARQUET_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
TLC_ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

# Business Timezone, Corporate Vendor & Taxi Type Mapping
BUSINESS_TIMEZONE = "America/New_York"
ALLOWED_VENDOR_IDS = (1, 2)
VENDOR_NAMES = {
    1: "Creative Mobile Technologies (CMT)",
    2: "VeriFone Inc. (Curb)",
}
TAXI_TYPES = ("yellow", "green")
TAXI_TYPE_NAMES = {
    "yellow": "Yellow Taxi",
    "green": "Green Taxi",
}
TAXI_TYPE_SEGMENT_IDS = {
    "yellow": 1,
    "green": 2,
}
SEGMENT_NAMES = {
    1: "Yellow Taxi",
    2: "Green Taxi",
}
GREEN_TAXI_RAW_SUBDIR = "tlc_green_trips"
MILES_TO_KM = 1.60934
EARTH_RADIUS_MILES = 3958.8
AIRPORT_ZONE_IDS = (1, 132, 138)

# Ingestion & Volume Gate Settings
BATCH_LIMIT = 25000
DEFAULT_INGEST_YEAR = 2024
MULTI_YEAR_DEFAULT_START = "2022-01"
MULTI_YEAR_BASELINE_END = "2025-12"
MULTI_YEAR_REPLAY_END = "2026-10"
MIN_BRONZE_SOURCE_ROWS = 100000
MIN_SILVER_VALID_ROWS = 100000
REQUEST_TIMEOUT_SECONDS = 90
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5

# 19 Required Columns in Bronze Layer (Raw TLC Trip Schema Contract)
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

# Column aliases mapped to canonical lowercase TLC names
RAW_COLUMN_ALIASES = {
    "vendor_id": "vendorid",
    "pu_location_id": "pulocationid",
    "do_location_id": "dolocationid",
    "pickup_datetime": "tpep_pickup_datetime",
    "dropoff_datetime": "tpep_dropoff_datetime",
    "lpep_pickup_datetime": "tpep_pickup_datetime",
    "lpep_dropoff_datetime": "tpep_dropoff_datetime",
}

# Silver Enriched Columns (Canonical Forecasting & Analytics Contract)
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

# Gold Contracts (Derived Strictly From Validated Silver)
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

REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS = [
    "forecast_date",
    "vendorid",
    "vendor_name",
    "metric_name",
    "record_type",
    "actual_value",
    "predicted_value",
    "lower_bound",
    "upper_bound",
    "model_mae",
    "model_rmse",
    "model_wape",
]

REQUIRED_GOLD_RETRAINING_HISTORY_COLUMNS = [
    "model_family",
    "model_version",
    "registry_version",
    "run_id",
    "training_type",
    "retraining_number",
    "trigger_event",
    "trained_at_utc",
    "data_signature",
    "data_watermark",
    "train_start",
    "train_end",
    "val_start",
    "val_end",
    "test_start",
    "test_end",
    "mae",
    "rmse",
    "wape",
    "baseline_mae",
    "promotion_status",
    "previous_version",
    "training_action",
]

REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS = [
    "model_version",
    "run_id",
    "vendorid",
    "metric_name",
    "mae",
    "rmse",
    "wape",
    "baseline_mae",
    "beats_baseline",
    "residual_histogram_json",
]

# Forecasting Target Definitions
FORECAST_TARGETS = [
    ("daily_income_usd", "total_revenue_usd"),
    ("daily_trip_orders", "trip_orders"),
    ("daily_passengers", "total_passengers"),
    ("daily_km", "total_km"),
]
DEFAULT_FORECAST_HORIZON_DAYS = 14
SUPPORTED_FORECAST_HORIZONS = (7, 14, 30)

# Metric-Specific Silver Quality Bounds (used for flags/quarantine, not universal drops)
MIN_DURATION_MINUTES = 1.0
MAX_DURATION_MINUTES = 1440.0
MAX_TRIP_DISTANCE_MILES = 500.0
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6

# Spatial Boundary of NYC (advisory check for zone centroids)
NYC_MIN_LAT = 40.4
NYC_MAX_LAT = 41.0
NYC_MIN_LON = -74.4
NYC_MAX_LON = -73.6

# Bulk Data Access Governance (optional protected export, max 12h TTL)
BULK_ACCESS_TTL_SECONDS = 12 * 3600

# ADLS Gen2 / Snapshot / Replay Cursor Contracts
AZURE_STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT", "nyctaxil0224")
AZURE_STORAGE_CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
AZURE_CLIENT_ID = os.getenv("AZURE_CLIENT_ID", "")
AZURE_TENANT_ID = os.getenv("AZURE_TENANT_ID", "")
AZURE_SUBSCRIPTION_ID = os.getenv("AZURE_SUBSCRIPTION_ID", "")

PUBLISHED_SNAPSHOT_ROOT = "gold/published"
PUBLISHED_LATEST_POINTER_BLOB = "gold/published/latest.json"
REPLAY_CURSOR_BLOB = "raw/cursors/historical_replay_cursor.json"
