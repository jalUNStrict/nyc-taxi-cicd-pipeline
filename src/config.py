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

# Corporate Argo (VendorID) Mapping
VENDOR_NAMES = {
    1: "Creative Mobile Technologies (CMT)",
    2: "VeriFone Inc. (Curb)",
}
MILES_TO_KM = 1.60934

# Batching & 1-Year Full Dataset Settings
BATCH_LIMIT = 25000
MAX_WAVES = 6
DEFAULT_INGEST_YEAR = 2024
DEFAULT_SAMPLE_PER_MONTH = 15000  # 12 months * 15,000 = 180,000 curated sample rows (>100,000 min)
MIN_CURATED_ROWS = 100000
REQUEST_TIMEOUT_SECONDS = 90
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5

# 19 Required Columns in Bronze Layer (Schema Contract)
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

# Silver Layer Enriched Columns (Schema Sync Contract for Synapse SQL & Downstream ML)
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

# Post-trip / Target Leakage & Receipt Surcharge Columns Excluded from ML Input X (Set C)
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

# Allowed ML Input Features - Set C (Pure Route, Spatial, Airport Indicators & Time; Zero Leakage)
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

# Gold Layer Zone Summary Columns (Contract for Power BI & Reporting)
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

REQUIRED_GOLD_DAILY_ARGO_COLUMNS = [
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

REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS = [
    "pulocationid",
    "pu_zone",
    "pu_borough",
    "pickup_hour",
    "is_weekend",
    "trip_orders",
    "total_passengers",
    "avg_passengers_per_trip",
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
    "model_mape",
]

# Validation Thresholds (Strict Silver Quality)
MIN_FARE = 2.5
MIN_TOTAL = 2.5
MIN_DURATION_MINUTES = 1.0
MAX_TRIP_DISTANCE_MILES = 500.0
MAX_DURATION_MINUTES = 1440.0  # 24 hours
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6

# Bulk Data Access Governance (Max 12h TTL after registration)
BULK_ACCESS_TTL_SECONDS = 12 * 3600

# Spatial Boundary of NYC
NYC_MIN_LAT = 40.4
NYC_MAX_LAT = 41.0
NYC_MIN_LON = -74.4
NYC_MAX_LON = -73.6
EARTH_RADIUS_MILES = 3958.8

# Anomaly Detection Rules (Without GPS)
OVERCHARGE_MIN_DIFF_USD = 5.0
OVERCHARGE_PCT_THRESHOLD = 25.0
OVERCHARGE_Z_SCORE_THRESHOLD = 2.5
DETOUR_RATIO_THRESHOLD = 2.0
MIN_HAVERSINE_FOR_DETOUR = 0.5

# Azure Storage Configuration (from Repo Variables / Environment)
AZURE_STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT", "nyctaxil0224")
AZURE_STORAGE_CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
AZURE_CLIENT_ID = os.getenv("AZURE_CLIENT_ID", "")
AZURE_TENANT_ID = os.getenv("AZURE_TENANT_ID", "")
AZURE_SUBSCRIPTION_ID = os.getenv("AZURE_SUBSCRIPTION_ID", "")
