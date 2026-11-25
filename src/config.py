import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"

# Ensure runtime directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR, MODELS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Socrata NYC Open Data Endpoints
TRIPS_ENDPOINT_DEFAULT = "https://data.cityofnewyork.us/resource/4b4i-vvec.csv"
TRIPS_ENDPOINT_2024 = "https://data.cityofnewyork.us/resource/rwwi-khbc.csv"
ZONES_ENDPOINT = "https://data.cityofnewyork.us/resource/8meu-9t5y.json?$limit=300"

# Batching & Pagination Settings
BATCH_LIMIT = 25000
MAX_WAVES = 6  # 6 waves * 25k = 150,000 rows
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

# Validation Thresholds
MIN_FARE = 0.0
MIN_TOTAL = 0.0
MAX_TRIP_DISTANCE_MILES = 500.0
MAX_DURATION_MINUTES = 1440.0  # 24 hours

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
AZURE_STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT", "stnyctaxicicd01")
AZURE_STORAGE_CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "nyc-taxi-data")
AZURE_CLIENT_ID = os.getenv("AZURE_CLIENT_ID", "")
AZURE_TENANT_ID = os.getenv("AZURE_TENANT_ID", "")
AZURE_SUBSCRIPTION_ID = os.getenv("AZURE_SUBSCRIPTION_ID", "")
