# NYC Taxi Cloud Data Lakehouse, MLOps & Serverless Inference (CI/CD)

Pipeline end-to-end berbasis **Microsoft Azure** dan **GitHub Actions** untuk ingesti data terbuka NYC Yellow Taxi (~150.000 baris), kurasi Lakehouse Medallion (`Bronze -> Silver -> Gold`), continuous retraining model prediksi tarif (`XGBoost` vs `MLP`), serta *real-time & batch serving* deteksi anomali sinyal ganda (**Overcharge** + **Detour**).

---

## Arsitektur Sistem

1. **Ingestion & CI/CD (`src/`, `.github/workflows/ci-cd-demo.yml`)**
   - Mengambil data batch gelombang 1–6 (25.000 baris/gelombang, `$order=:id` anti-duplikasi) dari Socrata NYC Open Data API ke **Azure Data Lake Storage Gen2** (`nyctaxil0224`) dengan autentikasi **OIDC Zero-Secret**.
   - Memvalidasi kontrak skema Bronze/Silver/Gold serta konversi kolumnar (**Parquet** & **ORC**).
2. **Lakehouse Engineering & SQL Benchmark (`synapse/`)**
   - **Synapse Spark 3.5 (`pyspark_silver_gold.ipynb` / `.py`)**: pembersihan spasial-temporal, fitur Haversine antar centroid zona, **Delta Lake 3.2** (`MERGE INTO`, `OPTIMIZE`, Time Travel), serta agregasi Gold (`zone_summary`, `ml_features`, `spark_format_benchmark`).
   - **Synapse Built-in Serverless SQL (`sql_rq1_benchmark.sql`)**: benchmark I/O **CSV vs Parquet vs Delta** (RQ1) dan 6 **Gold Views** untuk **Power BI Desktop (Import Mode)**.
3. **MLOps Continuous Retraining & Batch Scoring (`ml/`)**
   - Unduh Gold Parquet ke cache lokal dengan validasi **ETag / `Last-Modified`** (`ml.download_gold`).
   - **Set C Anti-Leakage** (21 fitur murni rute, spasial, waktu & indikator bandara `is_jfk_trip`/`is_lga_trip`/`is_ewr_trip`) dievaluasi di 5 siklus kronologis (`v1.0`–`v1.4`) pada 142.627 baris terkurasi (`XGBoost v1.4` Champion: Test `RMSE = 4.1802`, `R² = 0.9608`, `MAPE = 6.33%`).
   - **Segmented Z-Score** (`non_airport`, `airport`, `long_trip`) mencegah *false alarm* tarif tetap bandara dan menghasilkan `anomaly_logs` batch untuk Power BI.
4. **Serverless Inference API & Demo UI (`azure_function/`, `web_ui/`)**
   - **Azure Functions Python v2 (`func-nyctaxi-predict`)**: *cold-start caching* artefak model dari ADLS Gen2 melalui **Managed Identity**, mengekspos `GET /api/health`, `GET /api/zones`, dan `POST /api/predict` lengkap dengan pencatatan audit real-time ke `gold/anomaly_logs/realtime/`.

---

## Struktur Direktori

```text
.
├── .github/workflows/
│   └── ci-cd-demo.yml              # CI (flake8, compileall, pytest, benchmark) & CD (OIDC ke ADLS Gen2)
├── azure_function/
│   ├── __init__.py
│   ├── .funcignore                 # Pengecualian file lokal saat publish Azure Functions
│   ├── function_app.py             # HTTP handlers (/api/health, /api/zones, /api/predict)
│   ├── host.json                   # Konfigurasi runtime Azure Functions v2
│   ├── requirements.txt            # Dependensi khusus worker serverless
│   └── scoring_core.py             # Mesin inferensi Set C & deteksi sinyal ganda
├── data/
│   └── sample/                     # Fixture offline deterministik untuk CI test
├── ml/
│   ├── __init__.py
│   ├── download_gold.py            # Sync Gold Parquet & zones dari ADLS Gen2 (cache ETag/Last-Modified)
│   ├── train_retrain.py            # Pipeline retraining v1.0-v1.4 (XGBoost vs MLP) & audit segmen
│   ├── batch_score.py              # Batch scoring seluruh Gold dataset -> anomaly_logs & zones_lookup
│   └── requirements-ml.txt         # Dependensi training ML
├── src/
│   ├── __init__.py
│   ├── config.py                   # Konstanta skema kontrak (Bronze/Silver/Gold), Set C & ambang anomali
│   ├── ingest.py                   # Socrata API ingestion (live pagination) & offline fixture
│   ├── transform.py                # Ekstraksi centroid poligon, Haversine, konversi Parquet/ORC
│   ├── validate.py                 # Pembersihan data & verifikasi kontrak skema
│   ├── zones.py                    # Utilitas centroid GeoJSON zona taksi NYC
│   ├── upload_blob.py              # Uploader ADLS Gen2 (Entra ID/OIDC) & kontrol log HTTP Azure SDK
│   ├── pipeline.py                 # Orkestrator ingestion Bronze -> Silver -> Gold
│   └── query_benchmark.py          # Benchmark pembacaan langsung Parquet vs ORC
├── synapse/
│   ├── pyspark_silver_gold.py      # Pipeline Spark 3.5 + Delta Lake 3.2 untuk Synapse Notebook
│   ├── pyspark_silver_gold.ipynb   # Notebook siap impor ke Synapse Studio
│   └── sql_rq1_benchmark.sql       # Query RQ1 Serverless SQL & Views Power BI
├── tests/
│   ├── integration/                # Uji ingesti & integrasi pipeline penuh
│   └── unit/                       # Uji transformasi, validasi, ML retrain, scoring & Synapse contracts
├── web_ui/
│   └── index.html                  # UI Demo interaktif untuk menguji API func-nyctaxi-predict
├── .flake8                         # Standar lint (max-line-length = 120)
├── .gitignore                      # Pengecualian cache data besar, model biner, venv & secret lokal
├── requirements.txt                # Dependensi utama pipeline ingestion
└── requirements-dev.txt            # Dependensi pengujian & lint CI
```

---

## Cara Menjalankan Secara Lokal

### 1. Instalasi & Verifikasi CI Gate
```powershell
pip install -r requirements.txt -r ml/requirements-ml.txt -r requirements-dev.txt
python -m flake8 src tests synapse ml azure_function
python -m compileall -q src tests synapse ml azure_function
python -m pytest tests/ -v
```

### 2. Pipeline Data Offline (Mode Fixture)
```powershell
python -m src.pipeline fixture
python -m src.query_benchmark
```

### 3. Training ML & Batch Scoring Lokal (`$0` Azure Compute)
```powershell
az login
python -m ml.download_gold
python -m ml.train_retrain
python -m ml.batch_score
```

### 4. Sinkronisasi ke Azure ADLS Gen2 & Deploy Function App
```powershell
python -m ml.train_retrain --upload-azure
python -m ml.batch_score --upload-azure

cd azure_function
func azure functionapp publish func-nyctaxi-predict --python
```

Setelah deploy, buka `web_ui/index.html` di browser dan sambungkan ke `https://func-nyctaxi-predict-g8eyhyefbwhgd2dz.indonesiacentral-01.azurewebsites.net/api`, lalu muat views Gold dari `synapse/sql_rq1_benchmark.sql` ke **Power BI Desktop (Import Mode)**.
