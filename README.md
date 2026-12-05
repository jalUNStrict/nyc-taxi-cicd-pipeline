# NYC Yellow Taxi Lakehouse, Forecasting & MLOps (Azure + GitHub Actions)

Pipeline end-to-end untuk data publik **NYC Yellow Taxi 2024**:

1. **Ingest** data resmi TLC Parquet (`year=YYYY/month=MM`) ke Bronze.
2. **Lakehouse Medallion** `Bronze → Silver → Gold` (Parquet, ORC, Delta Lake).
3. **Forecasting** pendapatan, penumpang, dan kilometer harian per vendor (XGBoost / Ridge / MLP).
4. **ML fare model + anomaly detection** (Overcharge & Detour) yang dilayani Azure Functions.
5. **CI/CD fail-closed** dengan GitHub Actions + OIDC ke Azure Storage.

> Dataset acuan adalah layout TLC **`year=2024/month=01..12`**. Folder `batch_wave` lama (Socrata 2023) bersifat *legacy* dan tidak dipakai lagi.

---

## Arsitektur

```text
NYC TLC Parquet (2024)
        │
        ▼
src.ingest  ──────────────►  Bronze  raw/trips/year=2024/month=MM/trips_raw.parquet
        │                            raw/population_aggregates/*.parquet
        │                            raw/watermark.json
        ▼
src.medallion (Bronze → Silver → Gold, sequential barrier)
        │
        ├─ Silver : data/silver/{parquet,orc,delta}/trips_enriched
        │           (kontrak 41 kolom, dedup by trip_record_key)
        └─ Gold   : data/gold_cache/ml_features/ml_features.parquet
                    data/gold_outputs/{zone_summary,daily_corporate_argo,
                                       od_route_summary,hourly_demand,
                                       spark_format_benchmark}
        │
        ▼
ml.download_gold ─► ml.train_retrain (fare model v1.0–v1.4)
                  └► ml.batch_score   (anomaly_logs + zones_lookup)
                  └► ml.forecast_corporate (corporate_forecast + analytics_snapshot.json)
        │
        ▼
Azure Functions (azure_function/)  ──►  Web UI (web_ui/index.html)
  GET  /api/health
  GET  /api/zones
  POST /api/predict
  GET  /api/forecast
  POST /api/auth/register
  GET  /api/auth/verify
  GET  /api/bulk/export
```

Model fare dilatih untuk memprediksi **tarif wajar** (bukan menggantikan argo). ML utama yang dinilai adalah **forecasting** korporat; model fare dipakai sebagai *scoring + anomaly detection*.

---

## Struktur Direktori

```text
.
├── .github/workflows/ci-cd-demo.yml   # CI lint/test → Medallion → ML → deploy Function
├── azure_function/
│   ├── function_app.py                # HTTP v2 handlers (predict, forecast, auth, bulk export)
│   ├── scoring_core.py                # Inference + deteksi anomali (self-contained)
│   ├── auth_token.py                  # HMAC-SHA256 token akses bulk (maks 12 jam)
│   ├── requirements.txt               # Dependensi worker
│   └── host.json / .funcignore
├── docs/
│   ├── archive/                       # Artefak historis (event retrain lama)
│   └── presentation/                  # Materi presentasi (tidak di-commit)
├── ml/
│   ├── download_gold.py               # Sinkron Gold dari ADLS (cache ETag/manifest)
│   ├── train_retrain.py               # Retraining fare model multi-siklus + MLflow opsional
│   ├── batch_score.py                 # Batch scoring seluruh Gold → anomaly_logs
│   ├── forecast_corporate.py          # Forecasting korporat + analytics snapshot
│   ├── notebooks/nyc_taxi_ml.ipynb    # Notebook ML siap implementasi (EDA → model → evaluasi)
│   └── requirements-ml.txt
├── src/
│   ├── config.py                      # Konstanta & kontrak skema Bronze/Silver/Gold
│   ├── ingest.py                      # Ingest TLC 2024 (12 bulan) + agregat populasi
│   ├── medallion.py                   # Builder kanonik Bronze → Silver → Gold
│   ├── transform.py                   # Feature engineering & agregasi Gold
│   ├── validate.py                    # Pembersihan + validasi kontrak
│   ├── upload_blob.py                 # Uploader ADLS fail-closed + stale prune
│   ├── pipeline.py                    # Orkestrator ingest/transform
│   └── query_benchmark.py             # Benchmark Parquet vs ORC
├── synapse/
│   ├── pyspark_silver_gold.py/.ipynb  # Alternatif Spark + Delta Lake
│   └── sql_rq1_benchmark.sql          # Serverless SQL + Gold views
├── tests/                             # Unit & integration tests
├── web_ui/index.html                  # Demo UI
├── requirements.txt
└── requirements-dev.txt
```

---

## Prasyarat

- Python **3.11+** (CI memakai 3.12).
- Akses Azure Storage (OIDC / connection string) untuk mode upload.
- (Opsional) Azure CLI + `azure-ai-ml` untuk MLflow/Azure ML tracking.

```powershell
pip install -r requirements.txt -r ml/requirements-ml.txt -r requirements-dev.txt
# opsional untuk MLflow / Azure ML
pip install mlflow azureml-mlflow
```

---

## Menjalankan Secara Lokal

### 1. Quality gate (sama seperti CI)

```powershell
python -m flake8 src tests synapse ml azure_function --max-line-length=120
python -m compileall -q src tests synapse ml azure_function
python -m pytest tests -q
```

### 2. Ingest data 2024 (Bronze)

```powershell
# 12 bulan, ~15.000 baris/bulan (≥100.000 total)
python -m src.pipeline year_parquet --year 2024
```

Hasil:
```text
data/raw/trips/year=2024/month=01..12/trips_raw.parquet
data/raw/population_aggregates/{daily_corporate_raw,od_route_raw,hourly_demand_raw}.parquet
data/raw/watermark.json
```

### 3. Bangun Silver & Gold (Medallion)

```powershell
python -m src.medallion --year 2024
```

Gunakan `--allow-aggregate-fallback` hanya untuk eksperimen lokal bila `population_aggregates` belum ada. Mode produksi **wajib** memakai agregat populasi penuh.

### 4. Forecasting korporat + snapshot

```powershell
python -m ml.forecast_corporate --horizon 14
```

Output:
```text
data/gold_outputs/corporate_forecast/{corporate_forecast.parquet,forecast_metrics.json}
models/production/analytics_snapshot.json   # JSON ketat, tanpa NaN/Infinity
```

Validasi JSON ketat (NaN harus ditolak):

```powershell
python -c "import json; json.load(open('models/production/analytics_snapshot.json'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))"
```

### 5. Retraining fare model & batch scoring

```powershell
python -m ml.download_gold
python -m ml.train_retrain --fast
python -m ml.batch_score
```

### 6. Upload ke Azure (fail-closed)

```powershell
python -m src.medallion --year 2024 --upload-azure
python -m ml.forecast_corporate --horizon 14 --upload-azure
python -m ml.batch_score --upload-azure
```

Upload dilakukan **sebelum** pemangkasan. Hanya shard usang yang dihapus, dan kegagalan upload langsung menggagalkan proses.

---

## Resume Engine

| Layer | Model | Catatan |
|---|---|---|
| Forecast | XGBoost / Ridge / MLP | Holdout kronologis 80/20 + baseline seasonal-naive (`lag_7`). Metrik disimpan di `forecast_metrics.json`. |
| Fare | XGBoost vs MLP | 5 siklus `v1.0–v1.4`, 21 fitur anti-leakage (Set C). |
| Anomaly | Segmented Z-Score | Segmen `non_airport`, `airport`, `long_trip`. |

Notebook ML: [`ml/notebooks/nyc_taxi_ml.ipynb`](ml/notebooks/nyc_taxi_ml.ipynb).

---

## Kontrak Data

- **Bronze**: 19 kolom mentah TLC (lihat `REQUIRED_RAW_TRIP_COLUMNS`).
- **Silver**: 41 kolom, termasuk `is_jfk_trip`, `is_lga_trip`, `is_ewr_trip`, `haversine_distance_miles`, `distance_ratio`.
- **Gold**:
  - `ml_features` — 21 fitur Set C + `fare_amount`.
  - `daily_corporate_argo` — 14 kolom, per `(pickup_date, vendorid)`.
  - `od_route_summary` — 15 kolom, tier `Rame/Sedang/Sepi`.
  - `hourly_demand` — 8 kolom, per zona & jam.
  - `corporate_forecast` — 11 kolom, `record_type ∈ {actual_history, forecast}`.

Semua konstanta ada di `src/config.py`. Test `tests/unit/test_synapse_artifacts.py` menjaga agar salinan kontrak di Synapse tetap sinkron.

---

## CI/CD

Workflow `.github/workflows/ci-cd-demo.yml`:

1. **test** — `flake8`, `compileall`, `pytest`, `src.pipeline fixture`, dan `src.query_benchmark`.
2. **medallion_sync** — ingesti 2024 + auto-prune blob lama + `src.medallion --year 2024 --upload-azure`.
3. **adf_trigger** *(opsional)* — trigger `adf-nyctaxi-ea` secara sekuensial bila `trigger_adf=true`.
4. **retrain_and_forecast** — `download_gold --include-analytics`, `train_retrain --conditional`, `forecast_corporate`, `batch_score` + upload.
5. **deploy_function** — deploy `azure_function/` lalu verifikasi endpoint (`/health`, `/forecast`, `/zones`, `/predict`, `/auth/*`, `/bulk/export` 401->200).

Verifikasi bersifat **fail-closed**: status HTTP `>= 400` atau artefak yang hilang menggagalkan job.

### Secrets / variables yang dibutuhkan

| Name | Kegunaan |
|---|---|
| `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` | OIDC login |
| `AZURE_STORAGE_ACCOUNT` | default `nyctaxil0224` |
| `AZURE_STORAGE_CONTAINER` | default `nyc-taxi-data` |
| `AZURE_FUNCTIONAPP_NAME` | nama Function App |
| `AZURE_FUNCTIONAPP_PUBLISH_PROFILE` | publish profile (atau OIDC) |
| `BULK_AUTH_SECRET` | secret HMAC token (wajib di produksi) |

---

## Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Bronze folder for year=2024 not found` | Belum ingest | `python -m src.pipeline year_parquet --year 2024` |
| `Population aggregates wajib ada` | Agregat belum dibuat | Jalankan ingest penuh; jangan pakai `--allow-aggregate-fallback` di produksi |
| `/api/forecast` 404 | `analytics_snapshot.json` belum ada | `python -m ml.forecast_corporate --upload-azure` |
| UI "Gagal memuat snapshot" | Snapshot berisi `NaN` | Pastikan memakai `ml.forecast_corporate` versi terbaru (menulis `null`, bukan `NaN`) |
| Bulk export 500 | Layout Gold `part-*` | Function membaca prefix folder; pastikan blob ada di `gold/<dataset>/` |
| `ModuleNotFoundError: auth_token` | Deploy Function tidak lengkap | Pastikan `azure_function/auth_token.py` ikut ter-deploy |

---

## Lisensi & Atribusi

Data: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) (public domain).
