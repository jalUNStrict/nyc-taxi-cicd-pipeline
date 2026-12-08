# NYC Taxi Daily Forecasting & Demand Analytics

Sistem analitik dan forecasting harian perjalanan taksi NYC berbasis **Azure Data Factory**, **Azure Synapse Spark**, **ADLS Gen2**, **Azure Machine Learning v2 (PyTorch GRU)**, **Azure Functions**, dan **GitHub Actions CI/CD**.

## Arsitektur Produksi

1. **Single Scheduler (`trigger_adf`):** Azure Data Factory Schedule Trigger memicu `PL_NYCTAXI_DAILY_FORECAST` secara berkala (`concurrency = 1`). Tidak ada cron refresh data di GitHub Actions maupun schedule terpisah di Azure ML.
2. **Bronze Layer (Raw Landing + Gate):** ADF Copy Activity melandingkan file bulanan TLC Parquet, feed Socrata CSV (namespace terpisah untuk konversi format), dan `zones_raw.json` tanpa business cleaning/sampling/aggregation, lalu memvalidasi minimal `100.000` baris sumber mentah.
3. **Silver Layer (`NB_NYCTAXI_SILVER` + Quality Gate):** Synapse Spark menerapkan normalisasi skema, timezone `America/New_York`, quality flags per metrik (tidak membuang trip valid hanya karena `passenger_count` kosong), deterministic `source_record_key` (SHA-256 + occurrence index), centroid zona area-weighted Shoelace, lalu menulis Parquet, ORC, dan Delta serta memvalidasi read-back (`>= 100.000` trip unik valid dan jumlah baris identik antar-format).
4. **Gold Layer (`NB_NYCTAXI_GOLD` + Reconciliation Gate):** Berjalan sekuensial **hanya setelah** Silver Quality Gate `Succeeded`. Membaca hanya Silver tervalidasi untuk membangun `daily_corporate_argo`, `od_route_summary`, `route_daily_demand`, `hourly_demand` (berdimensi tanggal), dan `ml_timeseries_input`.
5. **Azure Machine Learning v2 (Champion Multi-Model):** ADF memanggil Azure ML v2 Batch Endpoint (`nyctaxi-daily-forecast-batch`) untuk menjalankan komponen `prepare_timeseries` → `train_gru` → `evaluate_register` → `generate_forecast` di CPU compute cluster (`cpu-cluster-nyctaxi`), mengompetisikan **`PyTorch GRU`**, **`LightGBM`**, **`XGBoost`**, **`Ridge`**, dan **`Seasonal Naive (Lag-7)`** per segmen & target dengan MLflow tracking, model registry, holdout residual histogram, dan retraining gate berbasis `run_id`/watermark. Saat `should_train=False` atau kandidat baru ditolak promosi (`candidate_rejected`), `generate_forecast` memuat model produksi champion dari MLflow untuk menghasilkan forecast dan diagnostik champion (bukan 0-byte stub atau metrik `0.0`).
   - **Semantik MLflow Registry vs ADLS `registry_state.json`:** MLflow Model Registry (`nyc_taxi_daily_gru`) membungkus bundel model pemenang kompetisi (PyTorch GRU + koefisien Ridge + tree LightGBM & XGBoost) untuk kandidat yang lolos evaluasi metrik, diawali tag `adf_validation_status=pending_adf_validation` lalu disinkronkan pada evaluasi berikutnya (`validated` / `uncommitted_or_abandoned`). Sumber otoritatif `production_version` dan riwayat retraining tetap berada pada `gold/published/registry/registry_state.json` di ADLS Gen2, yang **hanya diperbarui oleh ADF (`CommitRegistryState`) setelah `Validate_Forecast_Output` dan `VerifyImmutableRunSnapshot` berhasil**.
   - Dua bentuk definisi dijaga sinkron: `azureml/pipeline.yml` (pipeline **job**, untuk run manual) dan `azureml/pipeline_component.yml` (pipeline **component**, satu-satunya bentuk yang diterima batch deployment).
6. **Atomic Snapshot Publication & Serving:** ADF menyalin output batch dari `workspaceblobstore` ke ADLS Gen2 (`gold/published/runs/<run_id>/`), memvalidasi output, lalu memperbarui pointer atomik `gold/published/latest.json` dan meng-commit `historical_replay_cursor.json` di akhir. Azure Function menyajikan `/api/health`, `/api/forecast`, `/api/routes`, dan `/api/demand` untuk Web UI.

## Target Forecasting (4 Metrik)

- `daily_income_usd`: Total pembayaran perjalanan harian (`total_amount` terobservasi).
- `daily_trip_orders`: Jumlah perjalanan/transaksi harian.
- `daily_passengers`: Jumlah penumpang harian (terpisah dari jumlah order).
- `daily_km`: Total kilometer perjalanan harian.

## Menjalankan Verifikasi Lokal

```bash
python -m flake8 src tests synapse ml azureml azure_function --max-line-length=120
python -m compileall -q src tests synapse ml azureml azure_function
pytest tests/ -v
python -m src.pipeline fixture --run-id local-fixture
python -m src.medallion --run-id local-fixture --min-silver-rows 1 --no-delta
python -m src.query_benchmark
```

## Deploy Aset

| Aset | Perintah |
| --- | --- |
| Infrastruktur Dasar (IaC Bicep + Alert & Budget) | `az deployment group create -g <rg> -f infra/main.bicep -p infra/parameters.json` |
| ADF: 5 linked service, 24 dataset, `PL_NYCTAXI_DAILY_FORECAST`, `trigger_adf` | `RG=<rg> DF=<adf> ./adf/deploy.sh` (`DRY_RUN=1` untuk mencetak perintah saja) |
| Azure ML: environment (`nyctaxi-gru-cpu-env:4`), 4 komponen, datastore, compute, batch endpoint, deployment | `.github/workflows/deploy.yml` (`az ml compute/datastore/environment/component/batch-endpoint/batch-deployment`) |

Seluruh placeholder template (`{{AZURE_SUBSCRIPTION_ID}}`, `{{AZURE_RESOURCE_GROUP}}`,
`{{AZURE_ML_WORKSPACE}}`, `{{WORKSPACE_BLOB_CONTAINER_ID}}`,
`{{AML_WORKSPACE_STORAGE_ACCOUNT}}`) beserta prasyarat RBAC didokumentasikan di `adf/README.md`.

## Power BI (Opsional / Tidak Wajib)

Power BI **tidak wajib** dalam arsitektur proyek ini karena lapisan penyajian sudah terpenuhi penuh oleh Web UI (`web_ui/index.html` di Azure Storage Static Website), REST API Azure Function (`/api/forecast`, `/api/routes`, `/api/demand`, `/api/bulk/export` streaming), dan view Synapse Serverless SQL (`synapse/sql_rq1_benchmark.sql`). Namun jika diinginkan sebagai BI tambahan:
- Jalankan `synapse/sql_rq1_benchmark.sql` pada **Synapse Built-in Serverless SQL (`syn-nyctaxi-ea-ondemand.sql.azuresynapse.net`)** untuk membuat `db_nyctaxi_gold`.
- Di Power BI Desktop: **Get Data → Azure Synapse Analytics SQL → Server `syn-nyctaxi-ea-ondemand.sql.azuresynapse.net`, Database `db_nyctaxi_gold`**, login Azure AD, lalu pilih `vw_gold_daily_corporate_argo`, `vw_gold_corporate_forecast`, `vw_gold_od_route_summary`, dan `vw_gold_hourly_demand`.

## Protokol Training GRU

- Split kronologis 70/15/15 (`chronological_date_split`); scaler hanya di-fit pada train.
- **Early stopping pada split validasi** (patience `epochs // 5`), bobot terbaik dipulihkan
  sebelum evaluasi holdout — sebelumnya split validasi dibangun tapi tidak pernah dipakai.
- Tanggal kalender yang bolong di-zero-fill per vendor sebelum window dibentuk, karena window
  GRU berbasis posisi baris: satu hari hilang menggeser seluruh window berikutnya.
- `seq_len` default 28; vendor yang tidak sanggup menyediakan satu window penuh dikeluarkan,
  bukan mengecilkan window untuk semua vendor. Angka `epochs_ran` dan `best_val_loss`
  dilaporkan di `training` pada `eval_result.json`.

