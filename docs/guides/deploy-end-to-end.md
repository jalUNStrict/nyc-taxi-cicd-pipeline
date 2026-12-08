# Panduan End-to-End: Reset Derived Layer → CI/CD GitHub Actions → Deployment & Verifikasi Azure

> **Tujuan:** Menyiapkan dan menjalankan siklus deployment serta verifikasi end-to-end repository NYC Taxi Forecasting secara sinkron dengan konfigurasi aktual di [ci.yml](../../.github/workflows/ci.yml), [deploy.yml](../../.github/workflows/deploy.yml), dan [adf/README.md](../../adf/README.md).
> **Asumsi:** Subscription Azure sudah memiliki Resource Group (`Project-NYC-Taxi`), ADLS Gen2 (`nyctaxil0224`, container `nyc-taxi-data`), Azure Synapse (`syn-nyctaxi-ea`), Azure ML Workspace (`ml-nyctaxi-ea`), Azure Function App (`func-nyctaxi-predict`), dan Azure Data Factory.

---

## Tahap 0 — Persiapan & Verifikasi Lokal

```bash
cd "D:/Kuliah/Semester5/TeknologiCloud/prj/CI-CD"

# 1. Lint, compile check, dan cek sinkronisasi notebook Synapse
.venv/Scripts/python.exe -m flake8 src tests synapse ml azureml azure_function --max-line-length=120
.venv/Scripts/python.exe -m compileall -q src tests synapse ml azureml azure_function
.venv/Scripts/python.exe synapse/sync_notebooks.py --check

# 2. Pastikan seluruh unit & integration tests hijau
.venv/Scripts/python.exe -m pytest tests/unit tests/integration -q -p no:cacheprovider
```

> Catatan: Jika melakukan perubahan pada `synapse/pyspark_silver_gold.py`, jalankan `.venv/Scripts/python.exe synapse/sync_notebooks.py --write` secara lokal agar `synapse/NB_NYCTAXI_SILVER.ipynb` dan `synapse/NB_NYCTAXI_GOLD.ipynb` tersinkronisasi sebelum commit. CI hanya menjalankan `--check`.

---

## Tahap 1 — Template Placeholder & Konfigurasi GitHub CI/CD

Seluruh file aset ADF menggunakan template double-brace (`{{...}}`) dan **tidak perlu diedit manual** dengan ID hardcoded:

| File ADF | Placeholder Template | Sumber / Cara Mendapatkan Nilai |
| --- | --- | --- |
| `adf/linked_service/LS_SYNAPSE_NYCTAXI.json` | `{{AZURE_SUBSCRIPTION_ID}}`, `{{AZURE_RESOURCE_GROUP}}` | `az account show --query id -o tsv` dan nama RG (`Project-NYC-Taxi`) |
| `adf/pipeline/PL_NYCTAXI_DAILY_FORECAST.json` | `{{AZURE_SUBSCRIPTION_ID}}`, `{{AZURE_RESOURCE_GROUP}}`, `{{AZURE_ML_WORKSPACE}}` | Nama workspace Azure ML (`ml-nyctaxi-ea`) |
| `adf/dataset/DS_AML_BLOB_OUTPUT.json` | `{{WORKSPACE_BLOB_CONTAINER_ID}}` | ID setelah prefix `azureml-blobstore-` dari `az ml datastore show --name workspaceblobstore -g <RG> -w <WS> --query container_name -o tsv` |
| `adf/linked_service/LS_AML_WORKSPACEBLOB.json` | `{{AML_WORKSPACE_STORAGE_ACCOUNT}}` | Nama storage account dari `az ml datastore show --name workspaceblobstore -g <RG> -w <WS> --query account_name -o tsv` |

Template tersebut disubstitusi otomatis oleh [adf/deploy.sh](../../adf/deploy.sh) saat deployment (baik manual maupun lewat GitHub Actions). Skrip akan memblokir deployment jika masih ada placeholder `{{...}}` atau `<...>` yang belum terisi.

### GitHub Repository Variables & Secrets (untuk `deploy.yml`)

Pastikan Environment `production` dan Repository Variables/Secrets berikut tersedia di GitHub sebelum push ke `main`:

- **Variables wajib OIDC & ADF:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_DATA_FACTORY_NAME`
- **Variables dengan default di `deploy.yml`:** `AZURE_RG_PROJECT_NYC_TAXI` (default `Project-NYC-Taxi`), `AZURE_ML_WORKSPACE` (default `ml-nyctaxi-ea`), `AZURE_FUNCTIONAPP_NAME` (default `func-nyctaxi-predict`)
- **Variables opsional:** `AZURE_UI_STORAGE_ACCOUNT` (untuk upload static `$web` Web UI), `AZURE_ML_WORKSPACE_BLOB_CONTAINER_ID`, `AZURE_ML_WORKSPACE_STORAGE_ACCOUNT` (auto-resolve dari `workspaceblobstore` jika dikosongkan)
- **Secret:** `BULK_AUTH_SECRET` (untuk penandatanganan HMAC token pada `/api/auth/register` & `/api/bulk/export`)

---

## Tahap 2 — Bersihkan Data Turunan Lama (Opsional / Reset Clean Slate)

> **Bronze (`raw/`) TETAP dipertahankan.** Hapus hanya layer turunan (`silver/`, `gold/`, published snapshots, dan replay cursor) jika ingin mengulang backfill dari awal.

```bash
az login

# Hapus Silver
az storage blob delete-batch -s nyc-taxi-data --pattern "silver/**"

# Hapus tabel Gold & manifest Gold
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/daily_corporate_argo/**"
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/od_route_summary/**"
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/route_daily_demand/**"
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/hourly_demand/**"
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/ml_timeseries_input/**"
az storage blob delete -c nyc-taxi-data -n "gold/gold_manifest.json"

# Hapus published runs & pointer atomic
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/published/runs/**"
az storage blob delete -c nyc-taxi-data -n "gold/published/latest.json"

# Hapus replay cursor agar ADF memproses ulang rentang period_start..period_end
az storage blob delete -c nyc-taxi-data -n "raw/cursors/historical_replay_cursor.json"
```

**Yang TIDAK dihapus:**
- `raw/` (`raw/tlc_trips/`, `raw/socrata_csv/`, `raw/zones/`) — raw data Bronze yang mahal diunduh ulang.
- `gold/published/registry/registry_state.json` — riwayat versi & retraining state otoritatif (hapus hanya bila ingin reset total ke kandidat awal `v1.0`).
- Azure ML Model Registry (`nyc_taxi_daily_gru`) — audit trail model historis.

---

## Tahap 3 — Deployment Otomatis via CI/CD (atau Manual Fallback)

Secara standar, seluruh deployment dijalankan otomatis setelah push/merge ke branch `main`:

1. **[ci.yml](../../.github/workflows/ci.yml)** menjalankan hygiene check, instalasi dependensi hash-locked (`requirements-ci.txt` via `uv`), `flake8`, `compileall`, `synapse/sync_notebooks.py --check`, `pytest tests/unit`, `pytest tests/integration`, fixture pipeline lokal, `pip_audit` (4 lockfile), dan membangun artifact `nyctaxi-build-<sha>` (`nyctaxi_func.zip`, `nyctaxi_webui.zip`, `build-manifest.json`).
2. **[deploy.yml](../../.github/workflows/deploy.yml)** berjalan otomatis setelah CI hijau pada `main`:
   - Login ke Azure via OIDC (`azure/login`).
   - Membuat/memastikan compute `cpu-cluster-nyctaxi` (`azureml/compute/cpu-cluster.yml`) dan datastore `adls_nyctaxi` (`azureml/datastore_adls.yml`, mempertahankan konfigurasi yang sudah ada).
   - Mendaftarkan environment `nyctaxi-gru-cpu-env` versi `2` (`azureml/environment/env.yml`) dan 4 komponen pipeline versi `2` (`prepare_timeseries`, `train_gru`, `evaluate_register`, `generate_forecast`).
   - Memastikan batch endpoint `nyctaxi-daily-forecast-batch` (`azureml/batch_endpoint.yml`) serta membuat batch deployment `gru-<12-char-sha>` berbasis `azureml/deployment.yml` (`pipeline_component.yml`).
   - Men-deploy Azure Function `nyctaxi_func.zip` ke `func-nyctaxi-predict`, lalu menjalankan smoke test `/api/health` (`200`), `/api/ready` (`200` atau `503` pre-ADF), serta `/forecast`, `/routes`, `/demand` jika snapshot sudah tersedia.
   - Mempromosikan batch deployment baru menjadi default endpoint setelah smoke test lolos (dengan rollback otomatis ke deployment sebelumnya bila step sesudahnya gagal).
   - Mengunggah `nyctaxi_webui.zip` ke container `$web` (jika `AZURE_UI_STORAGE_ACCOUNT` diisi).
   - Menjalankan `START_TRIGGER=0 ./adf/deploy.sh` untuk men-deploy 5 linked service, 24 dataset, `PL_NYCTAXI_DAILY_FORECAST`, dan `trigger_adf` dalam status `Stopped`.

### Referensi Command Manual Fallback (jika diperlukan di lokal)

```bash
RG=Project-NYC-Taxi
WS=ml-nyctaxi-ea
DF=<data-factory-name>

# A. Azure ML v2 (versi aktual = 2, endpoint = nyctaxi-daily-forecast-batch)
az ml compute create --file azureml/compute/cpu-cluster.yml --resource-group "$RG" --workspace-name "$WS"
az ml environment create --file azureml/environment/env.yml --resource-group "$RG" --workspace-name "$WS"
az ml component create --file azureml/components/prepare_timeseries/component.yml --resource-group "$RG" --workspace-name "$WS"
az ml component create --file azureml/components/train_gru/component.yml --resource-group "$RG" --workspace-name "$WS"
az ml component create --file azureml/components/evaluate_register/component.yml --resource-group "$RG" --workspace-name "$WS"
az ml component create --file azureml/components/generate_forecast/component.yml --resource-group "$RG" --workspace-name "$WS"
az ml batch-endpoint create --file azureml/batch_endpoint.yml --resource-group "$RG" --workspace-name "$WS"
az ml batch-deployment create --file azureml/deployment.yml --resource-group "$RG" --workspace-name "$WS"

# Verifikasi endpoint & deployment
az ml batch-endpoint show --name nyctaxi-daily-forecast-batch --resource-group "$RG" --workspace-name "$WS"
az ml batch-deployment list --endpoint-name nyctaxi-daily-forecast-batch --resource-group "$RG" --workspace-name "$WS"

# B. Azure Data Factory (dry-run terlebih dahulu, lalu deploy)
export AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
export AZURE_ML_WORKSPACE="$WS"
DRY_RUN=1 RG="$RG" DF="$DF" ./adf/deploy.sh
RG="$RG" DF="$DF" START_TRIGGER=0 ./adf/deploy.sh
```

---

## Tahap 4 — Setup Managed Identity & Permissions (Satu Kali per Environment)

Detail izin lengkap tersedia di [adf/README.md](../../adf/README.md). Ringkasnya, Managed Identity ADF memerlukan:

```bash
az datafactory update --name "$DF" --resource-group "$RG" --assign-identity
ADF_PRINCIPAL_ID=$(az datafactory show --name "$DF" --resource-group "$RG" --query identity.principalId -o tsv)
SUB_ID=$(az account show --query id -o tsv)

# 1. Storage Blob Data Contributor pada ADLS Gen2 nyctaxil0224 (dan storage account workspaceblobstore)
az role assignment create --role "Storage Blob Data Contributor" \
  --assignee "$ADF_PRINCIPAL_ID" \
  --scope "/subscriptions/$SUB_ID/resourceGroups/$RG/providers/Microsoft.Storage/storageAccounts/nyctaxil0224"

# 2. AzureML Data Scientist pada workspace ml-nyctaxi-ea
az role assignment create --role "AzureML Data Scientist" \
  --assignee "$ADF_PRINCIPAL_ID" \
  --scope "/subscriptions/$SUB_ID/resourceGroups/$RG/providers/Microsoft.MachineLearningServices/workspaces/$WS"

# 3. Synapse RBAC: Synapse Artifact User (atau Synapse Contributor) pada workspace syn-nyctaxi-ea
```

Selain itu, pastikan Managed Identity `cpu-cluster-nyctaxi` dan workspace Azure ML `ml-nyctaxi-ea` memiliki akses baca/tulis pada ADLS Gen2 `nyctaxil0224` (`adls_nyctaxi`), serta Managed Identity Function App `func-nyctaxi-predict` memiliki izin `Storage Blob Data Reader` pada `nyctaxil0224`.

---

## Tahap 5 — Jalankan Pipeline Pertama (Full Backfill)

Karena `trigger_adf` sengaja di-deploy dalam status `Stopped`, picu eksekusi pertama secara manual via CLI atau ADF Studio:

```bash
az datafactory pipeline create-run \
  --factory-name "$DF" \
  --resource-group "$RG" \
  --pipeline-name PL_NYCTAXI_DAILY_FORECAST \
  --parameters year=2024 data_mode=production period_start=2024-01-01 period_end=2024-12-31 horizon_days=14
```

Monitor status eksekusi:

```bash
RUN_ID=<run_id_dari_output>
az datafactory pipeline-run show \
  --factory-name "$DF" \
  --resource-group "$RG" \
  --run-id "$RUN_ID"
```

---

## Tahap 6 — Verifikasi End-to-End

### A. Cek Azure ML Model Registry
```bash
az ml model list --resource-group "$RG" --workspace-name "$WS" --name nyc_taxi_daily_gru
```
Pastikan versi kandidat terdaftar dan file `gold/published/registry/registry_state.json` di ADLS Gen2 diperbarui hanya setelah validasi ADF selesai (lihat [README.md](../../README.md)).

### B. Cek Azure Function
```bash
HOST=$(az functionapp show --name func-nyctaxi-predict --resource-group "$RG" --query defaultHostName -o tsv)

curl "https://${HOST}/api/health"
curl "https://${HOST}/api/ready"
curl "https://${HOST}/api/forecast?vendorid=1&horizon_days=14"
curl "https://${HOST}/api/routes"
curl "https://${HOST}/api/demand"
```

### C. Cek ADLS Gen2
```bash
az storage blob list --account-name nyctaxil0224 --container-name nyc-taxi-data --prefix "silver/" --auth-mode login --output table
az storage blob list --account-name nyctaxil0224 --container-name nyc-taxi-data --prefix "gold/published/runs/" --auth-mode login --output table
```

---

## Tahap 7 — Observability, Cost Guard, dan Rollback

Deployment CI/CD menyimpan:
- build manifest & package zip (`nyctaxi_func.zip`, `nyctaxi_webui.zip`) pada artifact `nyctaxi-build-<sha>` selama 90 hari;
- `deployment-manifest.json` dan ringkasan release di `GITHUB_STEP_SUMMARY`.

Azure ML compute `cpu-cluster-nyctaxi` dikonfigurasi dengan `min_instances: 0` dan `idle_time_before_scale_down: 120` detik. Verifikasi:

```bash
az ml compute show --name cpu-cluster-nyctaxi --resource-group "$RG" --workspace-name "$WS"
```

Untuk rollback Function, unduh artifact `nyctaxi-build-<sha>` dari GitHub Actions run sebelumnya lalu deploy ulang `nyctaxi_func.zip`:

```bash
az functionapp deployment source config-zip \
  --resource-group "$RG" \
  --name func-nyctaxi-predict \
  --src nyctaxi_func.zip \
  --build-remote true \
  --timeout 600
```

Untuk rollback Azure ML batch deployment, arahkan kembali default deployment ke nama deployment sebelumnya:

```bash
az ml batch-deployment set-default \
  --endpoint-name nyctaxi-daily-forecast-batch \
  --name <DEPLOYMENT_LAMA> \
  --resource-group "$RG" \
  --workspace-name "$WS"
```

---

## Troubleshooting

| Masalah | Solusi |
| --- | --- |
| `az ml batch-deployment create` gagal | Pastikan `azureml/deployment.yml` menunjuk ke `pipeline_component.yml` (bukan `pipeline.yml`) |
| `adf/deploy.sh` gagal placeholder | Pastikan `AZURE_SUBSCRIPTION_ID`, `AZURE_ML_WORKSPACE`, `AML_WORKSPACE_STORAGE_ACCOUNT`, dan `WORKSPACE_BLOB_CONTAINER_ID` tersedia/ter-resolve dari `az ml datastore show` |
| ADF pipeline gagal di `Invoke_AML_Batch_Endpoint` | Cek MSI ADF memiliki role `AzureML Data Scientist` pada `ml-nyctaxi-ea` dan `Storage Blob Data Contributor` pada `nyctaxil0224` |
| Notebook Synapse gagal atau tidak sinkron | Cek Spark pool aktif serta parameter `run_id`/`bronze_root`; jalankan `.venv/Scripts/python.exe synapse/sync_notebooks.py --check` |
| CI lint atau sync gagal | Jalankan `flake8`, `compileall`, dan `synapse/sync_notebooks.py --check` lokal sebelum push |
| `test_hardening_matrix.py` gagal | Periksa kecocokan kontrak di `.github/workflows/ci.yml`, `deploy.yml`, `azureml/*.yml`, `adf/`, dan `azure_function/` |
