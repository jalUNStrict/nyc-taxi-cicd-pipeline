# Panduan End-to-End: Bersihkan Data Lama → Deploy Azure → Jalankan CI/CD

> **Tujuan:** Dari nol (atau dari data lama yang sudah usang) sampai pipeline harian berjalan dan CI hijau di GitHub.
> **Asumsi:** Anda sudah punya subscription Azure, resource group, ADLS Gen2 (`nyctaxil0224`), Synapse (`syn-nyctaxi-ea`), dan workspace Azure ML.

---

## Tahap 0 — Persiapan Lokal

```bash
cd "D:/Kuliah/Semester5/TeknologiCloud/prj/CI-CD"

# 1. Pastikan semua test & lint hijau
.venv/Scripts/python.exe -m pytest tests/ -q -p no:cacheprovider
.venv/Scripts/python.exe -m flake8 src tests synapse ml azureml azure_function --max-line-length=120

# 2. Commit & push ke GitHub
# (Lihat Tahap 7 di bawah)
```

---

## Tahap 1 — Isi Placeholder di ADF

File berikut masih mengandung placeholder. Ganti dengan nilai nyata:

| File | Placeholder | Cara dapat |
|------|-------------|------------|
| `adf/linked_service/LS_SYNAPSE_NYCTAXI.json` | `<SUBSCRIPTION_ID>`, `<RESOURCE_GROUP>` | `az synapse workspace show --name syn-nyctaxi-ea --query id -o tsv` |
| `adf/dataset/DS_AML_BLOB_OUTPUT.json` | `<WORKSPACE_BLOB_CONTAINER_ID>` | `az ml datastore show --name workspaceblobstore --query container_name -o tsv` |

```bash
# Contoh isi LS_SYNAPSE_NYCTAXI.json setelah diganti:
# "workspaceResourceId": "/subscriptions/xxxx-xxxx-xxxx/resourceGroups/rg-nyctaxi/providers/Microsoft.Synapse/workspaces/syn-nyctaxi-ea"

# Contoh isi DS_AML_BLOB_OUTPUT.json setelah diganti:
# "folderPath": "azureml-blobstore-xxxx/gold/published/runs/"
```

---

## Tahap 2 — Hapus Data Lama (Derived Layer)

> **Bronze (raw) TETAP.** Hanya hapus Silver, Gold, Published Runs, dan Replay Cursor.

```bash
# Login Azure CLI (jika belum)
az login

# Hapus Silver
az storage blob delete-batch -s nyc-taxi-data --pattern "silver/**"

# Hapus Gold outputs
az storage blob delete-batch -s nyc-taxi-data --pattern "gold_outputs/**"

# Hapus published runs (snapshot lama)
az storage blob delete-batch -s nyc-taxi-data --pattern "gold/published/runs/**"

# Hapus daily_timeseries.parquet lama
az storage blob delete -c nyc-taxi-data -n "gold_outputs/ml_timeseries_input/daily_timeseries.parquet"

# Hapus replay cursor → ADF akan full backfill dari period_start
az storage blob delete -c nyc-taxi-data -n "gold/replay_cursor/replay_cursor.json"
```

**Yang TIDAK dihapus:**
- `bronze/` — raw data, mahal download ulang
- `gold/retraining_history/` — history retraining (akan di-regenerate)
- AML Model Registry — audit trail, versi lama di-archive otomatis

---

## Tahap 3 — Deploy Azure ML (Environment, Components, Endpoint)

```bash
# Login Azure (jika belum)
az login
az account set --subscription <SUBSCRIPTION_ID>

RG=<resource-group>
WS=<azureml-workspace-name>

# 1. Environment
az ml environment create --file azureml/environment/env.yml \
  --resource-group $RG --workspace $WS --set version=1

# 2. Components (4 komponen)
az ml component create --file azureml/components/prepare_timeseries/component.yml \
  --resource-group $RG --workspace $WS --set version=1

az ml component create --file azureml/components/train_gru/component.yml \
  --resource-group $RG --workspace $WS --set version=1

az ml component create --file azureml/components/evaluate_register/component.yml \
  --resource-group $RG --workspace $WS --set version=1

az ml component create --file azureml/components/generate_forecast/component.yml \
  --resource-group $RG --workspace $WS --set version=1

# 3. Batch Endpoint
az ml batch-endpoint create --file azureml/batch_endpoint.yml \
  --resource-group $RG --workspace $WS

# 4. Batch Deployment (default)
az ml batch-deployment create --file azureml/deployment.yml \
  --resource-group $RG --workspace $WS
```

**Verifikasi:**
```bash
az ml batch-endpoint list --resource-group $RG --workspace $WS
az ml batch-deployment list --resource-group $RG --workspace $WS --endpoint nyc-taxi-daily-forecast
```

---

## Tahap 4 — Deploy Azure Data Factory

```bash
RG=<resource-group>
DF=<data-factory-name>

# Dry-run dulu (cetak perintah, tidak eksekusi)
DRY_RUN=1 RG=$RG DF=$DF ./adf/deploy.sh

# Deploy nyata
RG=$RG DF=$DF ./adf/deploy.sh
```

**Verifikasi:**
```bash
az datafactory pipeline list --factory-name $DF --resource-group $RG
az datafactory trigger list --factory-name $DF --resource-group $RG
```

---

## Tahap 5 — Setup Managed Identity & Permissions

ADF system-assigned managed identity butuh izin:

```bash
# 1. Enable system-assigned MSI pada ADF
az datafactory update --name $DF --resource-group $RG --assign-identity

# Ambil principal ID ADF
ADF_PRINCIPAL_ID=$(az datafactory show --name $DF --resource-group $RG --query identity.principalId -o tsv)

# 2. Storage Blob Data Contributor pada ADLS Gen2
STORAGE_ACCOUNT="nyctaxil0224"
az role assignment create --role "Storage Blob Data Contributor" \
  --assignee $ADF_PRINCIPAL_ID \
  --scope "/subscriptions/<SUBSCRIPTION_ID>/resourceGroups/$RG/providers/Microsoft.Storage/storageAccounts/$STORAGE_ACCOUNT"

# 3. AzureML Data Scientist pada workspace ML
az role assignment create --role "AzureML Data Scientist" \
  --assignee $ADF_PRINCIPAL_ID \
  --scope "/subscriptions/<SUBSCRIPTION_ID>/resourceGroups/$RG/providers/Microsoft.MachineLearningServices/workspaces/$WS"

# 4. Synapse Artifacts User pada workspace Synapse
az role assignment create --role "Synapse Artifacts User" \
  --assignee $ADF_PRINCIPAL_ID \
  --scope "/subscriptions/<SUBSCRIPTION_ID>/resourceGroups/$RG/providers/Microsoft.Synapse/workspaces/syn-nyctaxi-ea"
```

---

## Tahap 6 — Jalankan Pipeline Pertama (Full Backfill)

Karena replay cursor dihapus, ADF akan memproses **semua data dari `period_start`**.

```bash
# Trigger pipeline manual (bukan via trigger schedule)
az datafactory pipeline create-run \
  --factory-name $DF \
  --resource-group $RG \
  --pipeline-name PL_NYCTAXI_DAILY_FORECAST \
  --parameters year=2024 data_mode=production \
  period_start=2024-01-01 period_end=2024-12-31
```

**Monitor:**
```bash
# Ambil run ID dari output di atas
RUN_ID=<run_id_dari_output>

# Cek status
az datafactory pipeline get-runs \
  --factory-name $DF \
  --resource-group $RG \
  --pipeline-run-id $RUN_ID
```

**Durasi estimasi:**
- Bronze landing: ~5 menit (download TLC parquet, Socrata CSV)
- Synapse Silver: ~10 menit (Spark processing)
- Synapse Gold: ~5 menit
- Azure ML Batch: ~30-60 menit (training GRU)
- Total: **~1-2 jam** untuk full backfill

---

## Tahap 7 — Commit & Push ke GitHub (CI)

```bash
cd "D:/Kuliah/Semester5/TeknologiCloud/prj/CI-CD"

# 1. Commit semua perubahan
# (Jika belum commit — lihat ringkasan di bawah)
git add -A
git commit -m "Fix all findings: ADF assets, ML training protocol, CI hardening"

# 2. Push ke main
git push origin main
```

**File yang di-commit:**
- **Modified (26 file):** `README.md`, `ml/forecast_corporate.py`, `azureml/deployment.yml`, `src/*`, `tests/*`, dll.
- **New (10 file):** `.amlignore`, `.github/workflows/ci.yml`, `.github/workflows/deploy.yml`, `adf/` (16 dataset + 5 linked service + deploy.sh + README), `azureml/` (4 component.yml + pipeline.yml + pipeline_component.yml + batch_endpoint.yml + deployment.yml + env.yml), `synapse/NB_NYCTAXI_SILVER.ipynb`, `synapse/NB_NYCTAXI_GOLD.ipynb`, `tests/unit/test_adf_assets.py`, `tests/unit/test_hardening_matrix.py`

**CI GitHub Actions akan:**
1. Checkout repo
2. Setup Python 3.12 + install deps
3. Flake8 lint → compile → unit test → integration test → local fixture
4. Jika semua hijau → CI pass ✅

---

## Tahap 8 — Verifikasi End-to-End

### A. Cek Azure ML Model Registry
```bash
az ml model list --resource-group $RG --workspace $WS --query "[?starts_with(name, 'nyc_taxi_forecast')]"
```
Harus muncul versi `v1.0` (atau `v1.1` jika retrain sudah jalan).

### B. Cek Azure Function
```bash
# Ambil URL Function dari Azure Portal atau:
az functionapp show --name <function-app-name> --resource-group $RG --query defaultHostName -o tsv

# Smoke test
curl https://<function-app-name>.azurewebsites.net/api/health
curl https://<function-app-name>.azurewebsites.net/api/forecast?vendorid=1&horizon_days=14
curl https://<function-app-name>.azurewebsites.net/api/routes
curl https://<function-app-name>.azurewebsites.net/api/demand?date=2024-06-15
```

### C. Cek ADLS Gen2
```bash
# Verifikasi data baru ada
az storage blob list -c nyc-taxi-data --pattern "gold/published/runs/" --recursive --output table
az storage blob list -c nyc-taxi-data --pattern "silver/" --recursive --output table
```

### D. Cek GitHub CI
Buka `https://github.com/<your-username>/<repo>/actions` — harus hijau.

---

## Tahap 9 — Observability, Cost Guard, dan Rollback

Deployment CI menyimpan:
- build manifest dari commit yang diuji;
- package Azure Function dan Web UI;
- hash lockfile;
- deployment manifest berisi endpoint, environment, deployment, dan commit SHA;
- artifact deployment selama 90 hari.

Azure ML compute `cpu-cluster-nyctaxi` dikonfigurasi minimum 0 instance dan scale-down setelah 120 detik idle. Setelah
deployment, verifikasi kondisi cluster:

```bash
az ml compute show \
  --name cpu-cluster-nyctaxi \
  --resource-group "$RG" \
  --workspace-name "$WS"
```

Untuk rollback Function, unduh artifact deployment commit sebelumnya lalu deploy ulang package dari manifest:

```bash
az functionapp deployment source config-zip \
  --resource-group "$RG" \
  --name "$FUNC_APP_NAME" \
  --src nyctaxi_func.zip \
  --build-remote true \
  --timeout 600
```

Untuk rollback Azure ML, pertahankan deployment lama dan ubah default kembali ke deployment lama setelah verifikasi:

```bash
az ml batch-deployment set-default \
  --endpoint-name nyctaxi-daily-forecast-batch \
  --name <DEPLOYMENT_LAMA> \
  --resource-group "$RG" \
  --workspace-name "$WS"
```

Gunakan GitHub Step Summary dan artifact `nyctaxi-deployment-<commit-sha>` sebagai bukti release. Monitoring Azure
ML job, ADF run, dan Azure Function harus dihubungkan ke Application Insights/Log Analytics serta alarm budget secara
terpisah untuk environment produksi.

---

## Troubleshooting

| Masalah | Solusi |
|---------|--------|
| `az ml batch-deployment create` gagal | Pastikan `deployment.yml` → `pipeline_component.yml` (bukan `pipeline.yml`) |
| ADF pipeline gagal di `Invoke_AML_Batch_Endpoint` | Cek MSI ADF punya role `AzureML Data Scientist` pada workspace |
| Synapse notebook gagal | Cek Spark pool aktif, parameter `run_id` & `bronze_root` benar |
| Azure ML training OOM | Turunkan `hidden_size` di `train_gru/component.yml` atau naikkan compute instance |
| CI lint gagal | Jalankan `.venv/Scripts/python.exe -m flake8 src tests synapse ml azureml azure_function --max-line-length=120` lokal dulu |
| `test_hardening_matrix.py` gagal | Pastikan `ci.yml` & `deploy.yml` ada di `origin/main` |

---

## Ringkasan Alur

```
Tahap 0:  Lokal test & lint hijau
Tahap 1:  Isi placeholder ADF
Tahap 2:  Hapus Silver/Gold/Published Runs/Replay Cursor
Tahap 3:  Deploy Azure ML (env, components, endpoint, deployment)
Tahap 4:  Deploy ADF (linked service, dataset, pipeline, trigger)
Tahap 5:  Setup MSI & permissions
Tahap 6:  Jalankan pipeline manual (full backfill)
Tahap 7:  Commit & push ke GitHub (CI)
Tahap 8:  Verifikasi end-to-end (ML registry, Function, ADLS, CI)
```

**Total estimasi waktu:** 2-3 jam (termasuk Azure ML training ~30-60 menit).
