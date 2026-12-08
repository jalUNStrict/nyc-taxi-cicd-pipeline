# Azure Data Factory Reference Definitions

Isi folder `adf/` adalah definisi aset ADF dalam format native ADF Studio
(`{ "name": ..., "properties": { ... } }`), sehingga bisa di-deploy ulang tanpa
menggambar ulang di portal:

| Folder | Isi |
| --- | --- |
| `pipeline/` | `PL_NYCTAXI_DAILY_FORECAST` (`concurrency = 1`, dependency `Succeeded` berurutan) |
| `trigger/` | `trigger_adf` — satu-satunya penjadwal; tidak ada cron di GitHub Actions maupun Azure ML |
| `dataset/` | 24 dataset yang direferensikan pipeline (`DS_ADLS_*`, `DS_HTTP_*`, `DS_AML_BLOB_OUTPUT`) |
| `linked_service/` | 5 linked service (`LS_*`) dengan autentikasi managed identity |

Konsistensi antara pipeline, dataset, dan linked service dijaga oleh
`tests/unit/test_adf_assets.py`: test gagal jika ada dataset yang direferensikan
tapi filenya tidak ada, parameter yang dipassing tidak dideklarasikan, atau tipe
location tidak cocok dengan tipe linked service.

## Nilai & Prasyarat Deployment

Sebelum menjalankan `adf/deploy.sh` atau workflow `.github/workflows/deploy.yml`:

| Variabel / Placeholder | Sumber / Cara Mendapatkan Nilai |
| --- | --- |
| `AZURE_SUBSCRIPTION_ID` | `az account show --query id -o tsv` |
| `AZURE_RESOURCE_GROUP` (`RG`) | Nama Resource Group target (mis. `Project-NYC-Taxi`) |
| `AZURE_ML_WORKSPACE` (`ml-nyctaxi-ea`) | Nama Azure ML workspace aktual di RG |
| `WORKSPACE_BLOB_CONTAINER_ID` | ID setelah prefix `azureml-blobstore-` dari `az ml datastore show --name workspaceblobstore -g <RG> -w <WS> --query container_name -o tsv` |
| `AML_WORKSPACE_STORAGE_ACCOUNT` | Nama storage account default ML (`mlnyctaxiea8783146751`) dari `az ml datastore show --name workspaceblobstore -g <RG> -w <WS> --query account_name -o tsv` |
| `AZURE_DATA_FACTORY_NAME` (`DF`) | Wajib tersedia di GitHub Variables (`adf-nyctaxi-ea`); deploy gagal jika kosong |

| Lokasi | Placeholder | Cara mendapatkan nilai |
| --- | --- | --- |
| `linked_service/LS_SYNAPSE_NYCTAXI.json` | `{{AZURE_SUBSCRIPTION_ID}}`, `{{AZURE_RESOURCE_GROUP}}` | `az synapse workspace show --name syn-nyctaxi-ea --query id -o tsv` |
| `pipeline/PL_NYCTAXI_DAILY_FORECAST.json` | `{{AZURE_SUBSCRIPTION_ID}}`, `{{AZURE_RESOURCE_GROUP}}`, `{{AZURE_ML_WORKSPACE}}` | ID subscription, RG, dan workspace Azure ML (`ml-nyctaxi-ea`) |
| `dataset/DS_AML_BLOB_OUTPUT.json` | `{{WORKSPACE_BLOB_CONTAINER_ID}}` | `az ml datastore show --name workspaceblobstore --query container_name -o tsv` |
| `linked_service/LS_AML_WORKSPACEBLOB.json` | `{{AML_WORKSPACE_STORAGE_ACCOUNT}}` | `az ml datastore show --name workspaceblobstore --query account_name -o tsv` |

Prasyarat infrastruktur sebelum pipeline dijalankan:
1. Datastore `adls_nyctaxi` (didefinisikan di `azureml/datastore_adls.yml`) tersedia di `ml-nyctaxi-ea`.
2. Compute `cpu-cluster-nyctaxi` (`azureml/compute/cpu-cluster.yml`) memiliki `system_assigned` Managed Identity.
3. Seluruh RBAC lintas resource terpasang (Managed Identity ADF, Azure ML Workspace, Compute Cluster, Synapse RBAC, Function App, serta Service Principal CI/CD).

Path internal dataset mengikuti apa yang benar-benar dibaca notebook Synapse
(`synapse/NB_NYCTAXI_SILVER.ipynb`):

```
{bronze_root}/tlc_trips/year=YYYY/month=MM/yellow_tripdata_YYYY-MM.parquet   <- DS_ADLS_BRONZE_TLC
{bronze_root}/socrata_csv/run_id=<run_id>/batch=0001/trips_raw.csv           <- DS_ADLS_BRONZE_SOCRATA_CSV
{bronze_root}/zones/zones_raw.json                                           <- DS_ADLS_BRONZE_ZONES
```

`DS_ADLS_PUBLISHED_RUN` sengaja tidak punya `fileName`: Copy activity untuk
staging output Azure ML menyalin seluruh isi folder ke
`gold/published/runs/<run_id>/` (`analytics_snapshot.json`,
`updated_registry_state.json`, `latest_pointer.json`).

## Deploy

```bash
RG=<resource-group> DF=<factory-name> ./adf/deploy.sh
```

`deploy.sh` membuang wrapper `name`/`properties` (bentuk yang diharapkan
`az datafactory ... --properties @file`), lalu membuat kelima linked service, 24
dataset, pipeline, dan trigger dalam keadaan `Stopped` (`START_TRIGGER=0`). Jika `AZURE_ML_WORKSPACE` di-set dan Azure CLI terautentikasi, `deploy.sh` mencoba me-resolve `AML_WORKSPACE_STORAGE_ACCOUNT` dan `WORKSPACE_BLOB_CONTAINER_ID` secara otomatis dari `workspaceblobstore`. Jalankan `DRY_RUN=1` untuk mencetak perintah tanpa memanggil `az`.

## Izin Managed Identity ADF

- **Storage Blob Data Contributor** pada ADLS Gen2 `nyctaxil0224` dan **Storage Blob Data Contributor** (atau Reader) pada storage account workspace ML (`mlnyctaxiea8783146751` / `workspaceblobstore`).
- **AzureML Data Scientist** pada workspace ML (`ml-nyctaxi-ea`), agar WebActivity
  bisa memanggil batch endpoint (`https://ml.azure.com`) dan polling/list job
  (`https://management.azure.com`).
- **Synapse Artifact User** (atau **Synapse Contributor**) di Synapse RBAC workspace `syn-nyctaxi-ea` agar `SynapseNotebook` activity
  bisa menjalankan `NB_NYCTAXI_BRONZE_GATE`, `NB_NYCTAXI_SILVER`, `NB_NYCTAXI_GOLD`, dan `NB_NYCTAXI_COMMIT_CURSOR`.

