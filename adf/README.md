# Azure Data Factory Reference Definitions

Isi folder `adf/` adalah definisi aset ADF dalam format native ADF Studio
(`{ "name": ..., "properties": { ... } }`), sehingga bisa di-deploy ulang tanpa
menggambar ulang di portal:

| Folder | Isi |
| --- | --- |
| `pipeline/` | `PL_NYCTAXI_DAILY_FORECAST` (`concurrency = 1`, dependency `Succeeded` berurutan) |
| `trigger/` | `TR_NYCTAXI_DAILY_FORECAST` — satu-satunya penjadwal; tidak ada cron di GitHub Actions maupun Azure ML |
| `dataset/` | 16 dataset yang direferensikan pipeline (`DS_ADLS_*`, `DS_HTTP_*`, `DS_AML_BLOB_OUTPUT`) |
| `linked_service/` | 5 linked service (`LS_*`) dengan autentikasi managed identity |

Konsistensi antara pipeline, dataset, dan linked service dijaga oleh
`tests/unit/test_adf_assets.py`: test gagal jika ada dataset yang direferensikan
tapi filenya tidak ada, parameter yang dipassing tidak dideklarasikan, atau tipe
location tidak cocok dengan tipe linked service.

## Nilai yang Harus Diisi Sebelum Deploy

| Lokasi | Placeholder | Cara mendapatkan nilai |
| --- | --- | --- |
| `linked_service/LS_SYNAPSE_NYCTAXI.json` | `<SUBSCRIPTION_ID>`, `<RESOURCE_GROUP>` | `az synapse workspace show --name syn-nyctaxi-ea --query id -o tsv` |
| `dataset/DS_AML_BLOB_OUTPUT.json` | `<WORKSPACE_BLOB_CONTAINER_ID>` | `az ml datastore show --name workspaceblobstore --query container_name -o tsv` |
| `linked_service/LS_AML_WORKSPACEBLOB.json` | `serviceEndpoint` bila workspace memakai akun storage lain | `az ml datastore show --name workspaceblobstore --query account_name -o tsv` |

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
`az datafactory ... --properties @file`), membuat kelima linked service, 16
dataset, pipeline, lalu trigger. Jalankan `DRY_RUN=1 ./adf/deploy.sh` untuk
melihat perintah yang akan dieksekusi tanpa memanggil `az`.

## Izin Managed Identity ADF

- **Storage Blob Data Contributor** pada ADLS Gen2 `nyctaxil0224` dan pada blob
  container workspace ML (`workspaceblobstore`).
- **AzureML Data Scientist** (atau Contributor) pada workspace ML, agar WebActivity
  bisa memanggil batch endpoint (`https://ml.azure.com`) dan polling job
  (`https://management.azure.com`).
- **Synapse Artifacts User** pada workspace Synapse agar `SynapseNotebook` activity
  bisa menjalankan `NB_NYCTAXI_SILVER` dan `NB_NYCTAXI_GOLD`.

