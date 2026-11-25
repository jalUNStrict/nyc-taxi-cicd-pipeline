# NYC Taxi Cloud Data Pipeline & Deep Learning Ingestion (CI/CD)

Proyek pipeline otomatisasi data berskala besar dan MLOps berbasis Microsoft Azure & GitHub Actions untuk sistem prediksi tarif taksi dan deteksi kejanggalan perjalanan (NYC Yellow Taxi).

## Spesifikasi Sistem
- **Data Ingestion:** Batch ingestion terotomasi dari Socrata NYC Open Data API (25.000 baris/gelombang, total $\ge 150.000$ baris).
- **Format Kolumnar:** Konversi data mentah (CSV & JSON) ke format Apache Parquet dan Apache ORC.
- **Deep Learning & MLOps:** Multi-Layer Perceptron (MLP) dengan continuous retraining otomatis lintas 4 siklus pembaruan.
- **Serving:** Azure Functions Serverless (HTTP REST API).
- **CI/CD:** GitHub Actions dengan automated testing, OIDC Zero-Secret authentication, dan scheduler setiap 6 jam (`0 */6 * * *`).
