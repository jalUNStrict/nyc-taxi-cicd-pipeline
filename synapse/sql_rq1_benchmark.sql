-- ============================================================================
-- Azure Synapse Built-in Serverless SQL Pool (syn-nyctaxi-ea)
-- Tujuan: Menjawab RQ1 (Perbandingan Efisiensi Format Penyimpanan & I/O)
--         serta menyediakan Semantic Views untuk Power BI (Gold Layer).
--
-- Catatan Teknis:
-- Serverless SQL mendukung CSV, PARQUET, dan DELTA (tidak mendukung ORC).
-- Metrik format ORC (ukuran MB, % kompresi, latensi Spark) dicatat dari
-- Synapse Spark (`gold/spark_format_benchmark/`), sedangkan Serverless SQL
-- mencatat metrik `Data Processed (MB)` dan `Duration (s)` untuk:
-- Raw CSV vs Silver Parquet vs Silver Delta Lake.
-- ============================================================================

-- 1. Buat Database Khusus dengan Collation UTF-8 untuk Performa Parquet/Delta
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi')
BEGIN
    CREATE DATABASE db_nyctaxi COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

USE db_nyctaxi;
GO

-- ============================================================================
-- 2. Views Lapisan Bronze, Silver (Parquet & Delta), dan Gold
-- ============================================================================

-- A. View Bronze Raw CSV (6 gelombang = 150.000 baris mentah)
CREATE OR ALTER VIEW dbo.vw_bronze_trips_csv AS
SELECT
    r.filepath(1) AS batch_id,
    r.vendorid,
    r.tpep_pickup_datetime,
    r.tpep_dropoff_datetime,
    r.passenger_count,
    r.trip_distance,
    r.ratecodeid,
    r.store_and_fwd_flag,
    r.pulocationid,
    r.dolocationid,
    r.payment_type,
    r.fare_amount,
    r.extra,
    r.mta_tax,
    r.tip_amount,
    r.tolls_amount,
    r.improvement_surcharge,
    r.total_amount,
    r.congestion_surcharge,
    r.airport_fee
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/raw/trips/batch=*/trips_raw.csv',
    FORMAT = 'CSV',
    PARSER_VERSION = '2.0',
    HEADER_ROW = TRUE
) WITH (
    vendorid INT,
    tpep_pickup_datetime VARCHAR(40),
    tpep_dropoff_datetime VARCHAR(40),
    passenger_count FLOAT,
    trip_distance FLOAT,
    ratecodeid FLOAT,
    store_and_fwd_flag VARCHAR(10),
    pulocationid INT,
    dolocationid INT,
    payment_type INT,
    fare_amount FLOAT,
    extra FLOAT,
    mta_tax FLOAT,
    tip_amount FLOAT,
    tolls_amount FLOAT,
    improvement_surcharge FLOAT,
    total_amount FLOAT,
    congestion_surcharge FLOAT,
    airport_fee FLOAT
) AS r;
GO

-- B. View Silver Parquet (Snappy, hasil kurasi Spark)
CREATE OR ALTER VIEW dbo.vw_silver_trips_parquet AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/parquet/trips_enriched/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

-- C. View Silver Delta Lake (hasil MERGE INTO Spark)
CREATE OR ALTER VIEW dbo.vw_silver_trips_delta AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/delta/trips_enriched/',
    FORMAT = 'DELTA'
) AS r;
GO

-- D. Views Gold Layer untuk Power BI (Import Mode)
CREATE OR ALTER VIEW dbo.vw_gold_zone_summary AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/zone_summary/parquet/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_ml_features AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/ml_features/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

-- E. Views Gold MLOps & Anomaly Logs untuk Power BI (Langkah 6)
CREATE OR ALTER VIEW dbo.vw_gold_retraining_metrics AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/retraining_metrics/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_feature_importance AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/feature_importance/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_subgroup_metrics AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/subgroup_metrics/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_anomaly_logs AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/anomaly_logs/batch/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

-- ============================================================================
-- 3. Tiga Kueri Benchmark Identik untuk RQ1
--    Jalankan tiap blok secara terpisah, lalu catat dari tab Messages /
--    Monitor -> SQL Requests:
--    1) Total size of data scanned / Data Processed (MB)
--    2) Execution time / Duration (detik)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- QUERY 1: Agregasi Pendapatan & Rata-rata Tarif per Zona/Pickup
-- (Menguji Column Pruning: hanya membaca 4 kolom dari 19-40 kolom)
-- ----------------------------------------------------------------------------
-- 1A. Raw CSV
SELECT
    pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM dbo.vw_bronze_trips_csv
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- 1B. Silver Parquet
SELECT
    pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM dbo.vw_silver_trips_parquet
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- 1C. Silver Delta Lake
SELECT
    pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM dbo.vw_silver_trips_delta
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- ----------------------------------------------------------------------------
-- QUERY 2: Profil Tarif & Jarak Berdasarkan Jam Penjemputan
-- (Menguji Ekstraksi Temporal & Komputasi Kolom Numerik)
-- ----------------------------------------------------------------------------
-- 2A. Raw CSV
SELECT
    DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2)) AS pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(trip_distance), 2) AS avg_distance,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_bronze_trips_csv
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2))
ORDER BY pickup_hour;

-- 2B. Silver Parquet
SELECT
    pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(trip_distance), 2) AS avg_distance,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_silver_trips_parquet
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- 2C. Silver Delta Lake
SELECT
    pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(trip_distance), 2) AS avg_distance,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_silver_trips_delta
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- ----------------------------------------------------------------------------
-- QUERY 3: Filter Selektif Zona Bandara (JFK=132, LGA=138, EWR=1) & Jarak > 10 mil
-- (Menguji Predicate Pushdown + Column Pruning)
-- ----------------------------------------------------------------------------
-- 3A. Raw CSV
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_bronze_trips_csv
WHERE pulocationid IN (1, 132, 138) AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;

-- 3B. Silver Parquet
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_silver_trips_parquet
WHERE pulocationid IN (1, 132, 138) AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;

-- 3C. Silver Delta Lake
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM dbo.vw_silver_trips_delta
WHERE pulocationid IN (1, 132, 138) AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;
