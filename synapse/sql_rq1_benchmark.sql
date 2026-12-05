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

-- -------------------------------------------------------
-- 1. Buat Tiga Database Khusus per Layer dengan Collation UTF-8
-- -------------------------------------------------------

-- A. Database Bronze (raw CSV/JSON landing zone)
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi_bronze')
BEGIN
    CREATE DATABASE db_nyctaxi_bronze COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

-- B. Database Silver (cleaned/enriched Parquet & Delta)
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi_silver')
BEGIN
    CREATE DATABASE db_nyctaxi_silver COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

-- C. Database Gold (aggregates & ML outputs untuk Power BI / MLOps)
IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi_gold')
BEGIN
    CREATE DATABASE db_nyctaxi_gold COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

-- -------------------------------------------------------
-- 2. Views Lapisan Bronze (RAW CSV Sampel Benchmark RQ1)
-- -------------------------------------------------------

USE db_nyctaxi_bronze;
GO

CREATE OR ALTER VIEW dbo.vw_bronze_trips_csv AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/raw/trips_benchmark_csv/*.csv',
    FORMAT = 'CSV',
    PARSER_VERSION = '2.0',
    HEADER_ROW = TRUE
) AS r;
GO

-- -------------------------------------------------------
-- 3. Views Lapisan Silver (Parquet & Delta) di db_nyctaxi_silver
-- -------------------------------------------------------

USE db_nyctaxi_silver;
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

-- -------------------------------------------------------
-- 4. Views Lapisan Gold (di db_nyctaxi_gold) untuk Power BI
-- -------------------------------------------------------

USE db_nyctaxi_gold;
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

-- F. Views Gold Baru: Corporate Argo Harian, Forecasting per Argo, OD Rute Rame/Sepi & Permintaan Jam
CREATE OR ALTER VIEW dbo.vw_gold_daily_corporate_argo AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/daily_corporate_argo/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_corporate_forecast AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/corporate_forecast/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_od_route_summary AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/od_route_summary/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_hourly_demand AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/hourly_demand/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

-- ============================================================================
-- 5. Tiga Kueri Benchmark Identik untuk RQ1
--    Jalankan tiap blok secara terpisah, lalu catat dari tab Messages /
--    Monitor -> SQL Requests:
--    1) Total size of data scanned / Data Processed (MB)
--    2) Execution time / Duration (detik)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- QUERY 1: Agregasi Pendapatan & Rata-rata Tarif per Zona/Pickup
-- (Menguji Column Pruning: hanya membaca 4 kolom dari 19-40 kolom)
-- ----------------------------------------------------------------------------
-- 1A. Raw CSV (Bronze Benchmark Sampel)
SELECT
    TRY_CAST(pulocationid AS INT) AS pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(TRY_CAST(fare_amount AS FLOAT)), 2) AS avg_fare,
    ROUND(SUM(TRY_CAST(total_amount AS FLOAT)), 2) AS total_revenue
FROM db_nyctaxi_bronze.dbo.vw_bronze_trips_csv
WHERE TRY_CAST(fare_amount AS FLOAT) >= 0 AND TRY_CAST(trip_distance AS FLOAT) > 0
GROUP BY TRY_CAST(pulocationid AS INT)
ORDER BY total_revenue DESC;

-- 1B. Silver Parquet (Snappy)
SELECT
    pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- 1C. Silver Delta Lake
SELECT
    pulocationid,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare,
    ROUND(SUM(total_amount), 2) AS total_revenue
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- ----------------------------------------------------------------------------
-- QUERY 2: Profil Tarif & Jarak Berdasarkan Jam Penjemputan
-- (Menguji Ekstraksi Temporal & Komputasi Kolom Numerik)
-- ----------------------------------------------------------------------------
-- 2A. Raw CSV (Bronze Benchmark Sampel)
SELECT
    DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2)) AS pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(TRY_CAST(trip_distance AS FLOAT)), 2) AS avg_distance,
    ROUND(AVG(TRY_CAST(fare_amount AS FLOAT)), 2) AS avg_fare
FROM db_nyctaxi_bronze.dbo.vw_bronze_trips_csv
WHERE TRY_CAST(fare_amount AS FLOAT) >= 0 AND TRY_CAST(trip_distance AS FLOAT) > 0
GROUP BY DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2))
ORDER BY pickup_hour;

-- 2B. Silver Parquet (Snappy)
SELECT
    DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2)) AS pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(trip_distance), 2) AS avg_distance,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY DATEPART(HOUR, TRY_CAST(tpep_pickup_datetime AS DATETIME2))
ORDER BY pickup_hour;

-- 2C. Silver Delta Lake
SELECT
    pickup_hour,
    COUNT(*) AS trips,
    ROUND(AVG(trip_distance), 2) AS avg_distance,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE fare_amount >= 0 AND trip_distance > 0
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- ----------------------------------------------------------------------------
-- QUERY 3: Filter Selektif Zona Bandara (JFK=132, LGA=138, EWR=1) & Jarak > 10 mil
-- (Menguji Predicate Pushdown + Column Pruning)
-- ----------------------------------------------------------------------------
-- 3A. Raw CSV (Bronze Benchmark Sampel)
SELECT
    TRY_CAST(pulocationid AS INT) AS pulocationid,
    TRY_CAST(dolocationid AS INT) AS dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(TRY_CAST(fare_amount AS FLOAT)), 2) AS avg_fare
FROM db_nyctaxi_bronze.dbo.vw_bronze_trips_csv
WHERE TRY_CAST(pulocationid AS INT) IN (1, 132, 138)
  AND TRY_CAST(trip_distance AS FLOAT) > 10.0
GROUP BY TRY_CAST(pulocationid AS INT), TRY_CAST(dolocationid AS INT)
ORDER BY airport_long_trips DESC;

-- 3B. Silver Parquet (Snappy)
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE pulocationid IN (1, 132, 138) AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;

-- 3C. Silver Delta Lake
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE pulocationid IN (1, 132, 138) AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;