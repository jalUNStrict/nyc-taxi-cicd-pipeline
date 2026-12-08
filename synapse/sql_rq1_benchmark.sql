-- ============================================================================
-- Azure Synapse Built-in Serverless SQL Pool (syn-nyctaxi-ea)
-- Purpose: RQ1 Storage & I/O Format Benchmark (Silver Parquet vs Delta)
--          and Gold Forecasting & Analytics Semantic Views.
--
-- Technical Notes:
-- - Serverless SQL supports PARQUET and DELTA (does NOT support ORC).
-- - Raw Bronze CSV/JSON files are NOT queried directly here.
-- - ORC vs Parquet vs Delta comparison is executed via Synapse Spark
--   (`gold/spark_format_benchmark/`).
-- ============================================================================

IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi_silver')
BEGIN
    CREATE DATABASE db_nyctaxi_silver COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

IF NOT EXISTS (SELECT * FROM sys.databases WHERE name = 'db_nyctaxi_gold')
BEGIN
    CREATE DATABASE db_nyctaxi_gold COLLATE Latin1_General_100_BIN2_UTF8;
END;
GO

-- -------------------------------------------------------
-- Silver Views (Parquet & Delta)
-- -------------------------------------------------------
USE db_nyctaxi_silver;
GO

CREATE OR ALTER VIEW dbo.vw_silver_trips_parquet AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/parquet/trips_enriched/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_silver_trips_delta AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/delta/trips_enriched/',
    FORMAT = 'DELTA'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_silver_zones_lookup AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/parquet/zones_lookup/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

-- -------------------------------------------------------
-- Gold Views (Daily Forecasting, Routes, Demand & Model Diagnostics)
-- -------------------------------------------------------
USE db_nyctaxi_gold;
GO

CREATE OR ALTER VIEW dbo.vw_gold_daily_corporate_argo AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/daily_corporate_argo/*.parquet',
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

CREATE OR ALTER VIEW dbo.vw_gold_route_daily_demand AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/route_daily_demand/*.parquet',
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

CREATE OR ALTER VIEW dbo.vw_gold_corporate_forecast AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/published/latest/corporate_forecast/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_retraining_history AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/published/latest/retraining_history/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_model_diagnostics AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/published/latest/model_diagnostics/*.parquet',
    FORMAT = 'PARQUET'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_daily_corporate_argo_delta AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/delta/daily_corporate_argo/',
    FORMAT = 'DELTA'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_od_route_summary_delta AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/delta/od_route_summary/',
    FORMAT = 'DELTA'
) AS r;
GO

CREATE OR ALTER VIEW dbo.vw_gold_hourly_demand_delta AS
SELECT *
FROM OPENROWSET(
    BULK 'https://nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/delta/hourly_demand/',
    FORMAT = 'DELTA'
) AS r;
GO

-- ============================================================================
-- RQ1 Serverless SQL Benchmark Queries (Column Pruning & Predicate Pushdown)
-- ============================================================================

-- Query 1A: Silver Parquet (Revenue & Orders by Pickup Zone)
SELECT
    pulocationid,
    COUNT(*) AS total_orders,
    ROUND(SUM(CASE WHEN revenue_observed = 1 THEN total_amount ELSE 0 END), 2) AS total_revenue
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE is_valid_order = 1
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- Query 1B: Silver Delta Lake
SELECT
    pulocationid,
    COUNT(*) AS total_orders,
    ROUND(SUM(CASE WHEN revenue_observed = 1 THEN total_amount ELSE 0 END), 2) AS total_revenue
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE is_valid_order = 1
GROUP BY pulocationid
ORDER BY total_revenue DESC;

-- Query 2A: Silver Parquet (Hourly Demand & Valid Distance)
SELECT
    pickup_hour,
    COUNT(*) AS total_orders,
    ROUND(AVG(CASE WHEN distance_observed = 1 THEN trip_distance END), 2) AS avg_distance_miles
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE is_valid_order = 1
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- Query 2B: Silver Delta Lake
SELECT
    pickup_hour,
    COUNT(*) AS total_orders,
    ROUND(AVG(CASE WHEN distance_observed = 1 THEN trip_distance END), 2) AS avg_distance_miles
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE is_valid_order = 1
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- Query 3A: Silver Parquet (Airport Zones + Distance > 10 mi)
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips
FROM db_nyctaxi_silver.dbo.vw_silver_trips_parquet
WHERE pulocationid IN (1, 132, 138) AND distance_observed = 1 AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;

-- Query 3B: Silver Delta Lake
SELECT
    pulocationid,
    dolocationid,
    COUNT(*) AS airport_long_trips
FROM db_nyctaxi_silver.dbo.vw_silver_trips_delta
WHERE pulocationid IN (1, 132, 138) AND distance_observed = 1 AND trip_distance > 10.0
GROUP BY pulocationid, dolocationid
ORDER BY airport_long_trips DESC;
