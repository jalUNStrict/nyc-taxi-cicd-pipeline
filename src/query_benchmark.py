import logging
import time
from pathlib import Path
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.orc as orc

from src.config import PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Query-Benchmark")


def query_parquet_file(parquet_path: Path, min_fare: float = 15.0) -> pd.DataFrame:
    """
    Executes analytical query directly on Apache Parquet file using Column Projection
    and Predicate Pushdown (Scan Less, Read Less).
    """
    logger.info(f"Querying Parquet file directly: {parquet_path}")
    t0 = time.time()

    # Column Pruning: only scan 4 columns out of 28!
    columns = ["pulocationid", "pu_borough", "trip_distance", "fare_amount"]

    # Predicate Pushdown: filter rows directly in file storage metadata
    dataset = ds.dataset(parquet_path, format="parquet")
    table = dataset.to_table(
        columns=columns,
        filter=(ds.field("fare_amount") >= min_fare),
    )
    df = table.to_pandas()
    elapsed = time.time() - t0

    logger.info(
        f"Parquet Query: retrieved {len(df)} rows with columns {columns} in {elapsed * 1000:.2f} ms"
    )
    return df


def query_orc_file(orc_path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """
    Executes analytical query directly on Apache ORC file using PyArrow ORC reader.
    """
    logger.info(f"Querying ORC file directly: {orc_path}")
    t0 = time.time()

    if columns is None:
        columns = ["pulocationid", "trip_distance", "fare_amount", "trip_duration_minutes"]

    orc_file = orc.ORCFile(orc_path)
    table = orc_file.read(columns=columns)
    df = table.to_pandas()
    elapsed = time.time() - t0

    logger.info(
        f"ORC Query: retrieved {len(df)} rows with {len(columns)} columns in {elapsed * 1000:.2f} ms"
    )
    return df


def main():
    # Find latest trips_enriched parquet and orc files in processed directory sorted by modification time
    parquet_files = sorted(
        PROCESSED_DATA_DIR.rglob("*trips_enriched*.parquet"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    orc_files = sorted(
        PROCESSED_DATA_DIR.rglob("*trips_enriched*.orc"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not parquet_files or not orc_files:
        logger.warning("No Parquet/ORC files found yet. Run `python -m src.pipeline` first.")
        return

    sample_parquet = parquet_files[0]
    sample_orc = orc_files[0]

    print("\n" + "=" * 60)
    print("BENCHMARK QUERY LANGSUNG PADA FORMAT KOLUMNAR (PARQUET & ORC)")
    print("=" * 60)

    # 1. Query Parquet
    df_parquet = query_parquet_file(sample_parquet, min_fare=10.0)
    print("\n[Hasil Kueri Parquet - 5 Baris Pertama]:")
    print(df_parquet.head())

    # 2. Query ORC
    df_orc = query_orc_file(sample_orc)
    print("\n[Hasil Kueri ORC - 5 Baris Pertama]:")
    print(df_orc.head())
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
