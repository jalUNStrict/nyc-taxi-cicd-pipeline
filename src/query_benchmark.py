"""
Parquet vs ORC Columnar Query Benchmark on identical Silver datasets and column projections.
Never queries raw CSV/JSON in production analytics paths.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.orc as orc

from src.config import BASE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Query-Benchmark")

DEFAULT_SILVER_ROOT = BASE_DIR / "data" / "silver"
BENCHMARK_COLUMNS = ["pulocationid", "pu_borough", "trip_distance", "total_amount"]


def query_parquet_file(parquet_path: Path, min_distance: float = 1.0) -> pd.DataFrame:
    """Execute columnar projection + predicate pushdown directly on Silver Parquet."""
    t0 = time.perf_counter()
    dataset = ds.dataset(parquet_path, format="parquet")
    table = dataset.to_table(
        columns=BENCHMARK_COLUMNS,
        filter=(ds.field("trip_distance") >= min_distance),
    )
    df = table.to_pandas()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(f"Parquet Query: {len(df)} rows ({len(BENCHMARK_COLUMNS)} cols) in {elapsed_ms:.2f} ms")
    return df


def query_orc_file(orc_path: Path, min_distance: float = 1.0) -> pd.DataFrame:
    """Execute equivalent columnar projection + filter directly on Silver ORC."""
    t0 = time.perf_counter()
    orc_file = orc.ORCFile(orc_path)
    table = orc_file.read(columns=BENCHMARK_COLUMNS)
    df = table.to_pandas()
    df = df[pd.to_numeric(df["trip_distance"], errors="coerce") >= min_distance].reset_index(drop=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(f"ORC Query: {len(df)} rows ({len(BENCHMARK_COLUMNS)} cols) in {elapsed_ms:.2f} ms")
    return df


def benchmark_parquet_vs_orc(silver_root: Path = DEFAULT_SILVER_ROOT, min_distance: float = 1.0) -> dict:
    pq_files = sorted((silver_root / "parquet" / "trips_enriched").glob("*.parquet"))
    orc_files = sorted((silver_root / "orc" / "trips_enriched").glob("*.orc"))
    if not pq_files or not orc_files:
        raise FileNotFoundError(
            f"Silver Parquet/ORC files not found under {silver_root}. Run `python -m src.medallion` first."
        )

    df_pq = query_parquet_file(pq_files[0], min_distance=min_distance)
    df_orc = query_orc_file(orc_files[0], min_distance=min_distance)
    if len(df_pq) != len(df_orc):
        raise RuntimeError(f"Parquet vs ORC query row mismatch: {len(df_pq)} vs {len(df_orc)}")

    return {
        "rows_matched": int(len(df_pq)),
        "columns": BENCHMARK_COLUMNS,
        "parquet_size_bytes": int(pq_files[0].stat().st_size),
        "orc_size_bytes": int(orc_files[0].stat().st_size),
    }


def main() -> None:
    try:
        res = benchmark_parquet_vs_orc()
    except FileNotFoundError as exc:
        # A benchmark that "passes" without any data is a false green: fail loudly instead.
        logger.error(str(exc))
        raise SystemExit(1) from exc
    print(res)


if __name__ == "__main__":
    main()
