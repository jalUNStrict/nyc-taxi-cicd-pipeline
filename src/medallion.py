"""
Local Fixture & Parity Medallion Pipeline: Bronze -> Silver (Parquet, ORC, Delta) -> Gold.

Production orchestration runs in Azure Data Factory + Synapse Spark (`synapse/pyspark_silver_gold.py`).
This module implements the exact same canonical preprocessing, Silver Quality Gate, and
Gold lineage rules for local fixture runs and Pandas-vs-Spark parity tests.

Strict invariants:
- Bronze is read untouched (never cleaned before Silver).
- Socrata CSV is converted in a separate namespace (`socrata_csv_sample`), never mixed into TLC population.
- Silver writes Parquet + ORC (+ optional Delta), reads them back, and enforces the Silver Quality Gate.
- Gold reads ONLY validated Silver (never `raw/population_aggregates/`).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc
import pyarrow.parquet as pq
from deltalake import DeltaTable, write_deltalake

from src.config import (
    BASE_DIR,
    GREEN_TAXI_RAW_SUBDIR,
    MIN_SILVER_VALID_ROWS,
    RAW_COLUMN_ALIASES,
    RAW_DATA_DIR,
    REQUIRED_SILVER_COLUMNS,
)
from src.transform import (
    generate_daily_corporate_argo,
    generate_hourly_demand,
    generate_od_route_summary,
    generate_route_daily_demand,
    process_zones_lookup,
    save_silver_columnar_formats,
    enrich_trips,
)
from src.validate import (
    DataContractError,
    prepare_silver_trips,
    validate_gold_reconciliation,
    validate_silver_readback_gate,
    validate_zones_contract,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Medallion-Local-Parity")

SILVER_ROOT_DIR = BASE_DIR / "data" / "silver"
GOLD_OUT_ROOT = BASE_DIR / "data" / "gold_outputs"


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 4)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)


def _load_bronze_inputs(
    raw_dir: Path,
    year: int | None = None,
    months: list[int] | None = None,
    years: list[int] | None = None,
    year_months: list[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """
    Load raw Bronze inputs:
    1) Primary trips from `raw/tlc_trips/` (Parquet) or fallback to `raw/socrata_csv/` for offline fixture mode.
    2) Zones JSON from `raw/zones/zones_raw.json`.
    3) Optional separate Socrata CSV frame for format conversion proof when TLC Parquet is primary.
    """
    zones_path = raw_dir / "zones" / "zones_raw.json"
    if not zones_path.exists():
        raise FileNotFoundError(f"Bronze zones not found at {zones_path}")
    df_zones_raw = pd.DataFrame(json.loads(zones_path.read_text(encoding="utf-8")))

    def _collect_parquet_files(base_tlc_dir: Path) -> list[Path]:
        found_files: list[Path] = []
        if not base_tlc_dir.exists():
            return found_files
        if year_months:
            for y, m in sorted(dict.fromkeys(year_months)):
                ym_dir = base_tlc_dir / f"year={int(y)}" / f"month={int(m):02d}"
                if ym_dir.exists():
                    found_files.extend(sorted(ym_dir.glob("*.parquet")))
        elif years:
            month_tokens = {f"month={m:02d}" for m in months} if months else None
            for y in sorted(dict.fromkeys(int(v) for v in years)):
                y_dir = base_tlc_dir / f"year={y}"
                if y_dir.exists():
                    found = sorted(y_dir.rglob("*.parquet"))
                    if month_tokens:
                        found = [p for p in found if any(tok in p.parts for tok in month_tokens)]
                    found_files.extend(found)
        else:
            search_root = base_tlc_dir / f"year={year}" if year is not None else base_tlc_dir
            if search_root.exists():
                found_files = sorted(search_root.rglob("*.parquet"))
                if months:
                    month_tokens = {f"month={m:02d}" for m in months}
                    found_files = [p for p in found_files if any(tok in p.parts for tok in month_tokens)]
        return found_files

    yellow_files = _collect_parquet_files(raw_dir / "tlc_trips")
    green_files = _collect_parquet_files(raw_dir / GREEN_TAXI_RAW_SUBDIR)

    socrata_root = raw_dir / "socrata_csv"
    csv_files = sorted(socrata_root.rglob("*.csv")) if socrata_root.exists() else []

    def _read_with_source(files: list[Path], reader, taxi_type: str | None = None) -> pd.DataFrame:
        frames = []
        for path in files:
            part = reader(path)
            part.columns = [
                RAW_COLUMN_ALIASES.get(str(c).lower().strip(), str(c).lower().strip()) for c in part.columns
            ]
            if taxi_type == "green" and "airport_fee" not in part.columns:
                part["airport_fee"] = float("nan")
            if taxi_type is not None:
                part["taxi_type"] = taxi_type
            part["source_file"] = path.name
            frames.append(part)
        return pd.concat(frames, ignore_index=True)

    pq_frames: list[pd.DataFrame] = []
    if yellow_files:
        pq_frames.append(_read_with_source(yellow_files, pd.read_parquet, taxi_type="yellow"))
    if green_files:
        pq_frames.append(_read_with_source(green_files, pd.read_parquet, taxi_type="green"))

    if pq_frames:
        df_primary = pd.concat(pq_frames, ignore_index=True)
        df_socrata = _read_with_source(csv_files, pd.read_csv) if csv_files else None
        return df_primary, df_zones_raw, df_socrata

    if csv_files:
        # Fixture or CSV-only test mode
        df_primary = _read_with_source(csv_files, pd.read_csv, taxi_type="yellow")
        return df_primary, df_zones_raw, None

    raise FileNotFoundError(f"No Bronze trip files found under {raw_dir}")


def _read_back_silver_parquet(pq_dir: Path) -> pd.DataFrame:
    files = sorted(pq_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Silver Parquet output missing under {pq_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _read_back_silver_orc(orc_dir: Path) -> pd.DataFrame:
    files = sorted(orc_dir.glob("*.orc"))
    if not files:
        raise FileNotFoundError(f"Silver ORC output missing under {orc_dir}")
    return pd.concat([orc.read_table(f).to_pandas() for f in files], ignore_index=True)


def build_silver_stage(
    df_raw_trips: pd.DataFrame,
    df_zones_raw: pd.DataFrame,
    silver_root: Path = SILVER_ROOT_DIR,
    run_id: str = "local",
    valid_year: int | None = None,
    valid_months: list[int] | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    min_silver_valid_rows: int = MIN_SILVER_VALID_ROWS,
    write_delta: bool = True,
    df_socrata_csv: pd.DataFrame | None = None,
    valid_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Stage 1 (Sequential): Canonical cleaning, zone enrichment, Parquet/ORC/Delta write,
    read-back verification, and Silver Quality Gate.
    """
    validate_zones_contract(df_zones_raw)
    df_zones = process_zones_lookup(df_zones_raw)
    validate_zones_contract(df_zones)

    df_clean, quality_report = prepare_silver_trips(
        df_raw_trips,
        run_id=run_id,
        valid_year=valid_year,
        valid_years=valid_years,
        valid_months=valid_months,
        period_start=period_start,
        period_end=period_end,
    )
    df_silver = enrich_trips(df_clean, df_zones)
    df_silver = df_silver[REQUIRED_SILVER_COLUMNS].copy()

    pq_dir = silver_root / "parquet" / "trips_enriched"
    orc_dir = silver_root / "orc" / "trips_enriched"
    delta_dir = silver_root / "delta" / "trips_enriched"
    for d in (pq_dir, orc_dir, delta_dir):
        if d.exists():
            shutil.rmtree(d)

    write_stats = save_silver_columnar_formats(df_silver, silver_root=silver_root, dataset_name="trips_enriched")

    # Write Zones Lookup to Parquet & ORC as well
    zones_pq_dir = silver_root / "parquet" / "zones_lookup"
    zones_orc_dir = silver_root / "orc" / "zones_lookup"
    zones_pq_dir.mkdir(parents=True, exist_ok=True)
    zones_orc_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df_zones, preserve_index=False), zones_pq_dir / "zones_lookup.parquet")
    orc.write_table(pa.Table.from_pandas(df_zones, preserve_index=False), zones_orc_dir / "zones_lookup.orc")

    # Optional separate Socrata CSV conversion namespace (never mixed into main trips_enriched)
    socrata_stats = None
    if df_socrata_csv is not None and not df_socrata_csv.empty:
        soc_clean, _ = prepare_silver_trips(df_socrata_csv, run_id=run_id, source_file="socrata_csv")
        soc_silver = enrich_trips(soc_clean, df_zones)[REQUIRED_SILVER_COLUMNS].copy()
        socrata_stats = save_silver_columnar_formats(
            soc_silver, silver_root=silver_root, dataset_name="socrata_csv_sample"
        )

    delta_readback = None
    if write_delta:
        delta_dir.mkdir(parents=True, exist_ok=True)
        delta_df = df_silver.copy()
        for col in delta_df.select_dtypes(include=["datetime64", "datetimetz"]).columns:
            delta_df[col] = pd.to_datetime(delta_df[col], utc=True)
        write_deltalake(str(delta_dir), delta_df, mode="overwrite")
        dt_tbl = DeltaTable(str(delta_dir))
        dt_tbl.optimize.compact()
        delta_readback = dt_tbl.to_pyarrow_table().to_pandas()

    # Mandatory Read-back Quality Gate
    pq_readback = _read_back_silver_parquet(pq_dir)
    orc_readback = _read_back_silver_orc(orc_dir)
    gate = validate_silver_readback_gate(
        parquet_df=pq_readback,
        orc_df=orc_readback,
        delta_df=delta_readback,
        min_distinct_trips=min_silver_valid_rows,
    )

    silver_manifest = {
        "run_id": str(run_id),
        "silver_status": gate["silver_status"],
        "silver_valid_trip_rows": int(len(pq_readback)),
        "silver_distinct_trip_rows": gate["silver_distinct_trip_rows"],
        "parquet_row_count": gate["parquet_row_count"],
        "orc_row_count": gate["orc_row_count"],
        "delta_row_count": gate["delta_row_count"],
        "date_min": str(pq_readback["pickup_date"].min()),
        "date_max": str(pq_readback["pickup_date"].max()),
        "quality_report": quality_report,
        "write_stats": write_stats,
        "socrata_conversion_stats": socrata_stats,
        "parquet_path": str(pq_dir),
        "orc_path": str(orc_dir),
        "delta_path": str(delta_dir) if write_delta else None,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = silver_root / "silver_manifest.json"
    manifest_path.write_text(json.dumps(silver_manifest, indent=2), encoding="utf-8")
    logger.info(
        f"[Silver Gate PASSED] run_id={run_id} | distinct_trips={gate['silver_distinct_trip_rows']:,} "
        f"| Parquet==ORC=={gate['parquet_row_count']:,}"
    )
    return pq_readback, df_zones, silver_manifest


def _build_format_benchmark(silver_root: Path, gold_root: Path) -> pd.DataFrame:
    pq_file = silver_root / "parquet" / "trips_enriched" / "trips_enriched.parquet"
    orc_file = silver_root / "orc" / "trips_enriched" / "trips_enriched.orc"
    delta_dir = silver_root / "delta" / "trips_enriched"

    records = []
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_baseline = Path(tmpdir) / "trips_silver_baseline.csv"
        pd.read_parquet(pq_file).to_csv(csv_baseline, index=False)
        csv_size = _dir_size_mb(csv_baseline)
        base_ref = max(csv_size, 0.0001)

        candidates = [
            ("Silver CSV (Baseline)", "csv", csv_baseline),
            ("Silver Parquet (Snappy)", "parquet", pq_file),
            ("Silver ORC (ZLIB)", "orc", orc_file),
        ]
        if delta_dir.exists():
            candidates.append(("Silver Delta Lake", "delta", delta_dir))

        cols = ["pulocationid", "trip_distance", "total_amount"]
        for label, fmt, path_obj in candidates:
            t0 = time.perf_counter()
            if fmt == "csv":
                _ = pd.read_csv(path_obj, usecols=cols)
            elif fmt == "parquet":
                _ = pd.read_parquet(path_obj, columns=cols)
            elif fmt == "orc":
                _ = orc.read_table(path_obj, columns=cols)
            else:
                _ = DeltaTable(str(path_obj)).to_pyarrow_table(columns=cols)
            sz = _dir_size_mb(path_obj)
            lat = round(time.perf_counter() - t0, 4)
            saving = round((1.0 - (sz / base_ref)) * 100.0, 2)
            records.append(
                {
                    "format_name": label,
                    "storage_size_mb": sz,
                    "compression_saving_pct": saving,
                    "query_latency_sec": lat,
                }
            )

    bench_df = pd.DataFrame(records)
    bench_dir = gold_root / "format_benchmark"
    (bench_dir / "parquet").mkdir(parents=True, exist_ok=True)
    (bench_dir / "csv").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(bench_df, preserve_index=False),
        bench_dir / "parquet" / "format_benchmark.parquet",
    )
    bench_df.to_csv(bench_dir / "csv" / "format_benchmark.csv", index=False)
    return bench_df


def build_gold_stage(
    silver_root: Path = SILVER_ROOT_DIR,
    gold_out_root: Path = GOLD_OUT_ROOT,
    expected_run_id: str | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
) -> dict:
    """
    Stage 2 (Strictly Sequential): Verify Silver manifest (`silver_status == Succeeded`),
    read ONLY validated Silver Parquet, and build Gold business/forecasting tables.
    Never reads `raw/population_aggregates/`.
    """
    silver_manifest_path = silver_root / "silver_manifest.json"
    if not silver_manifest_path.exists():
        raise FileNotFoundError(f"Silver manifest missing at {silver_manifest_path}; Gold cannot start.")
    silver_manifest = json.loads(silver_manifest_path.read_text(encoding="utf-8"))
    if silver_manifest.get("silver_status") != "Succeeded":
        raise DataContractError(f"Silver Quality Gate not Succeeded: {silver_manifest.get('silver_status')}")
    if expected_run_id and str(silver_manifest.get("run_id")) != str(expected_run_id):
        raise DataContractError(
            f"Run ID mismatch: Gold expected {expected_run_id}, Silver manifest has {silver_manifest.get('run_id')}"
        )

    silver_pq_dir = silver_root / "parquet" / "trips_enriched"
    df_silver = _read_back_silver_parquet(silver_pq_dir)

    daily_argo = generate_daily_corporate_argo(df_silver)
    od_summary = generate_od_route_summary(df_silver, period_start=period_start, period_end=period_end)
    route_daily = generate_route_daily_demand(df_silver)
    hourly_demand = generate_hourly_demand(df_silver)

    # Flat single-file ML time-series input per run for Azure ML v2 Batch Endpoint
    ml_input_dir = gold_out_root / "ml_timeseries_input"
    ml_input_dir.mkdir(parents=True, exist_ok=True)
    ml_input_file = ml_input_dir / "daily_timeseries.parquet"
    pq.write_table(pa.Table.from_pandas(daily_argo, preserve_index=False), ml_input_file, compression="snappy")

    for folder, df_tbl, fname in [
        ("daily_corporate_argo", daily_argo, "daily_corporate_argo"),
        ("od_route_summary", od_summary, "od_route_summary"),
        ("route_daily_demand", route_daily, "route_daily_demand"),
        ("hourly_demand", hourly_demand, "hourly_demand"),
    ]:
        out_dir = gold_out_root / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(df_tbl, preserve_index=False),
            out_dir / f"{fname}.parquet",
            compression="snappy",
        )
        df_tbl.to_csv(out_dir / f"{fname}.csv", index=False)

    reconciliation = validate_gold_reconciliation(df_silver, daily_argo)
    bench_df = _build_format_benchmark(silver_root, gold_out_root)

    gold_manifest = {
        "run_id": silver_manifest["run_id"],
        "gold_status": "Succeeded",
        "gold_source_paths": [str(silver_pq_dir)],
        "daily_argo_rows": int(len(daily_argo)),
        "od_route_rows": int(len(od_summary)),
        "route_daily_rows": int(len(route_daily)),
        "hourly_demand_rows": int(len(hourly_demand)),
        "ml_timeseries_input_path": str(ml_input_file),
        "reconciliation": reconciliation,
        "benchmark_formats": bench_df.to_dict(orient="records"),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (gold_out_root / "gold_manifest.json").write_text(json.dumps(gold_manifest, indent=2), encoding="utf-8")
    logger.info(
        f"[Gold Gate PASSED] run_id={gold_manifest['run_id']} | daily_argo={len(daily_argo)} | "
        f"reconciled orders={reconciliation['gold_orders']:,}"
    )
    return gold_manifest


def run_medallion(
    raw_dir: Path = RAW_DATA_DIR,
    silver_root: Path = SILVER_ROOT_DIR,
    gold_out_root: Path = GOLD_OUT_ROOT,
    run_id: str = "local",
    year: int | None = None,
    months: list[int] | None = None,
    years: list[int] | None = None,
    year_months: list[tuple[int, int]] | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    min_silver_valid_rows: int = MIN_SILVER_VALID_ROWS,
    write_delta: bool = True,
) -> dict:
    resolved_years = years
    if resolved_years is None and year_months:
        resolved_years = sorted({int(y) for y, _ in year_months})
    df_raw_trips, df_zones_raw, df_socrata_csv = _load_bronze_inputs(
        raw_dir,
        year=year if not resolved_years else None,
        months=months,
        years=resolved_years,
        year_months=year_months,
    )
    _, _, silver_manifest = build_silver_stage(
        df_raw_trips,
        df_zones_raw,
        silver_root=silver_root,
        run_id=run_id,
        valid_year=year if not resolved_years else None,
        valid_years=resolved_years,
        valid_months=months,
        period_start=period_start,
        period_end=period_end,
        min_silver_valid_rows=min_silver_valid_rows,
        write_delta=write_delta,
        df_socrata_csv=df_socrata_csv,
    )
    gold_manifest = build_gold_stage(
        silver_root=silver_root,
        gold_out_root=gold_out_root,
        expected_run_id=run_id,
        period_start=period_start,
        period_end=period_end,
    )
    return {"silver": silver_manifest, "gold": gold_manifest}


def _parse_years_arg(raw_years: str | None) -> list[int] | None:
    if not raw_years or not str(raw_years).strip():
        return None
    out: list[int] = []
    for tok in str(raw_years).split(","):
        part = tok.strip()
        if not part:
            continue
        sep = ".." if ".." in part else ("-" if "-" in part else None)
        if sep:
            a, b = part.split(sep, 1)
            out.extend(range(int(a.strip()), int(b.strip()) + 1))
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out)) if out else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Fixture & Parity Medallion Pipeline (Silver -> Gold)")
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--years", default=None, help="Multi-year spec e.g. 2022..2025 or 2022,2023,2024")
    parser.add_argument("--period-start", default=None)
    parser.add_argument("--period-end", default=None)
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--min-silver-rows", type=int, default=MIN_SILVER_VALID_ROWS)
    parser.add_argument("--no-delta", action="store_true")
    args = parser.parse_args()

    res = run_medallion(
        run_id=args.run_id,
        year=args.year,
        years=_parse_years_arg(args.years),
        period_start=args.period_start,
        period_end=args.period_end,
        min_silver_valid_rows=args.min_silver_rows,
        write_delta=not args.no_delta,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
