"""
Batch Scoring & Zones Lookup Export untuk Langkah 5 (RQ3 & Power BI).

Menggunakan mesin scoring yang sama persis dengan `azure_function/scoring_core.py`
untuk menilai seluruh data Gold (`gold/ml_features/`), menghasilkan:
1. `models/production/zones_lookup.parquet` (dipakai `func-nyctaxi-predict` saat cold start)
2. `data/gold_outputs/anomaly_logs/anomaly_logs.parquet` & `.csv` (untuk Power BI & analisis RQ3)

Jalankan lokal:
    python -m ml.batch_score
Unggah ke Azure ADLS Gen2 (`gold/anomaly_logs/batch/` & `gold/models/production/`):
    python -m ml.batch_score --upload-azure
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from pathlib import Path

import pandas as pd

from azure_function.scoring_core import score_dataframe
from ml.download_gold import GOLD_CACHE_DIR
from ml.train_retrain import GOLD_CACHE_ML_DIR, PRODUCTION_MODEL_DIR, load_ml_features
from src.config import AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_CONTAINER, BASE_DIR, RAW_DATA_DIR
from src.transform import process_zones_lookup
from src.upload_blob import sync_directory_to_blob, upload_file_to_blob

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ML-Batch-Scoring")

ANOMALY_OUTPUT_DIR = BASE_DIR / "data" / "gold_outputs" / "anomaly_logs"


def resolve_zones_json_path() -> Path:
    """Utamakan cache gold agar 263 zona live tidak tertimpa fixture test."""
    cached = GOLD_CACHE_DIR / "zones_raw.json"
    if cached.exists():
        return cached
    return RAW_DATA_DIR / "zones" / "zones_raw.json"


def build_and_save_zones_lookup(
    zones_json_path: Path | None = None,
    output_path: Path = PRODUCTION_MODEL_DIR / "zones_lookup.parquet",
) -> pd.DataFrame:
    """Bangun tabel lookup zona + centroid dari `zones_raw.json` dan simpan ke Parquet."""
    resolved_zones = zones_json_path or resolve_zones_json_path()
    if not resolved_zones.exists():
        raise FileNotFoundError(
            f"File zona tidak ditemukan: {resolved_zones}. Jalankan `python -m ml.download_gold` dulu."
        )
    raw_zones = json.loads(resolved_zones.read_text(encoding="utf-8"))
    df_zones_raw = pd.DataFrame(raw_zones)
    zones_lookup_df = process_zones_lookup(df_zones_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    zones_lookup_df.to_parquet(output_path, index=False)
    logger.info(f"Saved zones_lookup ({len(zones_lookup_df)} zones) -> {output_path}")
    return zones_lookup_df


def run_batch_scoring(
    data_dir: Path = GOLD_CACHE_ML_DIR,
    model_dir: Path = PRODUCTION_MODEL_DIR,
    zones_json_path: Path | None = None,
    output_dir: Path = ANOMALY_OUTPUT_DIR,
    export_csv: bool = False,
) -> pd.DataFrame:
    """Jalankan batch scoring pada seluruh dataset Gold dan simpan ke anomaly_logs."""
    zones_df = build_and_save_zones_lookup(zones_json_path, model_dir / "zones_lookup.parquet")
    df_ml = load_ml_features(data_dir)

    # Tandai split kronologis 70/15/15 untuk mempermudah filter Power BI (Test vs All)
    df_ml = df_ml.sort_values("tpep_pickup_datetime", kind="mergesort").reset_index(drop=True)
    n = len(df_ml)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    split_labels = pd.Series("test", index=df_ml.index)
    split_labels.iloc[:train_end] = "train"
    split_labels.iloc[train_end:val_end] = "val"
    df_ml["data_split"] = split_labels

    # Gabungkan nama zona & borough dari zones_lookup
    pu_map = zones_df.rename(columns={"locationid": "pulocationid", "zone": "pu_zone", "borough": "pu_borough"})[
        ["pulocationid", "pu_zone", "pu_borough"]
    ]
    do_map = zones_df.rename(columns={"locationid": "dolocationid", "zone": "do_zone", "borough": "do_borough"})[
        ["dolocationid", "do_zone", "do_borough"]
    ]
    df_ml = df_ml.merge(pu_map, on="pulocationid", how="left").merge(do_map, on="dolocationid", how="left")

    with open(model_dir / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(model_dir / "preprocessing.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))

    scored_df = score_dataframe(df_ml, model, preprocessor, metadata, source_mode="batch_scoring")

    output_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(output_dir / "anomaly_logs.parquet", index=False)
    if export_csv:
        scored_df.to_csv(output_dir / "anomaly_logs.csv", index=False)
        logger.info(f"Batch scoring complete ({len(scored_df)} rows) -> {output_dir / 'anomaly_logs.parquet'} & .csv")
    else:
        logger.info(f"Batch scoring complete ({len(scored_df)} rows) -> {output_dir / 'anomaly_logs.parquet'}")
    return scored_df


def upload_batch_scoring_to_azure(
    model_dir: Path = PRODUCTION_MODEL_DIR,
    output_dir: Path = ANOMALY_OUTPUT_DIR,
) -> None:
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", AZURE_STORAGE_ACCOUNT)
    os.environ.setdefault("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)

    upload_file_to_blob(
        model_dir / "zones_lookup.parquet",
        "gold/models/production/zones_lookup.parquet",
        raise_on_error=True,
    )
    sync_directory_to_blob(output_dir, "gold/anomaly_logs/batch")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Scoring & Anomaly Log Generator")
    parser.add_argument("--data-dir", type=Path, default=GOLD_CACHE_ML_DIR)
    parser.add_argument("--model-dir", type=Path, default=PRODUCTION_MODEL_DIR)
    parser.add_argument("--upload-azure", action="store_true")
    parser.add_argument("--export-csv", action="store_true", help="Also write anomaly_logs.csv (for Power BI)")
    args = parser.parse_args()

    scored_df = run_batch_scoring(data_dir=args.data_dir, model_dir=args.model_dir, export_csv=args.export_csv)
    dist = scored_df["anomaly_status"].value_counts()
    pct = (scored_df["anomaly_status"].value_counts(normalize=True) * 100.0).round(2)
    summary = pd.DataFrame({"count": dist, "pct": pct})
    print("\n=== DISTRIBUSI DETEKSI ANOMALI (ALL DATA) ===")
    print(summary.to_string())

    test_only = scored_df[scored_df["data_split"] == "test"]
    test_summary = pd.DataFrame(
        {
            "count": test_only["anomaly_status"].value_counts(),
            "pct": (test_only["anomaly_status"].value_counts(normalize=True) * 100.0).round(2),
        }
    )
    print("\n=== DISTRIBUSI DETEKSI ANOMALI (TEST SPLIT 15%) ===")
    print(test_summary.to_string())

    top_zones = (
        scored_df[scored_df["anomaly_status"] != "Normal"]
        .groupby(["pu_zone", "pu_borough", "anomaly_status"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
        .head(10)
    )
    print("\n=== TOP 10 ZONA PEMICU ANOMALI ===")
    print(top_zones.to_string(index=False))

    if args.upload_azure:
        upload_batch_scoring_to_azure(model_dir=args.model_dir)


if __name__ == "__main__":
    main()
