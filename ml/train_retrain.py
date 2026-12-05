"""
Pipeline Training & Continuous Retraining (XGBoost vs MLP) untuk NYC Yellow Taxi.

Menjalankan 5 titik evaluasi kronologis (Temporal Split 70/15/15):
- v1.0 (Baseline, batch_wave <= 1) -> simpan distribusi referensi drift
- v1.1 (Retrain 1, batch_wave <= 2)
- v1.2 (Retrain 2, batch_wave <= 3)
- v1.3 (Retrain 3, batch_wave <= 4)
- v1.4 (Retrain 4, batch_wave <= 6)

Bisa dijalankan 100% lokal ($0 compute Azure) di VS Code, dan opsional dihubungkan
ke MLflow / Azure ML (`--mlflow-uri`) serta diunggah ke ADLS Gen2 (`--upload-azure`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from xgboost import XGBRegressor

from src.config import (
    AZURE_STORAGE_ACCOUNT,
    AZURE_STORAGE_CONTAINER,
    BASE_DIR,
    DETOUR_RATIO_THRESHOLD,
    MIN_HAVERSINE_FOR_DETOUR,
    ML_FEATURE_COLUMNS,
    OVERCHARGE_MIN_DIFF_USD,
    OVERCHARGE_PCT_THRESHOLD,
    OVERCHARGE_Z_SCORE_THRESHOLD,
    POST_TRIP_LEAKAGE_COLUMNS,
)
from src.upload_blob import (
    download_blob_json,
    prune_stale_blobs,
    upload_directory_to_blob,
    upload_file_to_blob,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ML-Retrain-Pipeline")

GOLD_CACHE_ML_DIR = BASE_DIR / "data" / "gold_cache" / "ml_features"
GOLD_OUTPUT_DIR = BASE_DIR / "data" / "gold_outputs" / "retraining_metrics"
PRODUCTION_MODEL_DIR = BASE_DIR / "models" / "production"

RETRAINING_CYCLES = [
    ("v1.0", 1),
    ("v1.1", 2),
    ("v1.2", 3),
    ("v1.3", 4),
    ("v1.4", 6),
]

DRIFT_MONITOR_FEATURES = [
    "trip_distance",
    "trip_duration_minutes",
    "haversine_distance_miles",
    "avg_speed_mph",
]


BINARY_INDICATOR_COLUMNS = [
    "is_rush_hour",
    "is_weekend",
    "is_airport_trip",
    "is_jfk_trip",
    "is_lga_trip",
    "is_ewr_trip",
]


def enrich_airport_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan indikator spesifik JFK (132), LGA (138), dan EWR (1) tanpa menyalakan ulang Spark."""
    out = df.copy()
    pu = pd.to_numeric(out["pulocationid"], errors="coerce").fillna(-1).astype(int)
    do = pd.to_numeric(out["dolocationid"], errors="coerce").fillna(-1).astype(int)
    out["is_jfk_trip"] = ((pu == 132) | (do == 132)).astype(int)
    out["is_lga_trip"] = ((pu == 138) | (do == 138)).astype(int)
    out["is_ewr_trip"] = ((pu == 1) | (do == 1)).astype(int)
    out["is_airport_trip"] = (
        (out["is_jfk_trip"] == 1) | (out["is_lga_trip"] == 1) | (out["is_ewr_trip"] == 1)
    ).astype(int)
    return out


def load_ml_features(data_dir: Path = GOLD_CACHE_ML_DIR) -> pd.DataFrame:
    """Muat seluruh file Parquet Gold ML Features dari cache lokal dan siapkan fitur Set C."""
    parquet_files = sorted(Path(data_dir).glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"Tidak ada file Parquet di {data_dir}. Jalankan `python -m ml.download_gold` terlebih dahulu."
        )
    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    df = enrich_airport_indicators(df)

    # Validasi anti-leakage pada daftar fitur input X
    forbidden = set(POST_TRIP_LEAKAGE_COLUMNS) | {"fare_amount"}
    leaked = set(ML_FEATURE_COLUMNS).intersection(forbidden)
    if leaked:
        raise ValueError(f"Data leakage detected in ML_FEATURE_COLUMNS: {sorted(leaked)}")

    missing = [c for c in ML_FEATURE_COLUMNS + ["fare_amount", "tpep_pickup_datetime"] if c not in df.columns]
    if missing:
        raise ValueError(f"Gold ML dataset missing required columns: {missing}")

    if "batch_wave" not in df.columns:
        df["batch_wave"] = 1

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df = df.dropna(subset=["tpep_pickup_datetime", "fare_amount"]).reset_index(drop=True)
    return df


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Urutkan kronologis berdasarkan tpep_pickup_datetime lalu bagi 70% / 15% / 15%."""
    ordered = df.sort_values("tpep_pickup_datetime", kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    if n < 10:
        raise ValueError(f"Dataset terlalu kecil untuk temporal split ({n} baris).")

    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    if val_end >= n:
        val_end = n - 1
        train_end = max(1, min(train_end, val_end - 1))

    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:val_end].copy(), ordered.iloc[val_end:].copy()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Hitung Population Stability Index (PSI) menggunakan bin kuantil data referensi."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 6)


def compute_drift_metrics(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> tuple[float, float]:
    """Hitung rata-rata PSI lintas fitur drift dan p-value KS-Test pada trip_distance."""
    psi_values = []
    for col in DRIFT_MONITOR_FEATURES:
        if col in ref_df.columns and col in cur_df.columns:
            psi_values.append(compute_psi(ref_df[col].to_numpy(), cur_df[col].to_numpy()))
    psi_mean = round(float(np.mean(psi_values)) if psi_values else 0.0, 6)

    ref_dist = ref_df["trip_distance"].dropna().to_numpy()
    cur_dist = cur_df["trip_distance"].dropna().to_numpy()
    if len(ref_dist) > 0 and len(cur_dist) > 0:
        _, ks_pval = ks_2samp(ref_dist, cur_dist)
        ks_pval = round(float(ks_pval), 6)
    else:
        ks_pval = 1.0

    return psi_mean, ks_pval


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Hitung MAE, RMSE, R2, dan MAPE aman (menghindari pembagian nol pada tarif $0)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0

    valid_mask = np.abs(y_true) >= 1.0
    if valid_mask.any():
        mape = float(np.mean(np.abs((y_true[valid_mask] - y_pred[valid_mask]) / y_true[valid_mask])) * 100.0)
    else:
        mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0)) * 100.0)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 4),
    }


def build_preprocessor() -> ColumnTransformer:
    """
    Bangun pipeline preprocessing tahan outlier & temporal shift (fit hanya pada train split).
    Menggunakan komponen bawaan sklearn/numpy agar preprocessing.pkl portabel ke Azure Functions.
    """
    binary_cols = list(BINARY_INDICATOR_COLUMNS)
    continuous_cols = [c for c in ML_FEATURE_COLUMNS if c not in binary_cols]

    continuous_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -10.0, "a_max": 10.0})),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, continuous_cols),
            ("binary", binary_pipe, binary_cols),
        ],
        remainder="drop",
    )


def build_models(random_state: int = 42, fast_mode: bool = False) -> dict[str, object]:
    """Inisialisasi model pembanding XGBoost dan MLP dengan regularisasi anti-overfitting."""
    xgb_estimators = 60 if fast_mode else 400
    mlp_iters = 60 if fast_mode else 100
    mlp_layers = (64, 32) if fast_mode else (128, 64, 32)
    mlp_lr = 0.01 if fast_mode else 0.002

    return {
        "XGBoost": XGBRegressor(
            n_estimators=xgb_estimators,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            min_child_weight=10,
            early_stopping_rounds=25,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=mlp_layers,
            activation="relu",
            solver="adam",
            alpha=0.1,
            learning_rate_init=mlp_lr,
            batch_size=256,
            max_iter=mlp_iters,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=random_state,
        ),
    }


def evaluate_subgroup_fairness(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Evaluasi metrik terstratifikasi pada kelompok mayoritas vs minoritas (imbalance audit)."""
    is_air = test_df["is_airport_trip"].to_numpy() == 1
    is_long = test_df["trip_distance"].to_numpy() > 15.0
    subgroups = [
        ("Non-Airport", ~is_air),
        ("Airport", is_air),
        ("LongTrip (>15 mi)", is_long),
        ("LongTrip Non-Airport (>15 mi)", (~is_air) & is_long),
        ("Rush Hour", test_df["is_rush_hour"].to_numpy() == 1),
    ]
    rows = []
    total_n = max(len(test_df), 1)
    for label, mask in subgroups:
        count = int(mask.sum())
        if count < 5:
            continue
        metrics = compute_regression_metrics(y_true[mask], y_pred[mask])
        rows.append(
            {
                "model_type": model_name,
                "subgroup": label,
                "row_count": count,
                "share_pct": round(count / total_n * 100.0, 2),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def compute_segment_residuals(
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    val_preds: np.ndarray,
    global_mu: float,
    global_sigma: float,
) -> dict[str, dict[str, float]]:
    """Hitung mu_res & sigma_res per segmen dengan proteksi outlier untuk segmen berjumlah kecil."""
    residuals = np.asarray(y_val, dtype=float) - np.asarray(val_preds, dtype=float)
    is_air = val_df["is_airport_trip"].to_numpy() == 1
    is_long = (~is_air) & (val_df["trip_distance"].to_numpy() > 15.0)
    is_non_air = (~is_air) & (~is_long)

    segment_masks = {
        "non_airport": is_non_air,
        "airport": is_air,
        "long_trip": is_long,
    }
    stats: dict[str, dict[str, float]] = {}
    for seg_name, mask in segment_masks.items():
        n_seg = int(mask.sum())
        if n_seg >= 10:
            seg_res = residuals[mask]
            # Pada sampel kecil (< 200 baris, misal long_trip non-bandara), 1-2 outlier ekstrem
            # dapat menggembungkan std mentah; pakai trimmed 95% (2.5%-97.5%) agar kalibrasi stabil.
            if n_seg < 200:
                q_low, q_high = np.quantile(seg_res, [0.025, 0.975])
                trimmed = seg_res[(seg_res >= q_low) & (seg_res <= q_high)]
                if len(trimmed) >= 6:
                    seg_res = trimmed
                else:
                    ordered = np.sort(seg_res)
                    seg_res = np.clip(seg_res, ordered[1], ordered[-2])
            stats[seg_name] = {
                "mu_res": round(float(np.mean(seg_res)), 4),
                "sigma_res": round(max(float(np.std(seg_res)), 0.01), 4),
            }
        else:
            stats[seg_name] = {"mu_res": global_mu, "sigma_res": global_sigma}
    return stats


def extract_feature_importance(model: object, X_val_scaled: np.ndarray, y_val: np.ndarray) -> pd.DataFrame:
    """Ekstrak ranking feature importance model Champion untuk Panel 4 Power BI."""
    binary_cols = list(BINARY_INDICATOR_COLUMNS)
    transformed_col_order = [c for c in ML_FEATURE_COLUMNS if c not in binary_cols] + binary_cols

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    else:
        # Proxy berbasis korelasi absolut input-prediksi untuk MLP
        preds = model.predict(X_val_scaled)
        corrs = []
        for idx in range(X_val_scaled.shape[1]):
            col_vals = X_val_scaled[:, idx]
            if np.std(col_vals) < 1e-9 or np.std(preds) < 1e-9:
                corrs.append(0.0)
            else:
                corrs.append(abs(float(np.corrcoef(col_vals, preds)[0, 1])))
        importances = np.asarray(corrs, dtype=float)

    total = float(np.sum(importances))
    if total > 0:
        importances = importances / total

    return (
        pd.DataFrame({"feature_name": transformed_col_order, "importance": np.round(importances, 6)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _build_mlflow_log_kwargs(
    log_fn: object,
    register_model_name: str,
    trusted_types: list[str] | None = None,
) -> dict[str, object]:
    """Bangun argumen log_model agar kompatibel dengan MLflow 2.x maupun 3.x."""
    sig_params = inspect.signature(log_fn).parameters
    kwargs: dict[str, object] = {"registered_model_name": register_model_name}
    if "name" in sig_params:
        kwargs["name"] = "model"
    else:
        kwargs["artifact_path"] = "model"
    if trusted_types and "skops_trusted_types" in sig_params:
        kwargs["skops_trusted_types"] = trusted_types
    return kwargs


def _log_to_mlflow(
    mlflow_uri: str | None,
    experiment_name: str,
    run_name: str,
    params: dict,
    metrics: dict,
    register_model_name: str | None = None,
    model_obj: object = None,
) -> None:
    if not mlflow_uri:
        return
    try:
        import mlflow
        import mlflow.sklearn
        import mlflow.xgboost
    except ImportError:
        logger.warning("Paket `mlflow` belum terpasang; logging MLflow dilewati (hasil tetap tersimpan di lokal).")
        return

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if register_model_name and model_obj is not None:
            if isinstance(model_obj, XGBRegressor):
                log_kwargs = _build_mlflow_log_kwargs(mlflow.xgboost.log_model, register_model_name)
                mlflow.xgboost.log_model(xgb_model=model_obj, **log_kwargs)
            else:
                # MLflow 3.x memakai format skops secara default; izinkan optimizer MLPRegressor.
                trusted_types = ["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"]
                log_kwargs = _build_mlflow_log_kwargs(
                    mlflow.sklearn.log_model,
                    register_model_name,
                    trusted_types=trusted_types,
                )
                mlflow.sklearn.log_model(sk_model=model_obj, **log_kwargs)


def _resolve_retraining_cycles(available_max_wave: int) -> list[tuple[str, int]]:
    """Skala siklus v1.0..v1.4: 6-gelombang standar atau 12-bulan penuh (2024)."""
    if available_max_wave >= 12:
        return [("v1.0", 1), ("v1.1", 3), ("v1.2", 6), ("v1.3", 9), ("v1.4", 12)]
    return RETRAINING_CYCLES


def compute_dataset_signature(df_all: pd.DataFrame) -> dict:
    """Ringkasan sidik jari dataset Gold untuk pemicu retrain berbasis kondisi (Conditional Gate)."""
    dt_series = pd.to_datetime(df_all["tpep_pickup_datetime"], errors="coerce").dropna()
    return {
        "row_count": int(len(df_all)),
        "max_batch_wave": int(df_all["batch_wave"].max()) if "batch_wave" in df_all.columns else 1,
        "min_pickup_date": dt_series.min().strftime("%Y-%m-%d") if not dt_series.empty else "",
        "max_pickup_date": dt_series.max().strftime("%Y-%m-%d") if not dt_series.empty else "",
    }


def should_retrain_model(
    df_all: pd.DataFrame,
    prev_metadata: dict | None,
    psi_threshold: float = 0.10,
    force: bool = False,
) -> tuple[bool, str, dict]:
    """
    Gate Pemicu Retraining Berbasis Variabel:
    - True jika `force=True`, belum ada model produksi, data Gold berubah (baris/tanggal baru),
      atau drift PSI >= ambang batas.
    - False jika sidik jari data Gold identik dengan pelatihan terakhir (hindari retrain sia-sia pada data yang sama).
    """
    sig = compute_dataset_signature(df_all)
    if force:
        return True, "forced_retrain", {"dataset_signature": sig, "psi": None}
    if not prev_metadata:
        return True, "no_existing_production_model", {"dataset_signature": sig, "psi": None}

    prev_sig = prev_metadata.get("dataset_signature")
    if prev_sig == sig:
        return False, "skipped_no_new_data", {"dataset_signature": sig, "psi": prev_metadata.get("psi")}

    ref_df = df_all[df_all["batch_wave"] <= 1] if "batch_wave" in df_all.columns else df_all
    latest_wave = int(df_all["batch_wave"].max()) if "batch_wave" in df_all.columns else 1
    new_df = df_all[df_all["batch_wave"] == latest_wave] if "batch_wave" in df_all.columns else df_all
    psi_val, ks_p = compute_drift_metrics(ref_df, new_df)
    reason = "drift_psi_exceeded" if psi_val >= psi_threshold else "new_gold_data_detected"
    return True, reason, {"prev_signature": prev_sig, "dataset_signature": sig, "psi": psi_val, "ks_pvalue": ks_p}


def run_retraining_experiment(
    df_all: pd.DataFrame,
    output_metrics_dir: Path = GOLD_OUTPUT_DIR,
    model_output_dir: Path = PRODUCTION_MODEL_DIR,
    mlflow_uri: str | None = None,
    experiment_name: str = "nyc-taxi-fare-retraining",
    fast_mode: bool = False,
    trigger_event: str = "local",
    trigger_run_id: str = "local",
) -> tuple[pd.DataFrame, dict]:
    """
    Jalankan seluruh siklus evaluasi v1.0 s.d. v1.4, bandingkan XGBoost vs MLP,
    evaluasi Champion-Challenger, dan simpan bundel model pemenang.
    """
    output_metrics_dir = Path(output_metrics_dir)
    model_output_dir = Path(model_output_dir)
    output_metrics_dir.mkdir(parents=True, exist_ok=True)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    df_all = enrich_airport_indicators(df_all)
    available_max_wave = int(df_all["batch_wave"].max())
    cycles_to_run = _resolve_retraining_cycles(available_max_wave)
    baseline_ref_df = df_all[df_all["batch_wave"] <= 1].copy()
    if baseline_ref_df.empty:
        baseline_ref_df = df_all.copy()

    records: list[dict] = []
    champion_bundle: dict | None = None
    prev_max_wave = 0

    for cycle_version, max_wave in cycles_to_run:
        if max_wave > available_max_wave and cycle_version != "v1.0":
            logger.info(f"Lewati {cycle_version} (batch_wave={max_wave} > max data tersedia={available_max_wave}).")
            continue

        df_cycle = df_all[df_all["batch_wave"] <= max_wave].copy()
        if len(df_cycle) < 10:
            continue

        if cycle_version == "v1.0":
            psi_score, ks_pval = 0.0, 1.0
        else:
            new_wave_df = df_cycle[df_cycle["batch_wave"] > prev_max_wave]
            if new_wave_df.empty:
                new_wave_df = df_cycle
            psi_score, ks_pval = compute_drift_metrics(baseline_ref_df, new_wave_df)
        prev_max_wave = max_wave

        train_df, val_df, test_df = temporal_split(df_cycle)

        preprocessor = build_preprocessor()
        X_train = preprocessor.fit_transform(train_df[ML_FEATURE_COLUMNS])
        X_val = preprocessor.transform(val_df[ML_FEATURE_COLUMNS])
        X_test = preprocessor.transform(test_df[ML_FEATURE_COLUMNS])

        y_train = train_df["fare_amount"].to_numpy(dtype=float)
        y_val = val_df["fare_amount"].to_numpy(dtype=float)
        y_test = test_df["fare_amount"].to_numpy(dtype=float)

        cycle_candidates: list[tuple[str, object, dict, dict, dict, float, float, float]] = []
        models = build_models(fast_mode=fast_mode)

        for model_name, model in models.items():
            t0 = time.perf_counter()
            if isinstance(model, XGBRegressor):
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            else:
                model.fit(X_train, y_train)
            train_sec = round(time.perf_counter() - t0, 3)

            train_preds = model.predict(X_train)
            val_preds = model.predict(X_val)
            test_preds = model.predict(X_test)

            train_metrics = compute_regression_metrics(y_train, train_preds)
            val_metrics = compute_regression_metrics(y_val, val_preds)
            test_metrics = compute_regression_metrics(y_test, test_preds)

            residuals = y_val - val_preds
            mu_res = round(float(np.mean(residuals)), 4)
            sigma_res = round(max(float(np.std(residuals)), 0.01), 4)

            cycle_candidates.append(
                (model_name, model, train_metrics, val_metrics, test_metrics, mu_res, sigma_res, train_sec)
            )

        # Pilih pemenang siklus berdasarkan RMSE validasi terkecil
        cycle_winner = min(cycle_candidates, key=lambda item: item[3]["rmse"])
        winner_name, winner_model, _, winner_val_m, winner_test_m, winner_mu, winner_sigma, _ = cycle_winner

        # Champion-Challenger sejati: bandingkan pada set validasi yang sama (val_df)
        if champion_bundle is None:
            promoted_cycle = True
        else:
            prev_X_val = champion_bundle["preprocessor"].transform(val_df[ML_FEATURE_COLUMNS])
            prev_val_preds = champion_bundle["model"].predict(prev_X_val)
            prev_champion_rmse = compute_regression_metrics(y_val, prev_val_preds)["rmse"]
            promoted_cycle = winner_val_m["rmse"] <= prev_champion_rmse

        if promoted_cycle:
            winner_val_preds = winner_model.predict(X_val)
            seg_residuals = compute_segment_residuals(
                val_df, y_val, winner_val_preds, winner_mu, winner_sigma
            )
            champion_bundle = {
                "cycle_version": cycle_version,
                "model_type": winner_name,
                "model": winner_model,
                "preprocessor": preprocessor,
                "val_metrics": winner_val_m,
                "test_metrics": winner_test_m,
                "mu_res": winner_mu,
                "sigma_res": winner_sigma,
                "segment_residuals": seg_residuals,
                "psi": psi_score,
                "ks_pvalue": ks_pval,
                "row_count": len(df_cycle),
                "X_val_scaled": X_val,
                "y_val": y_val,
                "X_test_scaled": X_test,
                "test_df": test_df,
                "y_test": y_test,
            }

        for model_name, model, train_m, val_m, test_m, mu_res, sigma_res, train_sec in cycle_candidates:
            is_promoted = bool(promoted_cycle and model_name == winner_name)
            row = {
                "cycle_version": cycle_version,
                "max_batch_wave": max_wave,
                "row_count": len(df_cycle),
                "model_type": model_name,
                "train_rmse": train_m["rmse"],
                "val_rmse": val_m["rmse"],
                "mae": test_m["mae"],
                "rmse": test_m["rmse"],
                "r2": test_m["r2"],
                "mape": test_m["mape"],
                "psi": psi_score,
                "ks_pvalue": ks_pval,
                "is_promoted": is_promoted,
                "mu_res": mu_res,
                "sigma_res": sigma_res,
                "train_time_sec": train_sec,
            }
            records.append(row)
            logger.info(
                f"[{cycle_version} | {model_name}] rows={len(df_cycle)} | "
                f"TrainRMSE={train_m['rmse']:.3f} TestMAE={test_m['mae']:.3f} "
                f"TestRMSE={test_m['rmse']:.3f} R2={test_m['r2']:.4f} "
                f"MAPE={test_m['mape']:.2f}% | PSI={psi_score:.4f} KS_p={ks_pval:.4f} | promoted={is_promoted}"
            )

            _log_to_mlflow(
                mlflow_uri=mlflow_uri,
                experiment_name=experiment_name,
                run_name=f"{cycle_version}-{model_name}",
                params={"cycle_version": cycle_version, "model_type": model_name, "row_count": len(df_cycle)},
                metrics={
                    "mae": test_m["mae"],
                    "rmse": test_m["rmse"],
                    "r2": test_m["r2"],
                    "mape": test_m["mape"],
                    "psi": psi_score,
                    "ks_pvalue": ks_pval,
                },
                register_model_name="nyctaxi-fare-predictor" if is_promoted else None,
                model_obj=model if is_promoted else None,
            )

    if champion_bundle is None:
        raise RuntimeError("Tidak ada siklus pelatihan yang berhasil menghasilkan model.")

    metrics_df = pd.DataFrame(records)
    metrics_df.to_parquet(output_metrics_dir / "retraining_metrics.parquet", index=False)
    metrics_df.to_csv(output_metrics_dir / "retraining_metrics.csv", index=False)

    feat_imp_df = extract_feature_importance(
        champion_bundle["model"],
        champion_bundle["X_val_scaled"],
        champion_bundle["y_val"],
    )
    feat_imp_df.to_csv(output_metrics_dir / "feature_importance.csv", index=False)
    feat_imp_df.to_parquet(output_metrics_dir / "feature_importance.parquet", index=False)

    champ_test_preds = champion_bundle["model"].predict(champion_bundle["X_test_scaled"])
    subgroup_df = evaluate_subgroup_fairness(
        champion_bundle["test_df"],
        champion_bundle["y_test"],
        champ_test_preds,
        champion_bundle["model_type"],
    )
    subgroup_df.to_csv(output_metrics_dir / "subgroup_metrics.csv", index=False)
    subgroup_df.to_parquet(output_metrics_dir / "subgroup_metrics.parquet", index=False)

    # Simpan bundel Champion Production
    with open(model_output_dir / "model.pkl", "wb") as f:
        pickle.dump(champion_bundle["model"], f)
    with open(model_output_dir / "preprocessing.pkl", "wb") as f:
        pickle.dump(champion_bundle["preprocessor"], f)

    feature_schema = {
        "feature_columns": ML_FEATURE_COLUMNS,
        "target_column": "fare_amount",
        "excluded_leakage_columns": POST_TRIP_LEAKAGE_COLUMNS,
    }
    (model_output_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2),
        encoding="utf-8",
    )

    dataset_signature = compute_dataset_signature(df_all)
    metadata = {
        "cycle_version": champion_bundle["cycle_version"],
        "model_type": champion_bundle["model_type"],
        "feature_set": "Set C (Pure Route, Spatial, JFK/LGA/EWR Indicators & Time)",
        "row_count": champion_bundle["row_count"],
        "dataset_signature": dataset_signature,
        "test_metrics": champion_bundle["test_metrics"],
        "val_metrics": champion_bundle["val_metrics"],
        "mu_res": champion_bundle["mu_res"],
        "sigma_res": champion_bundle["sigma_res"],
        "segment_residuals": champion_bundle["segment_residuals"],
        "psi": champion_bundle["psi"],
        "ks_pvalue": champion_bundle["ks_pvalue"],
        "anomaly_thresholds": {
            "overcharge_z_score": OVERCHARGE_Z_SCORE_THRESHOLD,
            "overcharge_pct": OVERCHARGE_PCT_THRESHOLD,
            "overcharge_min_diff_usd": OVERCHARGE_MIN_DIFF_USD,
            "detour_ratio": DETOUR_RATIO_THRESHOLD,
            "min_haversine_for_detour": MIN_HAVERSINE_FOR_DETOUR,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "trigger_event": trigger_event,
        "trigger_run_id": trigger_run_id,
    }
    (model_output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Catat jejak event retraining otomatis (push/schedule) ke subdirektori events/
    events_dir = output_metrics_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_event = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(trigger_event))
    event_record = {
        "event_id": f"{ts_tag}_{safe_event}_{trigger_run_id}",
        "status": "retrained",
        "trigger_event": trigger_event,
        "trigger_run_id": str(trigger_run_id),
        "trained_at_utc": metadata["trained_at_utc"],
        "champion_cycle": metadata["cycle_version"],
        "champion_model": metadata["model_type"],
        "row_count": metadata["row_count"],
        "dataset_signature": dataset_signature,
        "test_rmse": metadata["test_metrics"]["rmse"],
        "test_r2": metadata["test_metrics"]["r2"],
    }
    (events_dir / f"retrain_event_{ts_tag}_{safe_event}.json").write_text(
        json.dumps(event_record, indent=2),
        encoding="utf-8",
    )

    logger.info(
        f"Champion Production: {metadata['model_type']} ({metadata['cycle_version']}) | "
        f"Test RMSE={metadata['test_metrics']['rmse']} R2={metadata['test_metrics']['r2']} | "
        f"mu_res={metadata['mu_res']} sigma_res={metadata['sigma_res']}"
    )
    return metrics_df, metadata


def upload_ml_artifacts_to_azure(
    output_metrics_dir: Path = GOLD_OUTPUT_DIR,
    model_output_dir: Path = PRODUCTION_MODEL_DIR,
) -> None:
    """Unggah metrik retraining dan bundel model Production ke ADLS Gen2 (fail-closed + anti-stale)."""
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", AZURE_STORAGE_ACCOUNT)
    os.environ.setdefault("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)

    rm_pq = "gold/retraining_metrics/retraining_metrics.parquet"
    rm_csv = "gold/retraining_metrics/retraining_metrics.csv"
    upload_file_to_blob(output_metrics_dir / "retraining_metrics.parquet", rm_pq, raise_on_error=True)
    upload_file_to_blob(output_metrics_dir / "retraining_metrics.csv", rm_csv, raise_on_error=True)
    # Hapus shard usang di gold/retraining_metrics/ tanpa menyentuh folder events/
    prune_stale_blobs(
        "gold/retraining_metrics",
        {rm_pq, rm_csv},
        keep_prefixes=("synapse/workspaces/", "gold/retraining_metrics/events/"),
    )

    fi_pq = "gold/feature_importance/feature_importance.parquet"
    upload_file_to_blob(output_metrics_dir / "feature_importance.parquet", fi_pq, raise_on_error=True)
    prune_stale_blobs("gold/feature_importance", {fi_pq})

    sg_pq = "gold/subgroup_metrics/subgroup_metrics.parquet"
    upload_file_to_blob(output_metrics_dir / "subgroup_metrics.parquet", sg_pq, raise_on_error=True)
    prune_stale_blobs("gold/subgroup_metrics", {sg_pq})

    events_dir = output_metrics_dir / "events"
    if events_dir.exists():
        upload_directory_to_blob(events_dir, "gold/retraining_metrics/events", raise_on_error=True)
    upload_directory_to_blob(model_output_dir, "gold/models/production", raise_on_error=True)


def _load_previous_metadata(use_azure: bool) -> dict | None:
    if use_azure:
        remote_meta = download_blob_json("gold/models/production/model_metadata.json")
        if remote_meta:
            return remote_meta
    local_meta = PRODUCTION_MODEL_DIR / "model_metadata.json"
    if local_meta.exists():
        try:
            return json.loads(local_meta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="NYC Taxi MLOps Retraining Pipeline (XGBoost vs MLP)")
    parser.add_argument("--data-dir", type=Path, default=GOLD_CACHE_ML_DIR, help="Direktori Parquet Gold ML features")
    parser.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", ""), help="MLflow / Azure ML URI")
    parser.add_argument("--fast", action="store_true", help="Mode cepat untuk uji coba singkat")
    parser.add_argument("--upload-azure", action="store_true", help="Unggah hasil & model ke ADLS Gen2 Gold")
    parser.add_argument("--conditional", action="store_true", help="Hanya retrain jika ada data baru / drift PSI")
    parser.add_argument("--force", action="store_true", help="Paksa retrain meski data & drift belum berubah")
    parser.add_argument("--psi-threshold", type=float, default=0.10, help="Ambang PSI pemicu retrain (default: 0.10)")
    parser.add_argument("--trigger-event", default=os.getenv("GITHUB_EVENT_NAME", "local"), help="Nama event pemicu")
    parser.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID", "local"), help="ID eksekusi pemicu")
    args = parser.parse_args()

    df_all = load_ml_features(args.data_dir)
    if args.conditional:
        prev_meta = _load_previous_metadata(args.upload_azure)
        should_run, gate_reason, gate_info = should_retrain_model(
            df_all,
            prev_meta,
            psi_threshold=args.psi_threshold,
            force=args.force,
        )
        logger.info(f"[Conditional Retrain Gate] run={should_run} | reason={gate_reason} | {gate_info}")
        if not should_run:
            events_dir = GOLD_OUTPUT_DIR / "events"
            events_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            safe_event = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(args.trigger_event))
            skip_path = events_dir / f"retrain_skip_{ts_tag}_{safe_event}.json"
            skip_path.write_text(
                json.dumps(
                    {
                        "status": "skipped",
                        "reason": gate_reason,
                        "trigger_event": args.trigger_event,
                        "trigger_run_id": str(args.run_id),
                        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                        **gate_info,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if args.upload_azure:
                upload_file_to_blob(skip_path, f"gold/retraining_metrics/events/{skip_path.name}")
            return

    metrics_df, metadata = run_retraining_experiment(
        df_all=df_all,
        mlflow_uri=args.mlflow_uri or None,
        fast_mode=args.fast,
        trigger_event=args.trigger_event,
        trigger_run_id=args.run_id,
    )
    print("\n=== RINGKASAN RETRAINING (v1.0 - v1.4) ===")
    print(metrics_df.to_string(index=False))

    subgroup_path = GOLD_OUTPUT_DIR / "subgroup_metrics.csv"
    if subgroup_path.exists():
        print("\n=== EVALUASI SUBKELOMPOK / IMBALANCE AUDIT ===")
        print(pd.read_csv(subgroup_path).to_string(index=False))

    print("\n=== CHAMPION PRODUCTION ===")
    print(json.dumps(metadata, indent=2))

    if args.upload_azure:
        upload_ml_artifacts_to_azure()


if __name__ == "__main__":
    main()
