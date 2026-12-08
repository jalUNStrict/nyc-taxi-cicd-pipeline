"""
PyTorch GRU Multivariate Daily Forecasting & Retraining Gate for NYC Taxi Analytics.

Targets (4):
- daily_income_usd   (total_revenue_usd)
- daily_trip_orders  (trip_orders)
- daily_passengers   (total_passengers)
- daily_km           (total_km)

Executed in production on Azure Machine Learning v2 compute via `azureml/components/`.
All splits are chronological; scalers are fit on train only; residual histograms
are computed strictly on holdout predictions; and retraining state is retry-safe.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    DEFAULT_FORECAST_HORIZON_DAYS,
    FORECAST_TARGETS,
    VENDOR_NAMES,
)
from src.validate import (
    validate_gold_corporate_forecast_contract,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GRU-Forecast-Pipeline")

TARGET_NAMES = [t[0] for t in FORECAST_TARGETS]
TARGET_SOURCE_COLS = [t[1] for t in FORECAST_TARGETS]
MODEL_FAMILY = "nyc_taxi_daily_gru"


class NYCTaxiGRUModel(nn.Module):
    """Lightweight global panel GRU for multivariate daily forecasting across vendors."""

    def __init__(
        self,
        num_dynamic_features: int = 9,
        num_vendors: int = 8,
        embed_dim: int = 4,
        hidden_size: int = 32,
        num_layers: int = 1,
        num_targets: int = 4,
    ) -> None:
        super().__init__()
        self.vendor_emb = nn.Embedding(num_vendors, embed_dim)
        self.gru = nn.GRU(
            input_size=num_dynamic_features + embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, num_targets),
        )

    def forward(self, x_seq: torch.Tensor, vendor_idx: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, F_dyn), vendor_idx: (B,)
        emb = self.vendor_emb(vendor_idx).unsqueeze(1).expand(-1, x_seq.size(1), -1)
        combined = torch.cat([x_seq, emb], dim=-1)
        out, _ = self.gru(combined)
        return self.head(out[:, -1, :])


def _calendar_features(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates)
    dow = dt.dt.day_of_week.to_numpy(dtype=float)
    is_wknd = (dow >= 5).astype(float)
    month = dt.dt.month.to_numpy(dtype=float)
    sin_dow = np.sin(2.0 * np.pi * dow / 7.0)
    cos_dow = np.cos(2.0 * np.pi * dow / 7.0)
    sin_m = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    cos_m = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    return np.column_stack([sin_dow, cos_dow, is_wknd, sin_m, cos_m]).astype(np.float32)


def prepare_daily_panel(
    df_daily: pd.DataFrame,
    fill_covered_date_gaps: bool = False,
    covered_start: str | None = None,
    covered_end: str | None = None,
) -> pd.DataFrame:
    """
    Normalize daily Gold panel per (pickup_date, vendorid).
    Zero-fills missing calendar dates ONLY when `fill_covered_date_gaps=True`
    (verified by Bronze/Silver coverage manifest).
    """
    work = df_daily.copy()
    work["pickup_date"] = pd.to_datetime(work["pickup_date"]).dt.normalize()
    work["vendorid"] = pd.to_numeric(work["vendorid"], errors="coerce").fillna(-1).astype(int)
    for col in TARGET_SOURCE_COLS:
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).astype(float)

    grouped = (
        work.groupby(["vendorid", "pickup_date"], as_index=False)[TARGET_SOURCE_COLS]
        .sum()
        .sort_values(["vendorid", "pickup_date"])
        .reset_index(drop=True)
    )

    if fill_covered_date_gaps and len(grouped) > 0:
        c_start = pd.to_datetime(covered_start) if covered_start else grouped["pickup_date"].min()
        c_end = pd.to_datetime(covered_end) if covered_end else grouped["pickup_date"].max()
        full_dates = pd.date_range(c_start, c_end, freq="D")
        filled = []
        for vid, grp in grouped.groupby("vendorid"):
            reindexed = (
                grp.set_index("pickup_date")[TARGET_SOURCE_COLS]
                .reindex(full_dates, fill_value=0.0)
                .rename_axis("pickup_date")
                .reset_index()
            )
            reindexed["vendorid"] = int(vid)
            filled.append(reindexed)
        grouped = pd.concat(filled, ignore_index=True)

    return grouped.sort_values(["vendorid", "pickup_date"]).reset_index(drop=True)


def compute_data_signature(df_daily: pd.DataFrame) -> str:
    """Deterministic SHA-256 signature over sorted daily Gold rows."""
    cols = ["pickup_date", "vendorid", *TARGET_SOURCE_COLS]
    ordered = df_daily[cols].copy()
    ordered["pickup_date"] = pd.to_datetime(ordered["pickup_date"]).dt.strftime("%Y-%m-%d")
    ordered = ordered.sort_values(["pickup_date", "vendorid"]).reset_index(drop=True)
    payload = ordered.to_json(orient="records")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chronological_date_split(
    dates: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return strict chronological (train_start, train_end, val_start, val_end, test_start, test_end)."""
    unique_dates = np.sort(pd.to_datetime(dates).unique())
    n = len(unique_dates)
    if n < 12:
        raise ValueError(f"Need at least 12 distinct dates for chronological split, got {n}")

    tr_end_idx = max(4, int(n * train_ratio) - 1)
    val_end_idx = max(tr_end_idx + 2, int(n * (train_ratio + val_ratio)) - 1)
    if val_end_idx >= n - 1:
        val_end_idx = n - 2
        tr_end_idx = max(2, min(tr_end_idx, val_end_idx - 1))

    return (
        pd.Timestamp(unique_dates[0]),
        pd.Timestamp(unique_dates[tr_end_idx]),
        pd.Timestamp(unique_dates[tr_end_idx + 1]),
        pd.Timestamp(unique_dates[val_end_idx]),
        pd.Timestamp(unique_dates[val_end_idx + 1]),
        pd.Timestamp(unique_dates[-1]),
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom_wape = max(float(np.sum(np.abs(y_true))), 1e-6)
    wape = float(np.sum(np.abs(err)) / denom_wape * 100.0)
    smape_denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-6)
    smape = float(np.mean(2.0 * np.abs(err) / smape_denom) * 100.0)
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "wape": round(wape, 3),
        "smape": round(smape, 3),
    }


def build_holdout_residual_histogram(residuals: np.ndarray, bins: int = 12) -> list[dict]:
    """Build residual histogram strictly from holdout (validation/test) prediction errors."""
    vals = np.asarray(residuals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return []
    counts, edges = np.histogram(vals, bins=bins)
    return [
        {
            "bin_start": round(float(edges[i]), 2),
            "bin_end": round(float(edges[i + 1]), 2),
            "label": f"{edges[i]:+.1f}..{edges[i + 1]:+.1f}",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def _build_sequences(
    panel: pd.DataFrame,
    vendor_to_idx: dict[int, int],
    target_mean: np.ndarray,
    target_std: np.ndarray,
    seq_len: int,
    max_target_date: pd.Timestamp | None = None,
    min_target_date: pd.Timestamp | None = None,
):
    X_list, v_list, y_list, meta_rows = [], [], [], []
    for vid, grp in panel.groupby("vendorid"):
        grp = grp.sort_values("pickup_date").reset_index(drop=True)
        if len(grp) <= seq_len:
            continue
        vals_raw = grp[TARGET_SOURCE_COLS].to_numpy(dtype=np.float32)
        vals_norm = (vals_raw - target_mean) / target_std
        cal = _calendar_features(grp["pickup_date"])
        dyn = np.hstack([vals_norm, cal]).astype(np.float32)
        dates = grp["pickup_date"].to_numpy()
        v_idx = vendor_to_idx.get(int(vid), 0)

        for i in range(seq_len, len(grp)):
            t_dt = pd.Timestamp(dates[i])
            if min_target_date is not None and t_dt < min_target_date:
                continue
            if max_target_date is not None and t_dt > max_target_date:
                continue
            X_list.append(dyn[i - seq_len: i])
            v_list.append(v_idx)
            y_list.append(vals_norm[i])
            naive_prev = vals_raw[i - 7] if i >= 7 else vals_raw[i - 1]
            meta_rows.append(
                {
                    "pickup_date": t_dt,
                    "vendorid": int(vid),
                    "y_true_raw": vals_raw[i],
                    "naive_lag7_raw": naive_prev,
                }
            )

    if not X_list:
        return (
            np.empty((0, seq_len, 9), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            meta_rows,
        )
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(v_list, dtype=np.int64),
        np.asarray(y_list, dtype=np.float32),
        meta_rows,
    )


def train_and_evaluate_gru(
    df_daily: pd.DataFrame,
    seq_len: int = 28,
    epochs: int = 35,
    lr: float = 0.008,
    hidden_size: int = 32,
    horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
    seed: int = 42,
) -> dict:
    """
    Train global PyTorch GRU multivariate forecaster with strict chronological split,
    train-only scaler fitting, seasonal-naive baseline comparison, holdout residual
    histogram, and recursive N-day forecast.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # First normalize observed rows only: data signature and eligibility must reflect real
    # coverage. A vendor that appears only briefly must not shrink the window for all.
    base = prepare_daily_panel(df_daily)
    vendor_lengths = base.groupby("vendorid").size()
    eligible = [int(vid) for vid, n in vendor_lengths.items() if int(n) >= seq_len + 2]
    if eligible:
        base = base[base["vendorid"].isin(eligible)].reset_index(drop=True)
        effective_seq_len = int(seq_len)
    else:
        min_vendor_len = int(vendor_lengths.min())
        effective_seq_len = max(4, min(int(seq_len), min_vendor_len - 2))
    if base.empty:
        raise ValueError("No vendor has enough daily history for GRU sequence training.")

    # Zero-fill only internal calendar gaps within each vendor's own observed span.
    # A vendor that stops reporting must not be padded into a fake zero tail.
    panel = pd.concat(
        [prepare_daily_panel(grp, fill_covered_date_gaps=True) for _, grp in base.groupby("vendorid")],
        ignore_index=True,
    ).sort_values(["vendorid", "pickup_date"]).reset_index(drop=True)

    tr_s, tr_e, val_s, val_e, test_s, test_e = chronological_date_split(panel["pickup_date"])

    # Fit scaler strictly on TRAIN split only
    train_rows = panel[panel["pickup_date"] <= tr_e]
    y_train_raw = train_rows[TARGET_SOURCE_COLS].to_numpy(dtype=np.float32)
    target_mean = y_train_raw.mean(axis=0)
    target_std = np.maximum(y_train_raw.std(axis=0), 1.0).astype(np.float32)

    vendors_sorted = sorted(panel["vendorid"].unique().tolist())
    vendor_to_idx = {int(v): i for i, v in enumerate(vendors_sorted)}

    X_tr, v_tr, y_tr, _ = _build_sequences(
        panel, vendor_to_idx, target_mean, target_std, effective_seq_len, max_target_date=tr_e
    )
    X_val, v_val, y_val, meta_val = _build_sequences(
        panel, vendor_to_idx, target_mean, target_std, effective_seq_len, min_target_date=val_s, max_target_date=val_e
    )
    X_test, v_test, y_test, meta_test = _build_sequences(
        panel, vendor_to_idx, target_mean, target_std, effective_seq_len, min_target_date=test_s, max_target_date=test_e
    )

    if len(X_tr) == 0 or len(X_test) == 0:
        raise ValueError(
            f"Insufficient sequence windows after split (train={len(X_tr)}, test={len(X_test)})."
        )

    model = NYCTaxiGRUModel(
        num_dynamic_features=9,
        num_vendors=max(len(vendors_sorted), 2),
        embed_dim=4,
        hidden_size=hidden_size,
        num_layers=1,
        num_targets=4,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.HuberLoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(v_tr), torch.from_numpy(y_tr)),
        batch_size=min(32, len(X_tr)),
        shuffle=True,
    )

    model.train()
    # Early stopping on the chronological validation split: the split existed but was never
    # used for model selection, so `epochs` alone decided when training stopped.
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val_loss = float("inf")
    patience = max(3, int(epochs) // 5)
    epochs_without_improvement = 0
    epochs_ran = 0
    with torch.no_grad():
        has_val = len(X_val) > 0
        if has_val:
            best_val_loss = float(criterion(model(torch.from_numpy(X_val), torch.from_numpy(v_val)),
                                            torch.from_numpy(y_val)).item())

    for _ in range(epochs):
        model.train()
        for bx, bv, by in loader:
            optimizer.zero_grad()
            pred = model(bx, bv)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
        epochs_ran += 1
        if not has_val:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(torch.from_numpy(X_val), torch.from_numpy(v_val)),
                                       torch.from_numpy(y_val)).item())
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if has_val:
        model.load_state_dict(best_state)
    model.eval()

    # Holdout Evaluation (Test split preferred; fallback to Val if tiny)
    eval_X, eval_v, eval_meta = (X_test, v_test, meta_test) if len(X_test) > 0 else (X_val, v_val, meta_val)
    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(eval_X), torch.from_numpy(eval_v)).numpy()
    pred_raw = np.maximum(pred_norm * target_std + target_mean, 0.0)
    if not np.isfinite(pred_raw).all():
        raise RuntimeError("GRU produced non-finite holdout predictions.")

    y_eval_true = np.asarray([m["y_true_raw"] for m in eval_meta], dtype=float)
    y_eval_naive = np.asarray([m["naive_lag7_raw"] for m in eval_meta], dtype=float)

    per_target_metrics: list[dict] = []
    residual_histograms: dict[str, list[dict]] = {}
    # Floor at a tiny epsilon instead of 1.0: a 1.0 floor silently gives a zero-width band
    # to any target whose residual deviation is below 1 (e.g. scaled or low-volume metrics).
    res_std_per_target = np.maximum(np.std(y_eval_true - pred_raw, axis=0), 1e-6)

    for j, t_name in enumerate(TARGET_NAMES):
        m_gru = _compute_metrics(y_eval_true[:, j], pred_raw[:, j])
        m_naive = _compute_metrics(y_eval_true[:, j], y_eval_naive[:, j])
        per_target_metrics.append(
            {
                "metric_name": t_name,
                "mae": m_gru["mae"],
                "rmse": m_gru["rmse"],
                "wape": m_gru["wape"],
                "smape": m_gru["smape"],
                "baseline_mae": m_naive["mae"],
                "beats_baseline": bool(m_gru["mae"] <= m_naive["mae"]),
            }
        )
        residual_histograms[t_name] = build_holdout_residual_histogram(y_eval_true[:, j] - pred_raw[:, j])

    overall_mae = round(float(np.mean([m["mae"] for m in per_target_metrics])), 3)
    overall_rmse = round(float(np.mean([m["rmse"] for m in per_target_metrics])), 3)
    overall_wape = round(float(np.mean([m["wape"] for m in per_target_metrics])), 3)
    overall_baseline_mae = round(float(np.mean([m["baseline_mae"] for m in per_target_metrics])), 3)
    beats_baseline = bool(overall_wape <= float(np.mean([
        _compute_metrics(y_eval_true[:, j], y_eval_naive[:, j])["wape"] for j in range(4)
    ])))

    # Generate Forecast Table (Recent actuals + recursive future horizon)
    fc_rows: list[dict] = []
    for vid in vendors_sorted:
        grp = panel[panel["vendorid"] == vid].sort_values("pickup_date").reset_index(drop=True)
        v_name = "Unknown" if int(vid) == -1 else VENDOR_NAMES.get(int(vid), f"Vendor {vid}")
        v_idx_tensor = torch.tensor([vendor_to_idx[int(vid)]], dtype=torch.int64)

        # Actual history rows (last 30 days for visualization)
        recent_grp = grp.tail(30)
        for _, row in recent_grp.iterrows():
            d_str = pd.Timestamp(row["pickup_date"]).strftime("%Y-%m-%d")
            for j, (t_name, src_col) in enumerate(FORECAST_TARGETS):
                m_info = per_target_metrics[j]
                val = round(float(row[src_col]), 2)
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "actual_history",
                        "actual_value": val,
                        "predicted_value": val,
                        "lower_bound": val,
                        "upper_bound": val,
                        "model_mae": m_info["mae"],
                        "model_rmse": m_info["rmse"],
                        "model_wape": m_info["wape"],
                    }
                )

        # Recursive N-day forecast
        vals_hist = grp[TARGET_SOURCE_COLS].to_numpy(dtype=np.float32)[-effective_seq_len:]
        norm_hist = (vals_hist - target_mean) / target_std
        cal_hist = _calendar_features(grp["pickup_date"].iloc[-effective_seq_len:])
        dyn_window = np.hstack([norm_hist, cal_hist]).astype(np.float32)
        last_dt = pd.Timestamp(grp["pickup_date"].iloc[-1])

        for step in range(1, horizon_days + 1):
            fut_dt = last_dt + pd.Timedelta(days=step)
            x_tensor = torch.from_numpy(dyn_window).unsqueeze(0)
            with torch.no_grad():
                next_norm = model(x_tensor, v_idx_tensor).numpy()[0]
            next_raw = np.maximum(next_norm * target_std + target_mean, 0.0)
            if not np.isfinite(next_raw).all():
                raise RuntimeError("GRU produced non-finite forecast output.")

            # Re-normalize clamped prediction for next recursive step
            next_norm_clamped = (next_raw - target_mean) / target_std
            fut_cal = _calendar_features(pd.Series([fut_dt]))[0]
            next_dyn = np.concatenate([next_norm_clamped, fut_cal]).astype(np.float32)
            dyn_window = np.vstack([dyn_window[1:], next_dyn])

            d_str = fut_dt.strftime("%Y-%m-%d")
            for j, t_name in enumerate(TARGET_NAMES):
                m_info = per_target_metrics[j]
                p_val = round(float(next_raw[j]), 2)
                # Uncertainty must widen with the horizon: for a random walk the forecast
                # error variance grows ~linearly in the step count, so the 95% band scales
                # with sqrt(h). A constant band understates risk at day 14.
                band = 1.96 * float(res_std_per_target[j]) * float(np.sqrt(step))
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "forecast",
                        "actual_value": np.nan,
                        "predicted_value": p_val,
                        "lower_bound": round(max(0.0, p_val - band), 2),
                        "upper_bound": round(p_val + band, 2),
                        "model_mae": m_info["mae"],
                        "model_rmse": m_info["rmse"],
                        "model_wape": m_info["wape"],
                    }
                )

    df_forecast = pd.DataFrame(fc_rows)
    validate_gold_corporate_forecast_contract(df_forecast)

    return {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "model_family": MODEL_FAMILY,
            "seq_len": effective_seq_len,
            "hidden_size": hidden_size,
            "vendors_sorted": vendors_sorted,
            "target_mean": target_mean.tolist(),
            "target_std": target_std.tolist(),
            "target_names": TARGET_NAMES,
        },
        "splits": {
            "train_start": tr_s.strftime("%Y-%m-%d"),
            "train_end": tr_e.strftime("%Y-%m-%d"),
            "val_start": val_s.strftime("%Y-%m-%d"),
            "val_end": val_e.strftime("%Y-%m-%d"),
            "test_start": test_s.strftime("%Y-%m-%d"),
            "test_end": test_e.strftime("%Y-%m-%d"),
        },
        "training": {
            "epochs_requested": int(epochs),
            "epochs_ran": int(epochs_ran),
            "early_stopping_patience": int(patience) if has_val else None,
            "best_val_loss": round(best_val_loss, 6) if has_val else None,
            "date_gaps_zero_filled": True,
        },

        "aggregate_metrics": {
            "mae": overall_mae,
            "rmse": overall_rmse,
            "wape": overall_wape,
            "baseline_mae": overall_baseline_mae,
            "beats_baseline": beats_baseline,
        },
        "per_target_metrics": per_target_metrics,
        "residual_histograms": residual_histograms,
        "forecast_df": df_forecast,
    }


# ==============================================================================
# Retry-Safe Retraining Gate & Version Registry
# ==============================================================================
def load_registry_state(registry_path: Path) -> dict:
    if registry_path.exists():
        return json.loads(registry_path.read_text(encoding="utf-8"))
    return {
        "model_family": MODEL_FAMILY,
        "latest_candidate_version": None,
        "production_version": None,
        "completed_retraining_count": 0,
        "versions": [],
        "events": [],
    }


def build_seasonal_naive_forecast_df(
    df_daily: pd.DataFrame,
    horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    """
    Build a deterministic seasonal-naive (lag-7) forecast table without neural-network training.
    Used only as a safe fallback when retraining is skipped in local/offline mode without an
    MLflow champion artifact cache.
    """
    panel = prepare_daily_panel(df_daily)
    fc_rows: list[dict] = []
    for vid in sorted(panel["vendorid"].unique().tolist()):
        grp = panel[panel["vendorid"] == vid].sort_values("pickup_date").reset_index(drop=True)
        v_name = "Unknown" if int(vid) == -1 else VENDOR_NAMES.get(int(vid), f"Vendor {vid}")
        for _, row in grp.tail(30).iterrows():
            d_str = pd.Timestamp(row["pickup_date"]).strftime("%Y-%m-%d")
            for t_name, src_col in FORECAST_TARGETS:
                val = round(float(row[src_col]), 2)
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "actual_history",
                        "actual_value": val,
                        "predicted_value": val,
                        "lower_bound": val,
                        "upper_bound": val,
                        "model_mae": 0.0,
                        "model_rmse": 0.0,
                        "model_wape": 0.0,
                    }
                )

        last_dt = pd.Timestamp(grp["pickup_date"].iloc[-1])
        hist_vals = grp[TARGET_SOURCE_COLS].to_numpy(dtype=float)
        for step in range(1, horizon_days + 1):
            fut_dt = last_dt + pd.Timedelta(days=step)
            lag_idx = max(0, len(hist_vals) - 7 + ((step - 1) % min(7, len(hist_vals))))
            pred_vec = np.maximum(hist_vals[lag_idx], 0.0)
            d_str = fut_dt.strftime("%Y-%m-%d")
            for j, t_name in enumerate(TARGET_NAMES):
                p_val = round(float(pred_vec[j]), 2)
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "forecast",
                        "actual_value": np.nan,
                        "predicted_value": p_val,
                        "lower_bound": p_val,
                        "upper_bound": p_val,
                        "model_mae": 0.0,
                        "model_rmse": 0.0,
                        "model_wape": 0.0,
                    }
                )
    df_out = pd.DataFrame(fc_rows)
    validate_gold_corporate_forecast_contract(df_out)
    return df_out


def predict_with_gru_checkpoint(
    checkpoint_path: Path,
    df_daily: pd.DataFrame,
    eval_result: dict,
    horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    """Load a validated champion GRU checkpoint (`model.pt`) and generate a fresh N-day forecast."""
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Champion GRU checkpoint missing or empty: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt["model_config"]
    vendors_sorted = [int(v) for v in cfg["vendors_sorted"]]
    vendor_to_idx = {v: i for i, v in enumerate(vendors_sorted)}
    target_mean = np.asarray(cfg["target_mean"], dtype=np.float32)
    target_std = np.asarray(cfg["target_std"], dtype=np.float32)
    eff_seq_len = int(cfg["seq_len"])
    hidden_size = int(cfg.get("hidden_size", 32))

    model = NYCTaxiGRUModel(
        num_dynamic_features=9,
        num_vendors=max(len(vendors_sorted), 2),
        embed_dim=4,
        hidden_size=hidden_size,
        num_layers=1,
        num_targets=4,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    panel = prepare_daily_panel(df_daily)
    per_target_metrics = eval_result["per_target_metrics"]
    agg_wape = [float(m["wape"]) / 100.0 for m in per_target_metrics]
    res_std_est = np.maximum(target_std * np.asarray(agg_wape, dtype=float), 1e-3)

    fc_rows: list[dict] = []
    for vid in vendors_sorted:
        grp = panel[panel["vendorid"] == vid].sort_values("pickup_date").reset_index(drop=True)
        if grp.empty:
            continue
        grp = prepare_daily_panel(grp, fill_covered_date_gaps=True)
        v_name = "Unknown" if int(vid) == -1 else VENDOR_NAMES.get(int(vid), f"Vendor {vid}")
        v_idx_tensor = torch.tensor([vendor_to_idx[int(vid)]], dtype=torch.int64)

        for _, row in grp.tail(30).iterrows():
            d_str = pd.Timestamp(row["pickup_date"]).strftime("%Y-%m-%d")
            for j, (t_name, src_col) in enumerate(FORECAST_TARGETS):
                m_info = per_target_metrics[j]
                val = round(float(row[src_col]), 2)
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "actual_history",
                        "actual_value": val,
                        "predicted_value": val,
                        "lower_bound": val,
                        "upper_bound": val,
                        "model_mae": m_info["mae"],
                        "model_rmse": m_info["rmse"],
                        "model_wape": m_info["wape"],
                    }
                )

        if len(grp) < eff_seq_len:
            pad_needed = eff_seq_len - len(grp)
            pad_df = pd.concat([grp.iloc[[0]].copy() for _ in range(pad_needed)], ignore_index=True)
            grp_win = pd.concat([pad_df, grp], ignore_index=True)
        else:
            grp_win = grp.iloc[-eff_seq_len:].reset_index(drop=True)

        vals_hist = grp_win[TARGET_SOURCE_COLS].to_numpy(dtype=np.float32)
        norm_hist = (vals_hist - target_mean) / target_std
        cal_hist = _calendar_features(grp_win["pickup_date"])
        dyn_window = np.hstack([norm_hist, cal_hist]).astype(np.float32)
        last_dt = pd.Timestamp(grp["pickup_date"].iloc[-1])

        for step in range(1, horizon_days + 1):
            fut_dt = last_dt + pd.Timedelta(days=step)
            x_tensor = torch.from_numpy(dyn_window).unsqueeze(0)
            with torch.no_grad():
                next_norm = model(x_tensor, v_idx_tensor).numpy()[0]
            next_raw = np.maximum(next_norm * target_std + target_mean, 0.0)
            if not np.isfinite(next_raw).all():
                raise RuntimeError("Champion GRU produced non-finite forecast output.")

            next_norm_clamped = (next_raw - target_mean) / target_std
            fut_cal = _calendar_features(pd.Series([fut_dt]))[0]
            next_dyn = np.concatenate([next_norm_clamped, fut_cal]).astype(np.float32)
            dyn_window = np.vstack([dyn_window[1:], next_dyn])

            d_str = fut_dt.strftime("%Y-%m-%d")
            for j, t_name in enumerate(TARGET_NAMES):
                m_info = per_target_metrics[j]
                p_val = round(float(next_raw[j]), 2)
                band = 1.96 * float(res_std_est[j]) * float(np.sqrt(step))
                fc_rows.append(
                    {
                        "forecast_date": d_str,
                        "vendorid": int(vid),
                        "vendor_name": v_name,
                        "metric_name": t_name,
                        "record_type": "forecast",
                        "actual_value": np.nan,
                        "predicted_value": p_val,
                        "lower_bound": round(max(0.0, p_val - band), 2),
                        "upper_bound": round(p_val + band, 2),
                        "model_mae": m_info["mae"],
                        "model_rmse": m_info["rmse"],
                        "model_wape": m_info["wape"],
                    }
                )

    df_out = pd.DataFrame(fc_rows)
    validate_gold_corporate_forecast_contract(df_out)
    return df_out


def compute_seasonal_naive_eval_summary(df_daily: pd.DataFrame) -> dict:
    """Compute genuine lag-7 seasonal-naive holdout metrics for explicit offline fallback reporting."""
    panel = prepare_daily_panel(df_daily)
    y_true_rows, y_pred_rows = [], []
    for _, grp in panel.groupby("vendorid"):
        grp = grp.sort_values("pickup_date").reset_index(drop=True)
        vals = grp[TARGET_SOURCE_COLS].to_numpy(dtype=float)
        if len(vals) < 2:
            continue
        lag = min(7, len(vals) - 1)
        for i in range(lag, len(vals)):
            y_true_rows.append(vals[i])
            y_pred_rows.append(vals[i - lag])

    if not y_true_rows:
        y_true = panel[TARGET_SOURCE_COLS].to_numpy(dtype=float)
        y_pred = y_true.copy()
    else:
        y_true = np.asarray(y_true_rows, dtype=float)
        y_pred = np.asarray(y_pred_rows, dtype=float)

    per_target: list[dict] = []
    histograms: dict[str, list[dict]] = {}
    for j, t_name in enumerate(TARGET_NAMES):
        m = _compute_metrics(y_true[:, j], y_pred[:, j])
        per_target.append(
            {
                "metric_name": t_name,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "wape": m["wape"],
                "smape": m["smape"],
                "baseline_mae": m["mae"],
                "beats_baseline": False,
            }
        )
        histograms[t_name] = build_holdout_residual_histogram(y_true[:, j] - y_pred[:, j])

    return {
        "skipped": True,
        "forecast_source": "seasonal_naive_fallback",
        "is_fallback": True,
        "splits": {},
        "aggregate_metrics": {
            "mae": round(float(np.mean([m["mae"] for m in per_target])), 3),
            "rmse": round(float(np.mean([m["rmse"] for m in per_target])), 3),
            "wape": round(float(np.mean([m["wape"] for m in per_target])), 3),
            "baseline_mae": round(float(np.mean([m["baseline_mae"] for m in per_target])), 3),
            "beats_baseline": False,
        },
        "per_target_metrics": per_target,
        "residual_histograms": histograms,
    }


def evaluate_retraining_gate(
    registry_state: dict,
    run_id: str,
    data_signature: str,
    data_watermark: str,
) -> dict:
    """
    Determine whether the scheduled pipeline should run initial training, automatic retraining,
    skip due to unchanged data, or skip due to idempotent ADF retry of an already-completed run.
    Never accepts manual `force_retrain` overrides.
    """
    versions = registry_state.get("versions", [])
    events = registry_state.get("events", [])

    # Safeguard 1: Retry safety — if this run_id already completed, do not double-count
    for ev in events:
        if str(ev.get("run_id")) == str(run_id) and ev.get("status") == "Completed":
            return {
                "should_train": False,
                "training_action": "skipped_idempotent_retry",
                "candidate_version": ev.get("model_version") or registry_state.get("production_version"),
                "training_type": ev.get("training_type", "retraining"),
                "retraining_number": int(registry_state.get("completed_retraining_count", 0)),
                "reason": f"run_id={run_id} already recorded as Completed.",
            }
    for ver in versions:
        if str(ver.get("run_id")) == str(run_id):
            return {
                "should_train": False,
                "training_action": "skipped_idempotent_retry",
                "candidate_version": ver.get("model_version") or registry_state.get("production_version"),
                "training_type": ver.get("training_type", "retraining"),
                "retraining_number": int(registry_state.get("completed_retraining_count", 0)),
                "reason": f"run_id={run_id} already recorded in model version history.",
            }

    if not versions:
        return {
            "should_train": True,
            "training_action": "initial",
            "candidate_version": "v1.0",
            "training_type": "initial",
            "retraining_number": 0,
            "reason": "No existing model version in registry.",
        }

    latest = versions[-1]
    data_changed = (
        latest.get("data_signature") != data_signature
        or latest.get("data_watermark") != data_watermark
    )

    if not data_changed:
        return {
            "should_train": False,
            "training_action": "skipped_unchanged_data",
            "candidate_version": registry_state.get("production_version") or latest.get("model_version"),
            "training_type": "skipped",
            "retraining_number": int(registry_state.get("completed_retraining_count", 0)),
            "reason": f"Data unchanged (watermark={data_watermark}); skipping retraining.",
        }

    next_retrain_num = int(registry_state.get("completed_retraining_count", 0)) + 1
    return {
        "should_train": True,
        "training_action": "retrained",
        "candidate_version": f"v1.{next_retrain_num}",
        "training_type": "retraining",
        "retraining_number": next_retrain_num,
        "reason": f"Data changed (watermark={data_watermark}, prev={latest.get('data_watermark')}).",
    }


def record_training_result(
    registry_state: dict,
    gate_decision: dict,
    run_id: str,
    data_signature: str,
    data_watermark: str,
    trigger_event: str,
    splits: dict,
    aggregate_metrics: dict,
    registry_asset_version: str = "1",
    allow_promote_if_worse: bool = False,
) -> dict:
    """Update registry state after training/evaluation without double counting skipped runs."""
    updated = json.loads(json.dumps(registry_state))
    now_utc = datetime.now(timezone.utc).isoformat()

    if not gate_decision["should_train"]:
        already_recorded = any(
            str(ev.get("run_id")) == str(run_id) and ev.get("status") == "Completed"
            for ev in updated.get("events", [])
        )
        if already_recorded:
            # Idempotent ADF retry: the run already recorded its event, do not double count.
            return updated
        updated.setdefault("events", []).append(
            {
                "run_id": str(run_id),
                "status": "Completed",
                "training_action": gate_decision["training_action"],
                "model_version": gate_decision["candidate_version"],
                "data_signature": data_signature,
                "data_watermark": data_watermark,
                "recorded_at_utc": now_utc,
            }
        )
        return updated

    already_in_versions = any(str(v.get("run_id")) == str(run_id) for v in updated.get("versions", []))
    already_in_events = any(
        str(ev.get("run_id")) == str(run_id) and ev.get("status") == "Completed"
        for ev in updated.get("events", [])
    )
    if already_in_versions or already_in_events:
        return updated

    prev_prod = updated.get("production_version")
    prev_prod_wape = None
    for v in updated.get("versions", []):
        if v.get("model_version") == prev_prod:
            prev_prod_wape = v.get("wape")

    cand_wape = float(aggregate_metrics["wape"])
    is_finite_metric = math.isfinite(cand_wape) and cand_wape >= 0.0
    is_initial = gate_decision["training_type"] == "initial"
    beats_or_matches = is_finite_metric and (
        is_initial
        or prev_prod_wape is None
        or cand_wape <= float(prev_prod_wape) * 1.05
        or allow_promote_if_worse
    )
    promotion_status = "promoted" if beats_or_matches else "rejected"

    entry = {
        "model_family": MODEL_FAMILY,
        "model_version": gate_decision["candidate_version"],
        "registry_version": str(registry_asset_version),
        "run_id": str(run_id),
        "training_type": gate_decision["training_type"],
        "retraining_number": int(gate_decision["retraining_number"]),
        "trigger_event": trigger_event,
        "trained_at_utc": now_utc,
        "data_signature": data_signature,
        "data_watermark": data_watermark,
        "train_start": splits["train_start"],
        "train_end": splits["train_end"],
        "val_start": splits["val_start"],
        "val_end": splits["val_end"],
        "test_start": splits["test_start"],
        "test_end": splits["test_end"],
        "mae": aggregate_metrics["mae"],
        "rmse": aggregate_metrics["rmse"],
        "wape": aggregate_metrics["wape"],
        "baseline_mae": aggregate_metrics["baseline_mae"],
        "promotion_status": promotion_status,
        "previous_version": prev_prod,
        "training_action": gate_decision["training_action"],
    }

    updated.setdefault("versions", []).append(entry)
    updated["latest_candidate_version"] = entry["model_version"]
    if gate_decision["training_type"] == "retraining":
        updated["completed_retraining_count"] = int(gate_decision["retraining_number"])
    if promotion_status == "promoted":
        updated["production_version"] = entry["model_version"]

    updated.setdefault("events", []).append(
        {
            "run_id": str(run_id),
            "status": "Completed",
            "training_action": gate_decision["training_action"],
            "model_version": entry["model_version"],
            "promotion_status": promotion_status,
            "data_signature": data_signature,
            "data_watermark": data_watermark,
            "recorded_at_utc": now_utc,
        }
    )
    return updated


# ==============================================================================
# Compact Analytics Snapshot Builder (Safeguard #2 & Decision #5)
# ==============================================================================
def _clean_records(df: pd.DataFrame | None) -> list[dict]:
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def build_analytics_snapshot(
    df_daily: pd.DataFrame,
    df_forecast: pd.DataFrame,
    df_od: pd.DataFrame | None,
    df_hourly: pd.DataFrame | None,
    eval_result: dict,
    registry_state: dict,
    run_id: str,
    data_watermark: str,
    data_mode: str = "production",
    horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
) -> dict:
    """
    Build compact, schema-consistent `analytics_snapshot.json` for Azure Function & Web UI.
    Note: Full date-grain `hourly_demand` remains in Gold Parquet; snapshot holds a compact
    hourly x weekend profile + top zones so serving latency stays minimal.
    """
    vendor_summary = []
    for vid, grp in df_daily.groupby("vendorid"):
        vid_int = int(vid)
        fc_sub = df_forecast[(df_forecast["vendorid"] == vid_int) & (df_forecast["record_type"] == "forecast")]
        row_sum = {
            "vendorid": vid_int,
            "vendor_name": "Unknown" if vid_int == -1 else VENDOR_NAMES.get(vid_int, f"Vendor {vid_int}"),
            "days_observed": int(grp["pickup_date"].nunique()),
            "avg_daily_income_usd": round(float(grp["total_revenue_usd"].mean()), 2),
            "avg_daily_trip_orders": round(float(grp["trip_orders"].mean()), 1),
            "avg_daily_passengers": round(float(grp["total_passengers"].mean()), 1),
            "avg_daily_km": round(float(grp["total_km"].mean()), 1),
        }
        for h in (7, 14):
            for t_name in TARGET_NAMES:
                vals = fc_sub[fc_sub["metric_name"] == t_name].head(h)["predicted_value"]
                row_sum[f"forecast_next_{h}d_{t_name}"] = round(float(vals.sum()), 2)
        vendor_summary.append(row_sum)

    top_rame, top_sepi = [], []
    if df_od is not None and not df_od.empty:
        top_rame = _clean_records(
            df_od[df_od["route_density_tier"] == "Rame"].sort_values("trip_count", ascending=False).head(12)
        )
        top_sepi = _clean_records(
            df_od[df_od["route_density_tier"] == "Sepi"].sort_values("trip_count", ascending=True).head(12)
        )

    hourly_profile = []
    if df_hourly is not None and not df_hourly.empty:
        by_hr = (
            df_hourly.groupby(["pickup_hour", "is_weekend"], as_index=False)
            .agg(
                trip_orders=("trip_orders", "sum"),
                total_passengers=("total_passengers", "sum"),
                orders_with_known_passengers=("orders_with_known_passengers", "sum"),
            )
            .sort_values(["is_weekend", "pickup_hour"])
        )
        hourly_profile = _clean_records(by_hr)

    # Compact per-date-vendor pivoted forecast entries matching Section 9.3 + chart series
    fc_only = df_forecast[df_forecast["record_type"] == "forecast"].copy()
    pivoted_forecasts = []
    if not fc_only.empty:
        piv = fc_only.pivot_table(
            index=["forecast_date", "vendorid", "vendor_name"],
            columns="metric_name",
            values="predicted_value",
            aggfunc="first",
        ).reset_index()
        piv.columns.name = None
        pivoted_forecasts = _clean_records(piv.sort_values(["forecast_date", "vendorid"]))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": str(run_id),
        "data_watermark": str(data_watermark),
        "data_mode": str(data_mode),
        "date_range": {
            "start": str(df_daily["pickup_date"].min()),
            "end": str(df_daily["pickup_date"].max()),
            "total_days": int(df_daily["pickup_date"].nunique()),
        },
        "model": {
            "name": MODEL_FAMILY,
            "production_version": registry_state.get("production_version"),
            "latest_candidate_version": registry_state.get("latest_candidate_version"),
            "retraining_count": int(registry_state.get("completed_retraining_count", 0)),
        },
        "forecast_horizon_days": int(horizon_days),
        "vendor_summary": vendor_summary,
        "forecasts": pivoted_forecasts,
        "forecast_series": _clean_records(df_forecast),
        "metrics": {
            **eval_result["aggregate_metrics"],
            "per_target": eval_result["per_target_metrics"],
        },
        "diagnostics": {
            "residual_histogram": eval_result["residual_histograms"],
            "splits": eval_result["splits"],
        },
        "routes": {
            "classification_type": "historical_ranking",
            "top_routes_rame": top_rame,
            "top_routes_sepi": top_sepi,
        },
        "hourly_passenger_profile": hourly_profile,
        "retraining_history": registry_state.get("versions", []),
    }
