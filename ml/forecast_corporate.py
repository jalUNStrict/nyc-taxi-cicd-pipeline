"""
Forecasting Pendapatan Harian, Jumlah Penumpang, & Total KM per Argo (Corporate / VendorID),
serta Pembangunan Analytics Snapshot untuk Serving Azure Functions & Web UI.

Menggunakan agregat harian populasi penuh dari `gold/daily_corporate_argo/`, `gold/od_route_summary/`,
dan `gold/hourly_demand/` hasil tahap sekuensial `src.medallion` (Bronze -> Silver -> Gold).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_CONTAINER, BASE_DIR, VENDOR_NAMES
from src.upload_blob import sync_directory_to_blob, upload_file_to_blob
from src.validate import validate_gold_corporate_forecast_contract

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Corporate-Forecast-Pipeline")

GOLD_OUT_ROOT = BASE_DIR / "data" / "gold_outputs"
PRODUCTION_MODEL_DIR = BASE_DIR / "models" / "production"

FORECAST_TARGETS = [
    ("daily_income_usd", "total_revenue_usd"),
    ("daily_passengers", "total_passengers"),
    ("daily_km", "total_km"),
]

FORECAST_FEATURE_COLS = [
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "sin_doy",
    "cos_doy",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_std_7",
]


def _make_ts_features(df_vendor: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = df_vendor.copy()
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.groupby("pickup_date", as_index=False)[target_col].sum().sort_values("pickup_date")

    if len(df) >= 2:
        full_dates = pd.date_range(df["pickup_date"].min(), df["pickup_date"].max(), freq="D")
        df = df.set_index("pickup_date").reindex(full_dates, fill_value=0.0).rename_axis("pickup_date").reset_index()

    dt = pd.to_datetime(df["pickup_date"])
    doy = dt.dt.day_of_year.to_numpy(dtype=float)
    df["day_of_week"] = dt.dt.day_of_week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["day_of_month"] = dt.dt.day.astype(int)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 366.0)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 366.0)

    vals = pd.to_numeric(df[target_col], errors="coerce").astype(float)
    # Lags are strictly causal: no backward fill (bfill would leak future values).
    # The first `lag_7` rows cannot be modelled and are dropped explicitly below.
    df["lag_1"] = vals.shift(1)
    df["lag_7"] = vals.shift(7)
    df["rolling_mean_7"] = vals.shift(1).rolling(window=7, min_periods=1).mean()
    df["rolling_std_7"] = vals.shift(1).rolling(window=7, min_periods=1).std().fillna(0.0)
    df["y"] = vals
    df = df.dropna(subset=[*FORECAST_FEATURE_COLS, "y"]).reset_index(drop=True)
    return df


def _fit_best_forecaster(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """Pilih model terbaik pada holdout kronologis (XGBoost, Ridge, MLP)."""
    candidates = [
        (
            "XGBRegressor",
            XGBRegressor(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.06,
                subsample=0.9,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        ("Ridge", Ridge(alpha=2.0)),
        (
            "MLPRegressor",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPRegressor(
                            hidden_layer_sizes=(32, 16),
                            activation="relu",
                            alpha=1e-3,
                            learning_rate_init=0.01,
                            max_iter=600,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]
    best = None
    for name, mdl in candidates:
        try:
            mdl.fit(X_train, y_train)
            preds = np.nan_to_num(np.maximum(mdl.predict(X_val), 0.0), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception as exc:  # keep the pipeline alive if one candidate fails
            logger.warning(f"Kandidat model {name} gagal dilatih: {exc}")
            continue
        mae = float(mean_absolute_error(y_val, preds))
        if best is None or mae < best["mae"]:
            rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
            denom = np.maximum(np.abs(y_val), 1.0)
            mape = float(np.mean(np.abs(y_val - preds) / denom) * 100.0)
            r2 = float(r2_score(y_val, preds)) if len(y_val) >= 2 else 0.0
            res_std = float(max(np.std(y_val - preds), 1.0))
            best = {
                "model_name": name,
                "model": mdl,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape": round(mape, 2),
                "r2": round(r2, 4),
                "res_std": res_std,
            }
    if best is None:
        raise RuntimeError("Semua kandidat model forecasting gagal dilatih.")
    return best


def forecast_vendor_metric(
    df_vendor: pd.DataFrame,
    vendorid: int,
    metric_name: str,
    source_col: str,
    horizon_days: int = 14,
) -> tuple[pd.DataFrame, dict]:
    """Latih model time-series lag & kalender per Argo (VendorID) lalu proyeksikan N hari ke depan."""
    feat_df = _make_ts_features(df_vendor, source_col)
    n = len(feat_df)
    split_idx = max(7, int(n * 0.80))
    if split_idx >= n:
        split_idx = max(1, n - 1)

    X_all = feat_df[FORECAST_FEATURE_COLS].to_numpy(dtype=float)
    y_all = feat_df["y"].to_numpy(dtype=float)

    best = _fit_best_forecaster(
        X_all[:split_idx],
        y_all[:split_idx],
        X_all[split_idx:],
        y_all[split_idx:],
    )
    # Seasonal-naive baseline (lag-7) on the same holdout window.
    y_val = y_all[split_idx:]
    naive_vals = feat_df["lag_7"].to_numpy(dtype=float)[split_idx:]
    naive_mae = float(mean_absolute_error(y_val, naive_vals)) if len(y_val) else float("inf")

    model = best["model"]
    # Refit on full observed history after holdout calibration
    model.fit(X_all, y_all)
    hist_preds = np.nan_to_num(np.maximum(model.predict(X_all), 0.0), nan=0.0, posinf=0.0, neginf=0.0)

    vendor_name = VENDOR_NAMES.get(int(vendorid), f"Vendor {vendorid}")
    band = 1.96 * best["res_std"]

    rows = []
    for idx, row in feat_df.iterrows():
        pred_v = round(float(hist_preds[idx]), 2)
        rows.append(
            {
                "forecast_date": pd.to_datetime(row["pickup_date"]).strftime("%Y-%m-%d"),
                "vendorid": int(vendorid),
                "vendor_name": vendor_name,
                "metric_name": metric_name,
                "record_type": "actual_history",
                "actual_value": round(float(row["y"]), 2),
                "predicted_value": pred_v,
                "lower_bound": round(max(0.0, pred_v - band), 2),
                "upper_bound": round(pred_v + band, 2),
                "model_mae": best["mae"],
                "model_mape": best["mape"],
            }
        )

    # Recursive horizon forecast
    history_vals = list(y_all)
    last_dt = pd.to_datetime(feat_df["pickup_date"].iloc[-1])
    for step in range(1, horizon_days + 1):
        fut_dt = last_dt + pd.Timedelta(days=step)
        doy = float(fut_dt.day_of_year)
        lag_1 = float(history_vals[-1])
        lag_7 = float(history_vals[-7]) if len(history_vals) >= 7 else lag_1
        win_7 = history_vals[-7:]
        rmean_7 = float(np.mean(win_7))
        rstd_7 = float(np.std(win_7)) if len(win_7) > 1 else 0.0
        dow = int(fut_dt.day_of_week)

        x_fut = np.array(
            [
                [
                    dow,
                    int(dow >= 5),
                    int(fut_dt.month),
                    int(fut_dt.day),
                    np.sin(2.0 * np.pi * doy / 366.0),
                    np.cos(2.0 * np.pi * doy / 366.0),
                    lag_1,
                    lag_7,
                    rmean_7,
                    rstd_7,
                ]
            ],
            dtype=float,
        )
        pred_fut = round(max(0.0, float(model.predict(x_fut)[0])), 2)
        history_vals.append(pred_fut)
        rows.append(
            {
                "forecast_date": fut_dt.strftime("%Y-%m-%d"),
                "vendorid": int(vendorid),
                "vendor_name": vendor_name,
                "metric_name": metric_name,
                "record_type": "forecast",
                "actual_value": np.nan,
                "predicted_value": pred_fut,
                "lower_bound": round(max(0.0, pred_fut - band), 2),
                "upper_bound": round(pred_fut + band, 2),
                "model_mae": best["mae"],
                "model_mape": best["mape"],
            }
        )

    metric_summary = {
        "vendorid": int(vendorid),
        "vendor_name": vendor_name,
        "metric_name": metric_name,
        "selected_model": best["model_name"],
        "history_days": int(n),
        "holdout_mae": best["mae"],
        "holdout_rmse": best["rmse"],
        "holdout_mape": best["mape"],
        "holdout_r2": best["r2"],
        "naive_holdout_mae": round(naive_mae, 2) if np.isfinite(naive_mae) else None,
        "beats_naive": bool(best["mae"] < naive_mae) if np.isfinite(naive_mae) else None,
    }
    return pd.DataFrame(rows), metric_summary


def _safe_num(value, ndigits: int = 2):
    """Round a scalar for JSON, mapping NaN/inf to ``None`` (valid JSON ``null``)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return round(num, ndigits) if np.isfinite(num) else None


def _clean_records(df: pd.DataFrame | None) -> list[dict]:
    """Convert a DataFrame into strict-JSON-safe records (NaN/inf -> null, datetime -> ISO)."""
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def build_analytics_snapshot(
    df_daily: pd.DataFrame,
    df_forecast: pd.DataFrame,
    df_od: pd.DataFrame | None,
    df_hourly: pd.DataFrame | None,
    forecast_metrics: list[dict],
) -> dict:
    """Bangun snapshot ringkas Gold JSON agar Azure Functions (/api/forecast) dapat melayani cepat (<5 ms)."""
    vendor_summary = []
    for vid, grp in df_daily.groupby("vendorid"):
        vid_int = int(vid)
        fc_sub = df_forecast[(df_forecast["vendorid"] == vid_int) & (df_forecast["record_type"] == "forecast")]
        next_7_income = fc_sub[fc_sub["metric_name"] == "daily_income_usd"].head(7)["predicted_value"].sum()
        next_7_pax = fc_sub[fc_sub["metric_name"] == "daily_passengers"].head(7)["predicted_value"].sum()
        next_7_km = fc_sub[fc_sub["metric_name"] == "daily_km"].head(7)["predicted_value"].sum()
        next_14_income = fc_sub[fc_sub["metric_name"] == "daily_income_usd"].head(14)["predicted_value"].sum()
        next_14_pax = fc_sub[fc_sub["metric_name"] == "daily_passengers"].head(14)["predicted_value"].sum()
        next_14_km = fc_sub[fc_sub["metric_name"] == "daily_km"].head(14)["predicted_value"].sum()
        next_7_pax_safe = _safe_num(next_7_pax, 0)
        next_14_pax_safe = _safe_num(next_14_pax, 0)
        vendor_summary.append(
            {
                "vendorid": vid_int,
                "vendor_name": VENDOR_NAMES.get(vid_int, f"Vendor {vid_int}"),
                "days_observed": int(len(grp)),
                "avg_daily_income_usd": _safe_num(grp["total_revenue_usd"].mean(), 2),
                "avg_daily_passengers": _safe_num(grp["total_passengers"].mean(), 1),
                "avg_daily_km": _safe_num(grp["total_km"].mean(), 1),
                "avg_daily_orders": _safe_num(grp["trip_orders"].mean(), 1),
                "forecast_next_7d_income_usd": _safe_num(next_7_income, 2),
                "forecast_next_7d_passengers": int(next_7_pax_safe) if next_7_pax_safe is not None else None,
                "forecast_next_7d_km": _safe_num(next_7_km, 1),
                "forecast_next_14d_income_usd": _safe_num(next_14_income, 2),
                "forecast_next_14d_passengers": int(next_14_pax_safe) if next_14_pax_safe is not None else None,
                "forecast_next_14d_km": _safe_num(next_14_km, 1),
            }
        )

    top_rame = []
    top_sepi = []
    if df_od is not None and not df_od.empty:
        rame_df = df_od[df_od["route_density_tier"] == "Rame"].sort_values("trip_count", ascending=False).head(12)
        sepi_df = df_od[df_od["route_density_tier"] == "Sepi"].sort_values("trip_count", ascending=True).head(12)
        top_rame = _clean_records(rame_df)
        top_sepi = _clean_records(sepi_df)

    peak_hours = []
    if df_hourly is not None and not df_hourly.empty:
        by_hr = (
            df_hourly.groupby(["pickup_hour", "is_weekend"], as_index=False)
            .agg(trip_orders=("trip_orders", "sum"), total_passengers=("total_passengers", "sum"))
            .sort_values(["is_weekend", "pickup_hour"])
        )
        peak_hours = _clean_records(by_hr)

    forecast_series = df_forecast[df_forecast["record_type"] == "forecast"]
    recent_actual = df_forecast[df_forecast["record_type"] == "actual_history"].groupby(
        ["vendorid", "metric_name"]
    ).tail(14)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date_range": {
            "start": str(df_daily["pickup_date"].min()),
            "end": str(df_daily["pickup_date"].max()),
            "total_days": int(df_daily["pickup_date"].nunique()),
        },
        "vendor_summary": vendor_summary,
        "forecast_metrics": forecast_metrics,
        "recent_daily_history": _clean_records(recent_actual),
        "forecast_next_14d": _clean_records(forecast_series),
        "top_routes_rame": top_rame,
        "top_routes_sepi": top_sepi,
        "hourly_passenger_profile": peak_hours,
    }


def _read_gold_table(gold_root: Path, folder: str) -> pd.DataFrame | None:
    """Read a Gold table written either as a single file or as Spark ``part-*`` shards."""
    base = gold_root / folder
    if not base.exists():
        return None
    single = base / f"{folder}.parquet"
    if single.exists():
        return pd.read_parquet(single)
    parts = sorted(base.glob("*.parquet")) or sorted(base.rglob("*.parquet"))
    if not parts:
        return None
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def run_corporate_forecasting(
    gold_root: Path = GOLD_OUT_ROOT,
    model_dir: Path = PRODUCTION_MODEL_DIR,
    horizon_days: int = 14,
) -> tuple[pd.DataFrame, dict]:
    df_daily = _read_gold_table(gold_root, "daily_corporate_argo")
    if df_daily is None or df_daily.empty:
        raise FileNotFoundError(
            f"Gold daily_corporate_argo not found under {gold_root / 'daily_corporate_argo'}. "
            "Jalankan `python -m src.medallion` dulu."
        )

    df_od = _read_gold_table(gold_root, "od_route_summary")
    df_hourly = _read_gold_table(gold_root, "hourly_demand")

    fc_frames: list[pd.DataFrame] = []
    metric_summaries: list[dict] = []

    for vendorid in sorted(df_daily["vendorid"].dropna().astype(int).unique()):
        df_v = df_daily[df_daily["vendorid"] == vendorid].copy()
        if len(df_v) < 5:
            logger.warning(f"Skip vendorid={vendorid} karena hanya punya {len(df_v)} hari.")
            continue
        for metric_name, source_col in FORECAST_TARGETS:
            df_fc, m_info = forecast_vendor_metric(df_v, vendorid, metric_name, source_col, horizon_days=horizon_days)
            fc_frames.append(df_fc)
            metric_summaries.append(m_info)

    if not fc_frames:
        raise RuntimeError("Tidak ada Argo/Vendor yang memiliki cukup riwayat harian untuk forecasting.")

    df_forecast = pd.concat(fc_frames, ignore_index=True)
    validate_gold_corporate_forecast_contract(df_forecast)

    fc_dir = gold_root / "corporate_forecast"
    fc_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(df_forecast, preserve_index=False),
        fc_dir / "corporate_forecast.parquet",
        compression="snappy",
    )
    df_forecast.to_csv(fc_dir / "corporate_forecast.csv", index=False)
    (fc_dir / "forecast_metrics.json").write_text(
        json.dumps(metric_summaries, indent=2, allow_nan=False), encoding="utf-8"
    )

    snapshot = build_analytics_snapshot(df_daily, df_forecast, df_od, df_hourly, metric_summaries)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "analytics_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, allow_nan=False), encoding="utf-8"
    )

    logger.info(
        f"Corporate Forecasting selesai ({len(metric_summaries)} model per Argo, horizon {horizon_days} hari) "
        f"-> {fc_dir}"
    )
    return df_forecast, snapshot


def upload_forecast_to_azure(
    gold_root: Path = GOLD_OUT_ROOT,
    model_dir: Path = PRODUCTION_MODEL_DIR,
) -> None:
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", AZURE_STORAGE_ACCOUNT)
    os.environ.setdefault("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    sync_directory_to_blob(gold_root / "corporate_forecast", "gold/corporate_forecast")
    upload_file_to_blob(
        model_dir / "analytics_snapshot.json",
        "gold/models/production/analytics_snapshot.json",
        raise_on_error=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="NYC Taxi Corporate Argo Forecasting (Income, Passengers, KM)")
    parser.add_argument("--horizon", type=int, default=14, help="Jumlah hari forecast ke depan (default: 14)")
    parser.add_argument("--upload-azure", action="store_true", help="Unggah hasil forecast ke ADLS Gen2")
    args = parser.parse_args()

    _, snapshot = run_corporate_forecasting(horizon_days=args.horizon)
    print(json.dumps({"vendor_summary": snapshot["vendor_summary"], "metrics": snapshot["forecast_metrics"]}, indent=2))
    if args.upload_azure:
        upload_forecast_to_azure()


if __name__ == "__main__":
    main()
