from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from ml.forecast_corporate import MODEL_FAMILY, build_analytics_snapshot, build_seasonal_naive_forecast_df


def _read_optional_parquet(path_str: str | None) -> pd.DataFrame | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    if p.is_file():
        return pd.read_parquet(p)
    parts = sorted(p.rglob("*.parquet"))
    if not parts:
        return None
    return pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-input", required=True)
    parser.add_argument("--trained-input", required=True)
    parser.add_argument("--evaluation-input", required=True)
    parser.add_argument("--gold-routes-input", default=None)
    parser.add_argument("--gold-hourly-input", default=None)
    parser.add_argument("--horizon-days", type=int, default=14)
    parser.add_argument("--forecast-output", required=True)
    args = parser.parse_args()

    prep_dir = Path(args.prepared_input)
    train_dir = Path(args.trained_input)
    eval_dir = Path(args.evaluation_input)
    out_dir = Path(args.forecast_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    gate = json.loads((prep_dir / "gate_decision.json").read_text(encoding="utf-8"))
    eval_result = json.loads((train_dir / "eval_result.json").read_text(encoding="utf-8"))
    updated_reg = json.loads((eval_dir / "updated_registry_state.json").read_text(encoding="utf-8"))
    ref_payload = json.loads((eval_dir / "model_registry_reference.json").read_text(encoding="utf-8"))

    df_daily = pd.read_parquet(prep_dir / "panel.parquet")
    # Ensure column names match Gold daily_corporate_argo expected by snapshot builder
    if "trip_orders" not in df_daily.columns and "daily_trip_orders" in df_daily.columns:
        df_daily = df_daily.rename(columns={"daily_trip_orders": "trip_orders"})

    df_forecast = pd.read_parquet(train_dir / "forecast.parquet")
    prod_ver = updated_reg.get("production_version")
    candidate_rejected = bool(gate.get("should_train")) and bool(prod_ver) and prod_ver != gate.get("candidate_version")
    if eval_result.get("skipped") or candidate_rejected or df_forecast.empty:
        # Preserve the active champion's forecast/diagnostics whenever retraining was skipped or rejected.
        loaded_from_mlflow = False
        prod_reg_ver = next(
            (v.get("registry_version") for v in updated_reg.get("versions", []) if v.get("model_version") == prod_ver),
            None,
        )
        if prod_reg_ver:
            try:
                import mlflow

                client = mlflow.tracking.MlflowClient()
                mv = client.get_model_version(MODEL_FAMILY, str(prod_reg_ver))
                if mv.run_id:
                    with tempfile.TemporaryDirectory() as dl_dir:
                        snap_dir = Path(client.download_artifacts(mv.run_id, "champion_snapshot", dl_dir))
                        fc_path = snap_dir / "forecast.parquet"
                        ev_path = snap_dir / "eval_result.json"
                        if fc_path.exists() and ev_path.exists():
                            df_forecast = pd.read_parquet(fc_path)
                            eval_result = json.loads(ev_path.read_text(encoding="utf-8"))
                            loaded_from_mlflow = True
            except Exception as exc:
                if os.getenv("AZUREML_RUN_ID"):
                    print(f"[generate_forecast] Champion MLflow artifact lookup failed: {exc}")
        if not loaded_from_mlflow and df_forecast.empty:
            df_forecast = build_seasonal_naive_forecast_df(df_daily, horizon_days=args.horizon_days)

    df_od = _read_optional_parquet(args.gold_routes_input)
    df_hourly = _read_optional_parquet(args.gold_hourly_input)

    snapshot = build_analytics_snapshot(
        df_daily=df_daily,
        df_forecast=df_forecast,
        df_od=df_od,
        df_hourly=df_hourly,
        eval_result=eval_result,
        registry_state=updated_reg,
        run_id=gate["run_id"],
        data_watermark=gate["data_watermark"],
        data_mode=gate.get("data_mode", "production"),
        horizon_days=args.horizon_days,
    )

    (out_dir / "analytics_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(snapshot["metrics"], indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "residual_histogram.json").write_text(
        json.dumps(eval_result["residual_histograms"], indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "training_event.json").write_text(
        json.dumps(ref_payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    shutil.copy2(eval_dir / "model_registry_reference.json", out_dir / "model_registry_reference.json")
    shutil.copy2(eval_dir / "updated_registry_state.json", out_dir / "updated_registry_state.json")

    pointer_payload = {
        "run_id": gate["run_id"],
        "snapshot_blob": f"gold/published/runs/{gate['run_id']}/analytics_snapshot.json",
        "model_version": snapshot["model"]["production_version"],
        "retraining_count": snapshot["model"]["retraining_count"],
        "data_watermark": gate["data_watermark"],
        "published_at_utc": snapshot["generated_at_utc"],
    }
    (out_dir / "latest_pointer.json").write_text(
        json.dumps(pointer_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    fc_out_dir = out_dir / "corporate_forecast"
    fc_out_dir.mkdir(parents=True, exist_ok=True)
    df_forecast.to_parquet(fc_out_dir / "corporate_forecast.parquet", index=False)

    hist_dir = out_dir / "retraining_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(eval_dir / "retraining_history.parquet", hist_dir / "retraining_history.parquet")

    diag_dir = out_dir / "model_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(eval_dir / "model_diagnostics.parquet", diag_dir / "model_diagnostics.parquet")


if __name__ == "__main__":
    main()
