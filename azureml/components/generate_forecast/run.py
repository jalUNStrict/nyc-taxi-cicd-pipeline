from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from ml.forecast_corporate import (
    MODEL_FAMILY,
    build_analytics_snapshot,
    build_seasonal_naive_forecast_df,
    compute_seasonal_naive_eval_summary,
    predict_with_gru_checkpoint,
)
from src.config import REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS
from src.validate import validate_gold_model_diagnostics_contract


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
    candidate_eval_result = None if eval_result.get("skipped") else eval_result
    updated_reg = json.loads((eval_dir / "updated_registry_state.json").read_text(encoding="utf-8"))
    ref_payload = json.loads((eval_dir / "model_registry_reference.json").read_text(encoding="utf-8"))

    df_daily = pd.read_parquet(prep_dir / "panel.parquet")
    # Ensure column names match Gold daily_corporate_argo expected by snapshot builder
    if "trip_orders" not in df_daily.columns and "daily_trip_orders" in df_daily.columns:
        df_daily = df_daily.rename(columns={"daily_trip_orders": "trip_orders"})

    df_forecast = pd.read_parquet(train_dir / "forecast.parquet")
    prod_ver = updated_reg.get("production_version")
    candidate_rejected = bool(gate.get("should_train")) and bool(prod_ver) and prod_ver != gate.get("candidate_version")
    forecast_source = "candidate_gru_promoted"
    is_fallback = False
    fallback_reason = None

    if eval_result.get("skipped") or candidate_rejected or df_forecast.empty:
        # Preserve the active champion's model/forecast/diagnostics whenever retraining was skipped or rejected.
        # Never serve the rejected candidate's forecast or fake 0.0 skip metrics.
        loaded_from_mlflow = False
        prod_entry = next(
            (v for v in updated_reg.get("versions", []) if v.get("model_version") == prod_ver),
            None,
        )
        prod_reg_ver = prod_entry.get("registry_version") if prod_entry else None
        lookup_error = None
        if prod_reg_ver:
            try:
                import mlflow

                client = mlflow.tracking.MlflowClient()
                mv = client.get_model_version(MODEL_FAMILY, str(prod_reg_ver))
                tags = getattr(mv, "tags", {}) or {}
                if tags.get("promotion_status") == "rejected":
                    raise RuntimeError(
                        f"MLflow version {prod_reg_ver} is tagged rejected and cannot serve as champion."
                    )
                if mv.run_id:
                    with tempfile.TemporaryDirectory() as dl_dir:
                        dl_root = Path(dl_dir)
                        snap_dir = Path(client.download_artifacts(mv.run_id, "champion_snapshot", str(dl_root)))
                        ev_path = snap_dir / "eval_result.json"
                        fc_path = snap_dir / "forecast.parquet"
                        if not ev_path.exists():
                            raise FileNotFoundError(
                                "Champion MLflow artifact missing champion_snapshot/eval_result.json"
                            )
                        champ_eval = json.loads(ev_path.read_text(encoding="utf-8"))
                        if champ_eval.get("skipped") or not champ_eval.get("aggregate_metrics"):
                            raise RuntimeError("Champion eval_result.json has skipped or missing GRU metrics.")

                        model_file = None
                        try:
                            model_dl = Path(client.download_artifacts(mv.run_id, "model", str(dl_root)))
                            cand_pt = model_dl / "model.pt"
                            if cand_pt.exists() and cand_pt.stat().st_size > 0:
                                model_file = cand_pt
                        except Exception:
                            model_file = None

                        if model_file is not None:
                            df_forecast = predict_with_gru_checkpoint(
                                model_file, df_daily, champ_eval, horizon_days=args.horizon_days
                            )
                            eval_result = champ_eval
                            loaded_from_mlflow = True
                            forecast_source = "champion_gru_mlflow"
                        elif not candidate_rejected and fc_path.exists():
                            fc_cached = pd.read_parquet(fc_path)
                            if not fc_cached.empty:
                                df_forecast = fc_cached
                                eval_result = champ_eval
                                loaded_from_mlflow = True
                                forecast_source = "champion_snapshot_mlflow"
            except Exception as exc:
                lookup_error = exc
                if os.getenv("AZUREML_RUN_ID"):
                    raise RuntimeError(f"Champion MLflow model resolution failed in Azure ML: {exc}") from exc
                print(f"[generate_forecast] Champion MLflow artifact lookup failed in local mode: {exc}")

        if not loaded_from_mlflow:
            if os.getenv("AZUREML_RUN_ID"):
                raise RuntimeError(
                    f"No valid MLflow champion model found for production_version={prod_ver} "
                    f"(error={lookup_error}). Refusing silent seasonal-naive fallback in Azure ML."
                )
            df_forecast = build_seasonal_naive_forecast_df(df_daily, horizon_days=args.horizon_days)
            eval_result = compute_seasonal_naive_eval_summary(df_daily)
            forecast_source = "seasonal_naive_fallback"
            is_fallback = True
            fallback_reason = str(lookup_error or "No MLflow champion artifact available in local offline mode.")
    else:
        cand_pt = train_dir / "model.pt"
        if not cand_pt.exists() or cand_pt.stat().st_size <= 0:
            raise RuntimeError("Promoted training run missing valid non-empty model.pt checkpoint.")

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
        candidate_eval_result=candidate_eval_result,
    )
    actual_run_id = str(gate.get("actual_pipeline_run_id") or "").strip()
    output_run_path = str(gate.get("output_run_path") or "").strip().strip("/")
    if not output_run_path:
        output_run_path = f"{gate['run_id']}/{actual_run_id}" if actual_run_id else gate["run_id"]
    if actual_run_id:
        snapshot["actual_pipeline_run_id"] = actual_run_id
    snapshot_blob = f"gold/published/runs/{output_run_path}/analytics_snapshot.json"
    snapshot["forecast_source"] = forecast_source
    snapshot["is_fallback"] = is_fallback
    if fallback_reason:
        snapshot["fallback_reason"] = fallback_reason
    snapshot["snapshot_blob"] = snapshot_blob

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
        "actual_pipeline_run_id": actual_run_id or gate["run_id"],
        "snapshot_blob": snapshot_blob,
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
    if (not bool(gate.get("should_train"))) or candidate_rejected or is_fallback:
        prod_diag_ver = snapshot["model"]["production_version"] or gate["candidate_version"]
        per_target = snapshot["metrics"].get("per_target") or []
        hist_map = snapshot["diagnostics"].get("residual_histogram") or {}
        diag_rows = [
            {
                "model_version": prod_diag_ver,
                "run_id": gate["run_id"],
                "vendorid": -1,
                "metric_name": tm["metric_name"],
                "mae": tm["mae"],
                "rmse": tm["rmse"],
                "wape": tm["wape"],
                "baseline_mae": tm["baseline_mae"],
                "beats_baseline": bool(tm["beats_baseline"]),
                "residual_histogram_json": json.dumps(hist_map.get(tm["metric_name"], [])),
            }
            for tm in per_target
        ]
        diag_df = pd.DataFrame(diag_rows, columns=REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS)
        validate_gold_model_diagnostics_contract(diag_df)
        diag_df.to_parquet(diag_dir / "model_diagnostics.parquet", index=False)
    else:
        shutil.copy2(eval_dir / "model_diagnostics.parquet", diag_dir / "model_diagnostics.parquet")


if __name__ == "__main__":
    main()
