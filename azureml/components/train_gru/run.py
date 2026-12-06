from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd
import torch

from ml.forecast_corporate import train_and_evaluate_gru


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-input", required=True)
    parser.add_argument("--horizon-days", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seq-len", type=int, default=28)
    parser.add_argument("--trained-output", required=True)
    args = parser.parse_args()

    in_dir = Path(args.prepared_input)
    out_dir = Path(args.trained_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    gate = json.loads((in_dir / "gate_decision.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(in_dir / "panel.parquet")

    mlflow.set_tag("run_id", gate["run_id"])
    mlflow.set_tag("data_watermark", gate["data_watermark"])
    mlflow.set_tag("training_action", gate["training_action"])

    # Always train. This component has no model-cache input, so a "skipped" training would
    # leave evaluate_register and generate_forecast without model.pt / forecast.parquet.
    # The gate therefore controls VERSIONING downstream, not compute here.
    print(f"[train_gru] training_action={gate['training_action']} should_train={gate['should_train']}")
    result = train_and_evaluate_gru(
        panel,
        seq_len=args.seq_len,
        epochs=args.epochs,
        horizon_days=args.horizon_days,
    )
    mlflow.log_params(
        {
            "model_family": result["model_config"]["model_family"],
            "seq_len": result["model_config"]["seq_len"],
            "hidden_size": result["model_config"]["hidden_size"],
            "epochs": args.epochs,
            "horizon_days": args.horizon_days,
            "candidate_version": gate["candidate_version"],
        }
    )
    mlflow.log_metrics(
        {
            "holdout_mae": result["aggregate_metrics"]["mae"],
            "holdout_rmse": result["aggregate_metrics"]["rmse"],
            "holdout_wape": result["aggregate_metrics"]["wape"],
            "baseline_mae": result["aggregate_metrics"]["baseline_mae"],
            "epochs_ran": result["training"]["epochs_ran"],
        }
    )
    if result["training"]["best_val_loss"] is not None:
        mlflow.log_metric("best_val_loss", result["training"]["best_val_loss"])

    torch.save(
        {
            "state_dict": result["model_state_dict"],
            "model_config": result["model_config"],
        },
        out_dir / "model.pt",
    )
    result["forecast_df"].to_parquet(out_dir / "forecast.parquet", index=False)
    eval_payload = {
        "model_config": result["model_config"],
        "splits": result["splits"],
        "training": result["training"],
        "aggregate_metrics": result["aggregate_metrics"],
        "per_target_metrics": result["per_target_metrics"],
        "residual_histograms": result["residual_histograms"],
    }
    (out_dir / "eval_result.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
