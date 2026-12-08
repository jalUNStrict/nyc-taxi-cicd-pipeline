from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import pandas as pd

from ml.forecast_corporate import MODEL_FAMILY, record_training_result
from src.config import (
    REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS,
    REQUIRED_GOLD_RETRAINING_HISTORY_COLUMNS,
)
from src.validate import (
    validate_gold_model_diagnostics_contract,
    validate_gold_retraining_history_contract,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-input", required=True)
    parser.add_argument("--trained-input", required=True)
    parser.add_argument("--trigger-event", default="adf_schedule_trigger")
    parser.add_argument("--evaluation-output", required=True)
    args = parser.parse_args()

    prep_dir = Path(args.prepared_input)
    train_dir = Path(args.trained_input)
    out_dir = Path(args.evaluation_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    gate = json.loads((prep_dir / "gate_decision.json").read_text(encoding="utf-8"))
    reg_state = json.loads((prep_dir / "registry_state.json").read_text(encoding="utf-8"))
    eval_result = json.loads((train_dir / "eval_result.json").read_text(encoding="utf-8"))

    registry_asset_version = str(len(reg_state.get("versions", [])) + (1 if gate["should_train"] else 0) or 1)
    aml_job_name = os.getenv("AZUREML_RUN_ID", gate["run_id"])

    if gate["should_train"]:
        model_pt = train_dir / "model.pt"
        if (
            eval_result.get("skipped")
            or not model_pt.exists()
            or model_pt.stat().st_size <= 0
            or not eval_result.get("aggregate_metrics")
        ):
            raise RuntimeError(
                "Training was required (should_train=True) but trained model.pt or eval_result is invalid/empty."
            )

    updated_reg = record_training_result(
        registry_state=reg_state,
        gate_decision=gate,
        run_id=gate["run_id"],
        data_signature=gate["data_signature"],
        data_watermark=gate["data_watermark"],
        trigger_event=args.trigger_event,
        splits=eval_result["splits"],
        aggregate_metrics=eval_result["aggregate_metrics"],
        registry_asset_version=registry_asset_version,
    )

    last_entry = updated_reg.get("versions", [])[-1] if updated_reg.get("versions") else None
    was_promoted = (
        bool(gate["should_train"])
        and last_entry is not None
        and str(last_entry.get("run_id")) == str(gate["run_id"])
        and last_entry.get("promotion_status") == "promoted"
    )

    registry_registered = False
    if gate["should_train"]:
        try:
            mlflow.log_artifact(str(train_dir / "model.pt"), artifact_path="model")
            if (train_dir / "forecast.parquet").exists():
                mlflow.log_artifact(str(train_dir / "forecast.parquet"), artifact_path="champion_snapshot")
            mlflow.log_artifact(str(train_dir / "eval_result.json"), artifact_path="champion_snapshot")
            active_run = mlflow.active_run()
            client = mlflow.tracking.MlflowClient()
            # Reconcile validation tags on earlier registered versions against ADLS authoritative registry_state
            try:
                prod_ver = reg_state.get("production_version")
                adls_by_reg_ver = {
                    str(v.get("registry_version")): v
                    for v in reg_state.get("versions", [])
                    if v.get("registry_version")
                }
                for mv in client.search_model_versions(f"name='{MODEL_FAMILY}'"):
                    mv_ver = str(mv.version)
                    mv_tags = getattr(mv, "tags", {}) or {}
                    adls_rec = adls_by_reg_ver.get(mv_ver)
                    if adls_rec and adls_rec.get("promotion_status") == "promoted":
                        next_promo = (
                            "promoted_active"
                            if adls_rec.get("model_version") == prod_ver
                            else "promoted_superseded"
                        )
                        if (
                            mv_tags.get("adf_validation_status") != "validated"
                            or mv_tags.get("promotion_status") != next_promo
                        ):
                            client.set_model_version_tag(MODEL_FAMILY, mv_ver, "adf_validation_status", "validated")
                            client.set_model_version_tag(MODEL_FAMILY, mv_ver, "promotion_status", next_promo)
                    elif (
                        str(mv_tags.get("adf_run_id", "")) != str(gate["run_id"])
                        and mv_tags.get("adf_validation_status") == "pending_adf_validation"
                    ):
                        client.set_model_version_tag(
                            MODEL_FAMILY, mv_ver, "adf_validation_status", "uncommitted_or_abandoned"
                        )
                        client.set_model_version_tag(MODEL_FAMILY, mv_ver, "promotion_status", "not_promoted")
            except Exception as sync_exc:
                print(f"[evaluate_register] Non-fatal tag reconciliation note: {sync_exc}")

            if was_promoted and active_run is not None:
                try:
                    client.create_registered_model(MODEL_FAMILY)
                except Exception:
                    pass
                model_source = mlflow.get_artifact_uri("model")
                reg_model = client.create_model_version(
                    name=MODEL_FAMILY,
                    source=model_source,
                    run_id=active_run.info.run_id,
                )
                registry_asset_version = str(reg_model.version)
                registry_registered = True
                last_entry["registry_version"] = registry_asset_version
                for k, v in {
                    "semantic_version": gate["candidate_version"],
                    "training_type": gate["training_type"],
                    "data_watermark": gate["data_watermark"],
                    "adf_run_id": gate["run_id"],
                    "promotion_status": "promoted_pending_adf_validation",
                    "adf_validation_status": "pending_adf_validation",
                }.items():
                    client.set_model_version_tag(MODEL_FAMILY, registry_asset_version, k, str(v))
        except Exception as exc:
            if os.getenv("AZUREML_RUN_ID"):
                # Inside Azure ML a failed registration is a real failure: continuing would
                # publish a snapshot whose production_version does not exist in the registry.
                raise RuntimeError(f"MLflow model registration failed: {exc}") from exc
            # Local/unit runs have no workspace tracking URI; keep them runnable.
            print(f"[evaluate_register] MLflow registry unavailable in local mode: {exc}")

    versions = updated_reg.get("versions", [])
    hist_df = pd.DataFrame(versions, columns=REQUIRED_GOLD_RETRAINING_HISTORY_COLUMNS)
    validate_gold_retraining_history_contract(hist_df)
    hist_df.to_parquet(out_dir / "retraining_history.parquet", index=False)

    diag_rows = []
    prod_ver = updated_reg.get("production_version") or gate["candidate_version"]
    for tm in eval_result["per_target_metrics"]:
        m_name = tm["metric_name"]
        diag_rows.append(
            {
                "model_version": prod_ver,
                "run_id": gate["run_id"],
                "vendorid": -1,
                "metric_name": m_name,
                "mae": tm["mae"],
                "rmse": tm["rmse"],
                "wape": tm["wape"],
                "baseline_mae": tm["baseline_mae"],
                "beats_baseline": bool(tm["beats_baseline"]),
                "residual_histogram_json": json.dumps(eval_result["residual_histograms"].get(m_name, [])),
            }
        )
    diag_df = pd.DataFrame(diag_rows, columns=REQUIRED_GOLD_MODEL_DIAGNOSTICS_COLUMNS)
    validate_gold_model_diagnostics_contract(diag_df)
    diag_df.to_parquet(out_dir / "model_diagnostics.parquet", index=False)

    ref_payload = {
        "model_family": MODEL_FAMILY,
        "aml_job_name": aml_job_name,
        "registry_asset_version": registry_asset_version,
        "registry_registered": registry_registered,
        "production_version": updated_reg.get("production_version"),
        "latest_candidate_version": updated_reg.get("latest_candidate_version"),
        "completed_retraining_count": updated_reg.get("completed_retraining_count", 0),
        "training_action": gate["training_action"],
        "run_id": gate["run_id"],
        "data_watermark": gate["data_watermark"],
    }
    (out_dir / "updated_registry_state.json").write_text(json.dumps(updated_reg, indent=2), encoding="utf-8")
    (out_dir / "model_registry_reference.json").write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
