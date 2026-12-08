import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlflow
import pandas as pd

from azureml.components.evaluate_register import run as eval_reg_run
from azureml.components.generate_forecast import run as gen_fc_run
from azureml.components.train_gru import run as train_gru_run
from ml.forecast_corporate import (
    compute_data_signature,
    evaluate_retraining_gate,
    load_registry_state,
    record_training_result,
)
from tests.unit.test_corporate_forecast import _synthetic_daily_argo


class TestRetrainingGateAndRegistry(unittest.TestCase):
    def test_incremental_retraining_and_retry_safety(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reg_path = Path(tmpdir) / "registry_state.json"
            state = load_registry_state(reg_path)
            splits = {
                "train_start": "2024-01-01",
                "train_end": "2024-06-30",
                "val_start": "2024-07-01",
                "val_end": "2024-07-31",
                "test_start": "2024-08-01",
                "test_end": "2024-08-31",
            }
            metrics_good = {"mae": 100.0, "rmse": 130.0, "wape": 5.0, "baseline_mae": 140.0}

            df_aug = _synthetic_daily_argo(days=30)
            sig_aug = compute_data_signature(df_aug)

            # 1) Initial training -> v1.0 (retraining_count = 0)
            g0 = evaluate_retraining_gate(state, run_id="run-0", data_signature=sig_aug, data_watermark="2024-08")
            self.assertTrue(g0["should_train"])
            self.assertEqual(g0["candidate_version"], "v1.0")
            self.assertEqual(g0["training_type"], "initial")
            state = record_training_result(
                state, g0, "run-0", sig_aug, "2024-08", "adf_schedule_trigger", splits, metrics_good
            )
            self.assertEqual(state["production_version"], "v1.0")
            self.assertEqual(state["completed_retraining_count"], 0)

            # 2) Idempotent ADF retry with same run_id -> skipped_idempotent_retry
            g_retry = evaluate_retraining_gate(state, run_id="run-0", data_signature=sig_aug, data_watermark="2024-08")
            self.assertFalse(g_retry["should_train"])
            self.assertEqual(g_retry["training_action"], "skipped_idempotent_retry")

            # 3) New scheduled run with unchanged data -> skipped_unchanged_data (must NOT retrain)
            g_same = evaluate_retraining_gate(
                state, run_id="run-same", data_signature=sig_aug, data_watermark="2024-08"
            )
            self.assertFalse(g_same["should_train"])
            self.assertEqual(g_same["training_action"], "skipped_unchanged_data")
            self.assertEqual(g_same["candidate_version"], "v1.0")
            state = record_training_result(
                state, g_same, "run-same", sig_aug, "2024-08", "adf_schedule_trigger", splits, metrics_good
            )
            self.assertEqual(state["completed_retraining_count"], 0)
            self.assertEqual(len(state["versions"]), 1)
            self.assertEqual(state["production_version"], "v1.0")

            # 4) Four separate incremental scheduled retrains (v1.1 .. v1.4) -> verifies retrain > 3
            for step, wm in enumerate(["2024-09", "2024-10", "2024-11", "2024-12"], start=1):
                df_more = _synthetic_daily_argo(days=30 + step * 5)
                sig_more = compute_data_signature(df_more)
                g_ret = evaluate_retraining_gate(
                    state, run_id=f"run-{step}", data_signature=sig_more, data_watermark=wm
                )
                self.assertTrue(g_ret["should_train"])
                self.assertEqual(g_ret["candidate_version"], f"v1.{step}")
                self.assertEqual(g_ret["training_type"], "retraining")
                state = record_training_result(
                    state, g_ret, f"run-{step}", sig_more, wm, "adf_schedule_trigger", splits, metrics_good
                )
                self.assertEqual(state["completed_retraining_count"], step)
                self.assertEqual(state["production_version"], f"v1.{step}")
            self.assertGreater(state["completed_retraining_count"], 3)

            # 5) Worse candidate is rejected and does NOT overwrite production_version
            df_jan = _synthetic_daily_argo(days=55)
            sig_jan = compute_data_signature(df_jan)
            g_bad = evaluate_retraining_gate(state, run_id="run-5", data_signature=sig_jan, data_watermark="2025-01")
            metrics_bad = {"mae": 999.0, "rmse": 1200.0, "wape": 50.0, "baseline_mae": 140.0}
            state = record_training_result(
                state, g_bad, "run-5", sig_jan, "2025-01", "adf_schedule_trigger", splits, metrics_bad
            )
            self.assertEqual(state["latest_candidate_version"], "v1.5")
            self.assertEqual(state["versions"][-1]["promotion_status"], "rejected")
            self.assertEqual(state["production_version"], "v1.4")

    def test_train_gru_skip_does_not_train(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            prep_dir = tmp / "prepared"
            out_dir = tmp / "trained"
            prep_dir.mkdir(parents=True, exist_ok=True)
            (prep_dir / "gate_decision.json").write_text(
                json.dumps(
                    {
                        "run_id": "run-skip-1",
                        "data_watermark": "2024-08",
                        "training_action": "skipped_unchanged_data",
                        "should_train": False,
                        "candidate_version": "v1.0",
                        "reason": "Data unchanged",
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [{"date": "2024-08-01", "vendorid": 1, "daily_trip_orders": 10}]
            ).to_parquet(prep_dir / "panel.parquet", index=False)

            argv = ["run.py", "--prepared-input", str(prep_dir), "--trained-output", str(out_dir)]
            with patch.object(sys, "argv", argv), patch.object(
                train_gru_run, "train_and_evaluate_gru", side_effect=AssertionError("should not train")
            ):
                train_gru_run.main()

            eval_payload = json.loads((out_dir / "eval_result.json").read_text(encoding="utf-8"))
            self.assertTrue(eval_payload["skipped"])
            self.assertFalse(eval_payload["model_artifact_valid"])
            self.assertIsNone(eval_payload["aggregate_metrics"])
            self.assertFalse((out_dir / "model.pt").exists())
            self.assertTrue((out_dir / "skip_marker.json").exists())
            self.assertTrue((out_dir / "forecast.parquet").exists())

    def test_generate_forecast_skip_produces_nonempty_snapshot(self):
        while mlflow.active_run() is not None:
            mlflow.end_run()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            prev_uri = mlflow.get_tracking_uri()
            mlflow.set_tracking_uri(f"sqlite:///{(tmp / 'empty_mlflow.db').as_posix()}")
            try:
                prep_dir = tmp / "prepared"
                train_dir = tmp / "trained"
                eval_dir = tmp / "eval"
                fc_dir = tmp / "forecast"
                prep_dir.mkdir(parents=True, exist_ok=True)

                df_panel = _synthetic_daily_argo(days=20)
                sig = compute_data_signature(df_panel)
                df_panel.to_parquet(prep_dir / "panel.parquet", index=False)

                state = load_registry_state(tmp / "missing_reg.json")
                g0 = evaluate_retraining_gate(state, "run-0", sig, "2024-08")
                state = record_training_result(
                    state,
                    g0,
                    "run-0",
                    sig,
                    "2024-08",
                    "adf_schedule_trigger",
                    {
                        "train_start": "2024-01-01",
                        "train_end": "2024-06-30",
                        "val_start": "2024-07-01",
                        "val_end": "2024-07-31",
                        "test_start": "2024-08-01",
                        "test_end": "2024-08-20",
                    },
                    {"mae": 10.0, "rmse": 12.0, "wape": 3.0, "baseline_mae": 15.0},
                )
                (prep_dir / "registry_state.json").write_text(json.dumps(state), encoding="utf-8")
                (prep_dir / "gate_decision.json").write_text(
                    json.dumps(
                        {
                            "run_id": "run-skip-2",
                            "data_signature": sig,
                            "data_watermark": "2024-08",
                            "data_mode": "production",
                            "training_action": "skipped_unchanged_data",
                            "training_type": "skipped",
                            "should_train": False,
                            "candidate_version": "v1.0",
                            "reason": "Data unchanged",
                        }
                    ),
                    encoding="utf-8",
                )

                with patch.object(
                    sys, "argv", ["run.py", "--prepared-input", str(prep_dir), "--trained-output", str(train_dir)]
                ), patch.object(
                    train_gru_run, "train_and_evaluate_gru", side_effect=AssertionError("should not train")
                ):
                    with mlflow.start_run(run_name="skip-offline"):
                        train_gru_run.main()

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_dir),
                        "--trained-input", str(train_dir),
                        "--evaluation-output", str(eval_dir),
                    ],
                ):
                    eval_reg_run.main()

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_dir),
                        "--trained-input", str(train_dir),
                        "--evaluation-input", str(eval_dir),
                        "--forecast-output", str(fc_dir),
                    ],
                ):
                    gen_fc_run.main()

                snap = json.loads((fc_dir / "analytics_snapshot.json").read_text(encoding="utf-8"))
                self.assertGreater(len(snap["forecasts"]), 0)
                self.assertEqual(snap["model"]["production_version"], "v1.0")
                self.assertTrue(snap["is_fallback"])
                self.assertEqual(snap["forecast_source"], "seasonal_naive_fallback")
                self.assertGreater(len(snap["metrics"]["per_target"]), 0)
            finally:
                while mlflow.active_run() is not None:
                    mlflow.end_run()
                os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                mlflow.tracking.fluent._active_experiment_id = None
                mlflow.set_tracking_uri(prev_uri)

    def test_mlflow_champion_inference_rejected_guard_and_fail_closed_in_aml(self):
        while mlflow.active_run() is not None:
            mlflow.end_run()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            tracking_uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
            prev_uri = mlflow.get_tracking_uri()
            mlflow.set_tracking_uri(tracking_uri)
            try:
                mlflow.set_experiment("test_nyctaxi_stage5")
                df_panel = _synthetic_daily_argo(days=35)
                sig1 = compute_data_signature(df_panel)
                reg_state = load_registry_state(tmp / "missing_reg.json")
                g1 = evaluate_retraining_gate(reg_state, "run-champ-1", sig1, "2024-08")

                prep1 = tmp / "prep1"
                train1 = tmp / "train1"
                eval1 = tmp / "eval1"
                fc1 = tmp / "fc1"
                prep1.mkdir(parents=True, exist_ok=True)
                df_panel.to_parquet(prep1 / "panel.parquet", index=False)
                (prep1 / "registry_state.json").write_text(json.dumps(reg_state), encoding="utf-8")
                (prep1 / "gate_decision.json").write_text(
                    json.dumps({**g1, "run_id": "run-champ-1", "data_signature": sig1, "data_watermark": "2024-08"}),
                    encoding="utf-8",
                )

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep1),
                        "--epochs", "3",
                        "--seq-len", "10",
                        "--trained-output", str(train1),
                    ],
                ):
                    with mlflow.start_run(run_name="train-v1"):
                        train_gru_run.main()

                self.assertGreater((train1 / "model.pt").stat().st_size, 0)

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep1),
                        "--trained-input", str(train1),
                        "--evaluation-output", str(eval1),
                    ],
                ):
                    with mlflow.start_run(run_name="eval-v1"):
                        eval_reg_run.main()

                ref1 = json.loads((eval1 / "model_registry_reference.json").read_text(encoding="utf-8"))
                self.assertTrue(ref1["registry_registered"])
                self.assertEqual(ref1["production_version"], "v1.0")
                mv1 = mlflow.tracking.MlflowClient().get_model_version(
                    "nyc_taxi_daily_gru", ref1["registry_asset_version"]
                )
                self.assertEqual(mv1.tags.get("adf_validation_status"), "pending_adf_validation")

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep1),
                        "--trained-input", str(train1),
                        "--evaluation-input", str(eval1),
                        "--forecast-output", str(fc1),
                    ],
                ):
                    gen_fc_run.main()

                snap1 = json.loads((fc1 / "analytics_snapshot.json").read_text(encoding="utf-8"))
                self.assertEqual(snap1["forecast_source"], "candidate_gru_promoted")
                self.assertFalse(snap1["is_fallback"])
                self.assertGreater(snap1["metrics"]["mae"], 0.0)

                # Simulate ADF commit of updated_registry_state.json -> next run skips retraining & loads MLflow v1.0
                committed_reg = json.loads((eval1 / "updated_registry_state.json").read_text(encoding="utf-8"))
                prep_skip = tmp / "prep_skip"
                train_skip = tmp / "train_skip"
                eval_skip = tmp / "eval_skip"
                fc_skip = tmp / "fc_skip"
                prep_skip.mkdir(parents=True, exist_ok=True)
                df_panel.to_parquet(prep_skip / "panel.parquet", index=False)
                (prep_skip / "registry_state.json").write_text(json.dumps(committed_reg), encoding="utf-8")
                g_skip = evaluate_retraining_gate(committed_reg, "run-skip-mlflow", sig1, "2024-08")
                self.assertFalse(g_skip["should_train"])
                (prep_skip / "gate_decision.json").write_text(
                    json.dumps(
                        {
                            **g_skip,
                            "run_id": "run-skip-mlflow",
                            "data_signature": sig1,
                            "data_watermark": "2024-08",
                        }
                    ),
                    encoding="utf-8",
                )
                with patch.object(
                    sys,
                    "argv",
                    ["run.py", "--prepared-input", str(prep_skip), "--trained-output", str(train_skip)],
                ), patch.object(
                    train_gru_run, "train_and_evaluate_gru", side_effect=AssertionError("must skip")
                ):
                    with mlflow.start_run(run_name="train-skip"):
                        train_gru_run.main()

                self.assertFalse((train_skip / "model.pt").exists())

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_skip),
                        "--trained-input", str(train_skip),
                        "--evaluation-output", str(eval_skip),
                    ],
                ):
                    eval_reg_run.main()

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_skip),
                        "--trained-input", str(train_skip),
                        "--evaluation-input", str(eval_skip),
                        "--forecast-output", str(fc_skip),
                    ],
                ):
                    gen_fc_run.main()

                snap_skip = json.loads((fc_skip / "analytics_snapshot.json").read_text(encoding="utf-8"))
                self.assertEqual(snap_skip["forecast_source"], "champion_gru_mlflow")
                self.assertFalse(snap_skip["is_fallback"])
                self.assertEqual(snap_skip["model"]["production_version"], "v1.0")
                self.assertEqual(snap_skip["metrics"]["mae"], snap1["metrics"]["mae"])

                diag_skip_df = pd.read_parquet(fc_skip / "model_diagnostics" / "model_diagnostics.parquet")
                diag1_df = pd.read_parquet(fc1 / "model_diagnostics" / "model_diagnostics.parquet")
                self.assertEqual(len(diag_skip_df), 4)
                self.assertTrue((diag_skip_df["model_version"] == "v1.0").all())
                self.assertGreater(float(diag_skip_df["mae"].min()), 0.0)
                self.assertEqual(
                    diag_skip_df["wape"].tolist(),
                    diag1_df["wape"].tolist(),
                )

                # Simulate rejected candidate on new data: must NOT register as champion & must score with v1.0 GRU
                df_more = _synthetic_daily_argo(days=40)
                sig2 = compute_data_signature(df_more)
                prep_rej = tmp / "prep_rej"
                train_rej = tmp / "train_rej"
                eval_rej = tmp / "eval_rej"
                fc_rej = tmp / "fc_rej"
                prep_rej.mkdir(parents=True, exist_ok=True)
                train_rej.mkdir(parents=True, exist_ok=True)
                df_more.to_parquet(prep_rej / "panel.parquet", index=False)
                (prep_rej / "registry_state.json").write_text(json.dumps(committed_reg), encoding="utf-8")
                g_rej = evaluate_retraining_gate(committed_reg, "run-rej-2", sig2, "2024-09")
                self.assertTrue(g_rej["should_train"])
                (prep_rej / "gate_decision.json").write_text(
                    json.dumps(
                        {
                            **g_rej,
                            "run_id": "run-rej-2",
                            "data_signature": sig2,
                            "data_watermark": "2024-09",
                        }
                    ),
                    encoding="utf-8",
                )
                # Copy trained model.pt from train1, but emit terrible WAPE so it gets rejected
                (train_rej / "model.pt").write_bytes((train1 / "model.pt").read_bytes())
                pd.read_parquet(train1 / "forecast.parquet").assign(predicted_value=999999.0).to_parquet(
                    train_rej / "forecast.parquet", index=False
                )
                bad_eval = json.loads((train1 / "eval_result.json").read_text(encoding="utf-8"))
                bad_eval["aggregate_metrics"]["wape"] = 999.0
                (train_rej / "eval_result.json").write_text(json.dumps(bad_eval), encoding="utf-8")

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_rej),
                        "--trained-input", str(train_rej),
                        "--evaluation-output", str(eval_rej),
                    ],
                ):
                    with mlflow.start_run(run_name="eval-rej"):
                        eval_reg_run.main()

                ref_rej = json.loads((eval_rej / "model_registry_reference.json").read_text(encoding="utf-8"))
                self.assertFalse(ref_rej["registry_registered"])
                self.assertEqual(ref_rej["production_version"], "v1.0")

                with patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_rej),
                        "--trained-input", str(train_rej),
                        "--evaluation-input", str(eval_rej),
                        "--forecast-output", str(fc_rej),
                    ],
                ):
                    gen_fc_run.main()

                snap_rej = json.loads((fc_rej / "analytics_snapshot.json").read_text(encoding="utf-8"))
                self.assertEqual(snap_rej["forecast_source"], "champion_gru_mlflow")
                self.assertFalse(snap_rej["is_fallback"])
                self.assertEqual(snap_rej["model"]["production_version"], "v1.0")
                # Must NOT serve the rejected candidate's 999999.0 prediction
                self.assertLess(snap_rej["forecasts"][0]["daily_income_usd"], 500000.0)

                diag_rej_df = pd.read_parquet(fc_rej / "model_diagnostics" / "model_diagnostics.parquet")
                self.assertEqual(len(diag_rej_df), 4)
                self.assertTrue((diag_rej_df["model_version"] == "v1.0").all())
                self.assertEqual(diag_rej_df["wape"].tolist(), diag1_df["wape"].tolist())
                self.assertFalse((diag_rej_df["wape"] >= 999.0).any())

                # Inside Azure ML, missing champion model on skip/rejected must fail-closed (RuntimeError)
                broken_reg = json.loads(json.dumps(committed_reg))
                broken_reg["versions"][0]["registry_version"] = "9999"
                (eval_skip / "updated_registry_state.json").write_text(json.dumps(broken_reg), encoding="utf-8")
                with patch.dict(os.environ, {"AZUREML_RUN_ID": "aml-prod-fail-check"}), patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--prepared-input", str(prep_skip),
                        "--trained-input", str(train_skip),
                        "--evaluation-input", str(eval_skip),
                        "--forecast-output", str(tmp / "fc_fail"),
                    ],
                ):
                    with self.assertRaises(RuntimeError):
                        gen_fc_run.main()
            finally:
                while mlflow.active_run() is not None:
                    mlflow.end_run()
                os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
                os.environ.pop("MLFLOW_EXPERIMENT_NAME", None)
                mlflow.tracking.fluent._active_experiment_id = None
                mlflow.set_tracking_uri(prev_uri)

    def test_train_gru_and_evaluate_reject_corrupt_or_nan_candidate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state = load_registry_state(tmp / "missing.json")
            sig = compute_data_signature(_synthetic_daily_argo(days=20))
            g0 = evaluate_retraining_gate(state, "run-nan", sig, "2024-08")
            # Initial training with NaN WAPE must NOT be promoted
            state2 = record_training_result(
                state,
                g0,
                "run-nan",
                sig,
                "2024-08",
                "adf_schedule_trigger",
                {
                    "train_start": "2024-01-01",
                    "train_end": "2024-06-30",
                    "val_start": "2024-07-01",
                    "val_end": "2024-07-31",
                    "test_start": "2024-08-01",
                    "test_end": "2024-08-20",
                },
                {"mae": 1.0, "rmse": 1.0, "wape": float("nan"), "baseline_mae": 2.0},
            )
            self.assertEqual(state2["versions"][0]["promotion_status"], "rejected")
            self.assertIsNone(state2["production_version"])

    def test_azureml_namespace_does_not_shadow_mlflow(self):
        repo_root = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as tmpdir:
            sib_pkg = Path(tmpdir) / "azureml" / "sibling_probe"
            sib_pkg.mkdir(parents=True, exist_ok=True)
            (sib_pkg / "__init__.py").write_text("PROBE_OK = True\n", encoding="utf-8")
            script = (
                "import importlib, importlib.util, sys; "
                f"sys.path.insert(0, {repo_root!r}); "
                f"sys.path.insert(1, {tmpdir!r}); "
                "import azureml.components.train_gru.run as tr; "
                "import azureml.sibling_probe as sp; "
                "assert hasattr(tr, 'main') and sp.PROBE_OK; "
                "spec = importlib.util.find_spec('azureml.mlflow'); "
                "ml_ok = (spec is None) or (importlib.import_module('azureml.mlflow') is not None); "
                "assert ml_ok"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")


if __name__ == "__main__":
    unittest.main()
