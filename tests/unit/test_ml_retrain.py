import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
            self.assertTrue((out_dir / "forecast.parquet").exists())

    def test_generate_forecast_skip_produces_nonempty_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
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


if __name__ == "__main__":
    unittest.main()
