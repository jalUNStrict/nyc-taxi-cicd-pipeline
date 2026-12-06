import tempfile
import unittest
from pathlib import Path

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

            # 3) New scheduled run with unchanged data -> still retrains and advances the version:
            #    the batch graph has no model cache, so a skipped run would leave the downstream
            #    components without artifacts. The gate governs versioning, not compute.
            g_same = evaluate_retraining_gate(
                state, run_id="run-same", data_signature=sig_aug, data_watermark="2024-08"
            )
            self.assertTrue(g_same["should_train"])
            self.assertEqual(g_same["training_action"], "retrained")
            self.assertEqual(g_same["candidate_version"], "v1.1")
            self.assertIn("unchanged", g_same["reason"])
            state = record_training_result(
                state, g_same, "run-same", sig_aug, "2024-08", "adf_schedule_trigger", splits, metrics_good
            )
            self.assertEqual(state["completed_retraining_count"], 1)
            self.assertEqual(len(state["versions"]), 2)
            self.assertEqual(state["production_version"], "v1.1")

            # 4) Three separate incremental scheduled retrains (v1.2 .. v1.4)
            for step, wm in enumerate(["2024-09", "2024-10", "2024-11"], start=2):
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


if __name__ == "__main__":
    unittest.main()
