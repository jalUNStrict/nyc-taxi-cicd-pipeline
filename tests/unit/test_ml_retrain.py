import contextlib
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from ml.train_retrain import (
    _log_to_mlflow,
    compute_dataset_signature,
    compute_drift_metrics,
    compute_segment_residuals,
    enrich_airport_indicators,
    evaluate_subgroup_fairness,
    run_retraining_experiment,
    should_retrain_model,
    temporal_split,
)
from src.config import ML_FEATURE_COLUMNS, POST_TRIP_LEAKAGE_COLUMNS


def _make_synthetic_gold_ml(rows_per_wave: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frames = []
    base_ts = pd.Timestamp("2023-01-01T00:00:00")
    for wave in range(1, 7):
        n = rows_per_wave
        dist = rng.uniform(0.8, 12.0 + wave * 0.5, size=n)
        dur = dist * rng.uniform(3.0, 5.0, size=n)
        hav = np.maximum(dist * 0.85, 0.5)
        fare = 3.0 + dist * 2.5 + dur * 0.3 + rng.normal(0.0, 0.8, size=n)
        df_w = pd.DataFrame(
            {
                "trip_record_key": [f"k_{wave}_{i}" for i in range(n)],
                "batch_wave": wave,
                "tpep_pickup_datetime": [base_ts + pd.Timedelta(minutes=30 * ((wave - 1) * n + i)) for i in range(n)],
                "vendorid": rng.choice([1, 2], size=n),
                "passenger_count": rng.choice([1, 2, 3], size=n),
                "trip_distance": dist,
                "ratecodeid": np.ones(n),
                "pulocationid": rng.integers(1, 260, size=n),
                "dolocationid": rng.integers(1, 260, size=n),
                "payment_type": rng.choice([1, 2], size=n),
                "extra": np.full(n, 0.5),
                "mta_tax": np.full(n, 0.5),
                "improvement_surcharge": np.full(n, 1.0),
                "congestion_surcharge": np.full(n, 2.5),
                "airport_fee": np.zeros(n),
                "trip_duration_minutes": dur,
                "pu_centroid_lat": rng.uniform(40.6, 40.85, size=n),
                "pu_centroid_lon": rng.uniform(-74.02, -73.78, size=n),
                "do_centroid_lat": rng.uniform(40.6, 40.85, size=n),
                "do_centroid_lon": rng.uniform(-74.02, -73.78, size=n),
                "pickup_hour": rng.integers(0, 24, size=n),
                "day_of_week": rng.integers(0, 7, size=n),
                "is_rush_hour": rng.choice([0, 1], size=n),
                "is_weekend": rng.choice([0, 1], size=n),
                "is_airport_trip": rng.choice([0, 1], size=n),
                "avg_speed_mph": np.clip((dist / np.maximum(dur, 0.1)) * 60.0, 0.0, 120.0),
                "haversine_distance_miles": hav,
                "distance_ratio": np.round(dist / hav, 2),
                "fare_amount": np.maximum(fare, 2.5),
            }
        )
        frames.append(df_w)
    return pd.concat(frames, ignore_index=True)


class TestMLRetrain(unittest.TestCase):
    def test_temporal_split_is_chronological(self):
        df = _make_synthetic_gold_ml(rows_per_wave=20).sample(frac=1.0, random_state=7)
        train_df, val_df, test_df = temporal_split(df)

        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        self.assertLessEqual(train_df["tpep_pickup_datetime"].max(), val_df["tpep_pickup_datetime"].min())
        self.assertLessEqual(val_df["tpep_pickup_datetime"].max(), test_df["tpep_pickup_datetime"].min())

    def test_drift_metrics_detect_shift(self):
        df = _make_synthetic_gold_ml(rows_per_wave=40)
        ref_df = df[df["batch_wave"] == 1]
        same_psi, same_p = compute_drift_metrics(ref_df, ref_df)
        self.assertEqual(same_psi, 0.0)
        self.assertEqual(same_p, 1.0)

        shifted = ref_df.copy()
        shifted["trip_distance"] = shifted["trip_distance"] + 15.0
        shifted["avg_speed_mph"] = shifted["avg_speed_mph"] + 25.0
        shift_psi, shift_p = compute_drift_metrics(ref_df, shifted)
        self.assertGreater(shift_psi, 0.1)
        self.assertLess(shift_p, 0.05)

    def test_retraining_experiment_produces_all_cycles_and_clean_bundle(self):
        df = _make_synthetic_gold_ml(rows_per_wave=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            metrics_dir = tmp_path / "metrics"
            model_dir = tmp_path / "model"

            metrics_df, metadata = run_retraining_experiment(
                df_all=df,
                output_metrics_dir=metrics_dir,
                model_output_dir=model_dir,
                fast_mode=True,
                trigger_event="schedule",
                trigger_run_id="run-99",
            )

            # 5 cycles (v1.0..v1.4) x 2 models (XGBoost, MLP) = 10 rows
            self.assertEqual(len(metrics_df), 10)
            self.assertEqual(list(metrics_df["cycle_version"].unique()), ["v1.0", "v1.1", "v1.2", "v1.3", "v1.4"])
            self.assertEqual(set(metrics_df["model_type"].unique()), {"XGBoost", "MLP"})

            v10 = metrics_df[metrics_df["cycle_version"] == "v1.0"]
            self.assertTrue((v10["psi"] == 0.0).all())
            self.assertTrue((v10["ks_pvalue"] == 1.0).all())

            # Verify saved artifacts & inference consistency
            for fname in ["model.pkl", "preprocessing.pkl", "feature_schema.json", "model_metadata.json"]:
                self.assertTrue((model_dir / fname).exists(), f"Missing {fname}")
            self.assertTrue((metrics_dir / "retraining_metrics.parquet").exists())
            self.assertTrue((metrics_dir / "feature_importance.parquet").exists())
            self.assertTrue((metrics_dir / "subgroup_metrics.parquet").exists())
            self.assertIn("train_rmse", metrics_df.columns)

            schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))
            self.assertEqual(schema["feature_columns"], ML_FEATURE_COLUMNS)
            self.assertTrue(set(schema["feature_columns"]).isdisjoint(set(POST_TRIP_LEAKAGE_COLUMNS) | {"fare_amount"}))

            with open(model_dir / "model.pkl", "rb") as f:
                model = pickle.load(f)
            with open(model_dir / "preprocessing.pkl", "rb") as f:
                preprocessor = pickle.load(f)

            df_enriched = enrich_airport_indicators(df.head(5))
            preds = model.predict(preprocessor.transform(df_enriched[ML_FEATURE_COLUMNS]))
            self.assertEqual(len(preds), 5)
            self.assertGreater(metadata["sigma_res"], 0.0)
            self.assertIn("segment_residuals", metadata)
            self.assertEqual(set(metadata["segment_residuals"].keys()), {"non_airport", "airport", "long_trip"})
            self.assertEqual(metadata["trigger_event"], "schedule")
            self.assertEqual(metadata["trigger_run_id"], "run-99")
            event_files = list((metrics_dir / "events").glob("retrain_event_*_schedule.json"))
            self.assertEqual(len(event_files), 1)

    def test_segment_residuals_resists_small_sample_outlier_and_audits_non_airport_long(self):
        rng = np.random.default_rng(123)

        # 1) Batas bawah n=9 (<10): wajib fallback ke global_mu & global_sigma
        df_9 = pd.DataFrame({"is_airport_trip": np.zeros(9, dtype=int), "trip_distance": np.full(9, 18.0)})
        s9 = compute_segment_residuals(df_9, np.full(9, 70.0), np.full(9, 60.0), global_mu=0.5, global_sigma=3.2)
        self.assertEqual(s9["long_trip"], {"mu_res": 0.5, "sigma_res": 3.2})

        # 2) Batas minimum n=10: wajib tahan outlier ekstrem +$200 (tidak terseret interpolasi kuantil)
        df_10 = pd.DataFrame({"is_airport_trip": np.zeros(10, dtype=int), "trip_distance": np.full(10, 18.0)})
        y_pred_10 = np.full(10, 60.0)
        y_val_10 = y_pred_10 + rng.normal(0.0, 2.0, size=10)
        y_val_10[0] = 260.0  # outlier ekstrem +$200
        s10 = compute_segment_residuals(df_10, y_val_10, y_pred_10, global_mu=0.0, global_sigma=3.0)
        self.assertLess(s10["long_trip"]["sigma_res"], 6.0)

        # 3) n=40 & n=199 (<200 -> cabang trimmed) vs n=200 (>=200 -> raw mean/std)
        for n, expect_trimmed in [(40, True), (199, True), (200, False)]:
            df_n = pd.DataFrame({"is_airport_trip": np.zeros(n, dtype=int), "trip_distance": np.full(n, 18.0)})
            y_pred_n = np.full(n, 60.0)
            y_val_n = y_pred_n + rng.normal(0.0, 2.0, size=n)
            y_val_n[0] = 260.0  # outlier ekstrem +$200
            sn = compute_segment_residuals(df_n, y_val_n, y_pred_n, global_mu=0.0, global_sigma=3.0)
            if expect_trimmed:
                self.assertLess(sn["long_trip"]["sigma_res"], 6.0)
            else:
                self.assertGreater(sn["long_trip"]["sigma_res"], 10.0)

        # 4) Verifikasi kolom & pemisahan Airport vs Non-Airport pada LongTrip
        mix_df = pd.DataFrame(
            {
                "is_airport_trip": np.array([0] * 10 + [1] * 10, dtype=int),
                "trip_distance": np.full(20, 18.0),
                "is_rush_hour": np.array([1] * 10 + [0] * 10, dtype=int),
            }
        )
        y_pred_mix = np.full(20, 60.0)
        y_true_mix = np.array([62.0] * 10 + [70.0] * 10)
        fairness = evaluate_subgroup_fairness(mix_df, y_true_mix, y_pred_mix, "XGBoost")
        expected_cols = {"model_type", "subgroup", "row_count", "share_pct", "mae", "rmse", "r2", "mape"}
        self.assertTrue(expected_cols.issubset(set(fairness.columns)))
        by_sub = fairness.set_index("subgroup")
        self.assertIn("LongTrip (>15 mi)", by_sub.index)
        self.assertIn("LongTrip Non-Airport (>15 mi)", by_sub.index)
        self.assertEqual(int(by_sub.loc["LongTrip (>15 mi)", "row_count"]), 20)
        self.assertEqual(int(by_sub.loc["LongTrip Non-Airport (>15 mi)", "row_count"]), 10)
        self.assertAlmostEqual(float(by_sub.loc["LongTrip Non-Airport (>15 mi)", "mae"]), 2.0, places=4)
        self.assertAlmostEqual(float(by_sub.loc["LongTrip Non-Airport (>15 mi)", "share_pct"]), 50.0, places=2)

    def test_log_to_mlflow_routes_xgboost_and_mlp_for_mlflow_v2_and_v3(self):
        calls: list[tuple[str, dict]] = []

        def _make_fake_mlflow(v3_style: bool):
            fake_mlflow = types.ModuleType("mlflow")
            fake_sklearn = types.ModuleType("mlflow.sklearn")
            fake_xgboost = types.ModuleType("mlflow.xgboost")
            fake_mlflow.set_tracking_uri = lambda uri: calls.append(("uri", {"uri": uri}))
            fake_mlflow.set_experiment = lambda name: calls.append(("exp", {"name": name}))
            fake_mlflow.start_run = lambda run_name=None: contextlib.nullcontext()
            fake_mlflow.log_params = lambda p: calls.append(("params", p))
            fake_mlflow.log_metrics = lambda m: calls.append(("metrics", m))
            fake_mlflow.sklearn = fake_sklearn
            fake_mlflow.xgboost = fake_xgboost

            if v3_style:
                def sklearn_log(sk_model, artifact_path=None, registered_model_name=None,
                                name=None, skops_trusted_types=None):
                    calls.append(("sklearn", {
                        "sk_model": sk_model,
                        "artifact_path": artifact_path,
                        "registered_model_name": registered_model_name,
                        "name": name,
                        "skops_trusted_types": skops_trusted_types,
                    }))

                def xgb_log(xgb_model, artifact_path=None, registered_model_name=None, name=None):
                    calls.append(("xgboost", {
                        "xgb_model": xgb_model,
                        "artifact_path": artifact_path,
                        "registered_model_name": registered_model_name,
                        "name": name,
                    }))
            else:
                def sklearn_log(sk_model, artifact_path=None, registered_model_name=None):
                    calls.append(("sklearn", {
                        "sk_model": sk_model,
                        "artifact_path": artifact_path,
                        "registered_model_name": registered_model_name,
                    }))

                def xgb_log(xgb_model, artifact_path=None, registered_model_name=None):
                    calls.append(("xgboost", {
                        "xgb_model": xgb_model,
                        "artifact_path": artifact_path,
                        "registered_model_name": registered_model_name,
                    }))

            fake_sklearn.log_model = sklearn_log
            fake_xgboost.log_model = xgb_log
            return {
                "mlflow": fake_mlflow,
                "mlflow.sklearn": fake_sklearn,
                "mlflow.xgboost": fake_xgboost,
            }

        xgb_model = XGBRegressor()
        mlp_model = MLPRegressor()

        with patch.dict(sys.modules, _make_fake_mlflow(v3_style=True)):
            _log_to_mlflow("sqlite:///x.db", "exp", "r1", {"a": 1}, {"rmse": 2.0}, "nyctaxi", xgb_model)
            _log_to_mlflow("sqlite:///x.db", "exp", "r2", {"a": 1}, {"rmse": 3.0}, "nyctaxi", mlp_model)

        xgb_calls = [c for c in calls if c[0] == "xgboost"]
        sk_calls = [c for c in calls if c[0] == "sklearn"]
        self.assertEqual(len(xgb_calls), 1)
        self.assertEqual(xgb_calls[0][1]["name"], "model")
        self.assertIsNone(xgb_calls[0][1]["artifact_path"])
        self.assertEqual(xgb_calls[0][1]["registered_model_name"], "nyctaxi")

        self.assertEqual(len(sk_calls), 1)
        self.assertEqual(sk_calls[0][1]["name"], "model")
        self.assertEqual(
            sk_calls[0][1]["skops_trusted_types"],
            ["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"],
        )

        calls.clear()
        with patch.dict(sys.modules, _make_fake_mlflow(v3_style=False)):
            _log_to_mlflow("sqlite:///x.db", "exp", "r3", {"a": 1}, {"rmse": 2.0}, "nyctaxi", xgb_model)

        xgb_v2_calls = [c for c in calls if c[0] == "xgboost"]
        self.assertEqual(len(xgb_v2_calls), 1)
        self.assertEqual(xgb_v2_calls[0][1]["artifact_path"], "model")

    def test_conditional_retrain_gate_triggers_and_skips_accurately(self):
        df = _make_synthetic_gold_ml(rows_per_wave=25)
        sig = compute_dataset_signature(df)

        run_no_prev, reason_no_prev, _ = should_retrain_model(df, None)
        self.assertTrue(run_no_prev)
        self.assertEqual(reason_no_prev, "no_existing_production_model")

        same_meta = {"dataset_signature": sig}
        run_skip, reason_skip, _ = should_retrain_model(df, same_meta, psi_threshold=0.50, force=False)
        self.assertFalse(run_skip)
        self.assertEqual(reason_skip, "skipped_no_new_data")

        run_force, reason_force, _ = should_retrain_model(df, same_meta, psi_threshold=0.50, force=True)
        self.assertTrue(run_force)
        self.assertEqual(reason_force, "forced_retrain")

        df_expanded = pd.concat([df, df.head(5)], ignore_index=True)
        run_new, reason_new, _ = should_retrain_model(df_expanded, same_meta, psi_threshold=100.0)
        self.assertTrue(run_new)
        self.assertEqual(reason_new, "new_gold_data_detected")


if __name__ == "__main__":
    unittest.main()
