import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.train_retrain import (
    compute_drift_metrics,
    enrich_airport_indicators,
    run_retraining_experiment,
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


if __name__ == "__main__":
    unittest.main()
