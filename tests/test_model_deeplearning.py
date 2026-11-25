import unittest
import numpy as np
import pandas as pd
from src.model_deeplearning import detect_anomaly, train_mlp_model


class TestModelDeepLearning(unittest.TestCase):
    def test_train_mlp_model(self):
        np.random.seed(42)
        n_samples = 50
        X_train = pd.DataFrame(
            {
                "passenger_count": np.random.randint(1, 4, n_samples),
                "trip_distance": np.random.uniform(1.0, 10.0, n_samples),
                "trip_duration_minutes": np.random.uniform(5.0, 30.0, n_samples),
                "pickup_hour": np.random.randint(0, 24, n_samples),
                "day_of_week": np.random.randint(0, 7, n_samples),
                "is_rush_hour": np.random.randint(0, 2, n_samples),
                "is_weekend": np.random.randint(0, 2, n_samples),
                "is_airport_trip": [0] * n_samples,
                "haversine_distance_miles": np.random.uniform(0.5, 8.0, n_samples),
                "distance_ratio": np.random.uniform(1.0, 2.5, n_samples),
            }
        )
        y_train = pd.Series(3.0 + X_train["trip_distance"] * 3.0 + np.random.normal(0, 0.5, n_samples))

        X_val = X_train.iloc[:10]
        y_val = y_train.iloc[:10]

        model, scaler, metrics = train_mlp_model(X_train, y_train, X_val, y_val, version_tag="test_v1")
        self.assertIsNotNone(model)
        self.assertIsNotNone(scaler)
        self.assertIn("mae", metrics)
        self.assertIn("r2", metrics)

    def test_detect_anomaly_overcharge(self):
        result = detect_anomaly(
            y_actual=45.0,
            y_pred=15.0,
            trip_distance=3.0,
            haversine_distance=2.5,
        )
        self.assertEqual(result["anomaly_status"], "Indikasi Overcharge")

    def test_detect_anomaly_detour(self):
        result = detect_anomaly(
            y_actual=15.0,
            y_pred=15.0,
            trip_distance=8.0,
            haversine_distance=1.5,
        )
        self.assertEqual(result["anomaly_status"], "Indikasi Detour")


if __name__ == "__main__":
    unittest.main()
