import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.forecast_corporate import run_corporate_forecasting
from src.config import SAMPLE_DATA_DIR
from src.medallion import build_gold_stage, build_silver_stage
from src.transform import generate_daily_corporate_argo, generate_hourly_demand, generate_od_route_summary
from src.validate import (
    validate_gold_corporate_forecast_contract,
    validate_gold_daily_argo_contract,
    validate_gold_hourly_demand_contract,
    validate_gold_od_route_contract,
)


def _synthetic_daily_argo(days: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for d in dates:
        dow = d.day_of_week
        weekend_boost = 0.85 if dow >= 5 else 1.10
        for vid in (1, 2):
            scale = 1.0 if vid == 1 else 2.6
            orders = int(15000 * scale * weekend_boost + rng.normal(0, 400))
            pax = int(orders * 1.35)
            miles = orders * 3.4
            km = miles * 1.60934
            fare = orders * 18.5
            rev = orders * 25.0
            rows.append(
                {
                    "pickup_date": d.strftime("%Y-%m-%d"),
                    "vendorid": vid,
                    "trip_orders": orders,
                    "total_passengers": pax,
                    "total_distance_miles": miles,
                    "total_km": km,
                    "total_fare_usd": fare,
                    "total_revenue_usd": rev,
                }
            )
    return pd.DataFrame(rows)


class TestCorporateForecastAndMedallion(unittest.TestCase):
    def test_daily_argo_od_route_hourly_and_14d_forecast(self):
        daily_raw = _synthetic_daily_argo(days=40)
        daily_argo = generate_daily_corporate_argo(daily_raw)
        validate_gold_daily_argo_contract(daily_argo)
        self.assertEqual(len(daily_argo), 80)  # 40 hari * 2 corporate vendor

        zones_df = pd.DataFrame(
            [
                {
                    "locationid": 230,
                    "zone": "Times Sq",
                    "borough": "Manhattan",
                    "centroid_lat": 40.76,
                    "centroid_lon": -73.98,
                },
                {
                    "locationid": 234,
                    "zone": "Union Sq",
                    "borough": "Manhattan",
                    "centroid_lat": 40.73,
                    "centroid_lon": -73.99,
                },
                {
                    "locationid": 132,
                    "zone": "JFK",
                    "borough": "Queens",
                    "centroid_lat": 40.64,
                    "centroid_lon": -73.78,
                },
            ]
        )
        od_raw = pd.DataFrame(
            [
                {
                    "pulocationid": 230,
                    "dolocationid": 234,
                    "trip_count": 5000,
                    "total_passengers": 6500,
                    "sum_distance_miles": 10000.0,
                    "sum_duration_minutes": 60000.0,
                    "sum_fare_usd": 65000.0,
                    "total_revenue_usd": 85000.0,
                },
                {
                    "pulocationid": 230,
                    "dolocationid": 132,
                    "trip_count": 800,
                    "total_passengers": 1200,
                    "sum_distance_miles": 14400.0,
                    "sum_duration_minutes": 36000.0,
                    "sum_fare_usd": 56000.0,
                    "total_revenue_usd": 64000.0,
                },
                {
                    "pulocationid": 234,
                    "dolocationid": 132,
                    "trip_count": 20,
                    "total_passengers": 25,
                    "sum_distance_miles": 340.0,
                    "sum_duration_minutes": 900.0,
                    "sum_fare_usd": 1400.0,
                    "total_revenue_usd": 1600.0,
                },
            ]
        )
        od_df = generate_od_route_summary(od_raw, zones_df)
        validate_gold_od_route_contract(od_df)
        self.assertIn("Rame", set(od_df["route_density_tier"]))
        self.assertIn("Sepi", set(od_df["route_density_tier"]))

        hr_raw = pd.DataFrame(
            [
                {
                    "pulocationid": 230,
                    "pickup_hour": 18,
                    "is_weekend": 0,
                    "trip_orders": 1200,
                    "total_passengers": 1600,
                },
                {
                    "pulocationid": 234,
                    "pickup_hour": 4,
                    "is_weekend": 1,
                    "trip_orders": 45,
                    "total_passengers": 60,
                },
            ]
        )
        hr_df = generate_hourly_demand(hr_raw, zones_df)
        validate_gold_hourly_demand_contract(hr_df)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            gold_root = tmp_path / "gold_outputs"
            model_dir = tmp_path / "models" / "production"
            (gold_root / "daily_corporate_argo").mkdir(parents=True)
            (gold_root / "od_route_summary").mkdir(parents=True)
            (gold_root / "hourly_demand").mkdir(parents=True)

            daily_argo.to_parquet(gold_root / "daily_corporate_argo" / "daily_corporate_argo.parquet", index=False)
            od_df.to_parquet(gold_root / "od_route_summary" / "od_route_summary.parquet", index=False)
            hr_df.to_parquet(gold_root / "hourly_demand" / "hourly_demand.parquet", index=False)

            fc_df, snapshot = run_corporate_forecasting(
                gold_root=gold_root,
                model_dir=model_dir,
                horizon_days=14,
            )
            validate_gold_corporate_forecast_contract(fc_df)
            self.assertEqual(set(fc_df["metric_name"]), {"daily_income_usd", "daily_passengers", "daily_km"})
            self.assertEqual(set(fc_df["vendorid"]), {1, 2})
            self.assertEqual(len(snapshot["vendor_summary"]), 2)
            self.assertEqual(len(snapshot["forecast_next_14d"]), 2 * 3 * 14)
            self.assertTrue((model_dir / "analytics_snapshot.json").exists())

    def test_sequential_medallion_silver_then_gold_builds_delta(self):
        raw_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_trips.csv")
        import json
        zones_raw = pd.DataFrame(json.loads((SAMPLE_DATA_DIR / "sample_zones.json").read_text(encoding="utf-8")))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            silver_root = tmp_path / "silver"
            gold_ml = tmp_path / "gold_ml"
            gold_out = tmp_path / "gold_out"
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()

            df_silver, df_zones, silver_info = build_silver_stage(
                raw_df, zones_raw, silver_root=silver_root, valid_year=2024
            )
            self.assertTrue(silver_info["silver_verified"])
            self.assertTrue((silver_root / "delta" / "trips_enriched" / "_delta_log").exists())

            gold_info = build_gold_stage(
                df_silver,
                df_zones,
                raw_dir=raw_dir,
                silver_root=silver_root,
                gold_ml_dir=gold_ml,
                gold_out_root=gold_out,
                require_population_aggregates=False,
            )
            self.assertGreater(gold_info["ml_features_rows"], 0)
            self.assertTrue((gold_out / "daily_corporate_argo" / "daily_corporate_argo.parquet").exists())
            self.assertTrue((gold_out / "od_route_summary" / "od_route_summary.parquet").exists())
            self.assertTrue((gold_out / "hourly_demand" / "hourly_demand.parquet").exists())


if __name__ == "__main__":
    unittest.main()
