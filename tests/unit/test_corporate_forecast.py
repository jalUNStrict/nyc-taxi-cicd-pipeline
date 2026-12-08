import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.forecast_corporate import (
    TARGET_NAMES,
    build_analytics_snapshot,
    prepare_daily_panel,
    train_and_evaluate_gru,
)
from src.config import BASE_DIR, REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS


def _synthetic_daily_argo(days: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for d in dates:
        dow = d.day_of_week
        factor = 0.85 if dow >= 5 else 1.12
        for vid in (1, 2):
            scale = 1.0 if vid == 1 else 2.2
            orders = int(12000 * scale * factor + rng.normal(0, 200))
            pax = int(orders * 1.35)
            miles = round(orders * 3.1, 2)
            km = round(miles * 1.60934, 2)
            rev = round(orders * 22.5, 2)
            rows.append(
                {
                    "pickup_date": d.strftime("%Y-%m-%d"),
                    "vendorid": vid,
                    "vendor_name": f"Vendor {vid}",
                    "trip_orders": orders,
                    "total_passengers": pax,
                    "orders_with_known_passengers": orders,
                    "income_observed_count": orders,
                    "total_distance_miles": miles,
                    "distance_observed_count": orders,
                    "total_km": km,
                    "total_revenue_usd": rev,
                    "avg_revenue_per_trip": 22.5,
                    "avg_km_per_trip": 4.99,
                    "day_of_week": dow,
                    "is_weekend": int(dow >= 5),
                }
            )
    return pd.DataFrame(rows)


class TestCorporateForecastGRU(unittest.TestCase):
    def test_pytorch_gru_four_targets_and_14d_forecast(self):
        df_daily = _synthetic_daily_argo(days=55)
        res = train_and_evaluate_gru(df_daily, seq_len=14, epochs=8, horizon_days=14)

        df_fc = res["forecast_df"]
        self.assertEqual(list(df_fc.columns), REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS)
        self.assertEqual(set(df_fc["metric_name"].unique()), set(TARGET_NAMES))

        future_rows = df_fc[df_fc["record_type"] == "forecast"]
        # 2 vendors * 4 metrics * 14 days = 112 forecast rows
        self.assertEqual(len(future_rows), 112)
        self.assertTrue(np.isfinite(future_rows["predicted_value"].to_numpy(dtype=float)).all())
        self.assertTrue((future_rows["predicted_value"] >= 0.0).all())

        # Holdout residual histograms present for all 4 targets
        for target in TARGET_NAMES:
            hist = res["residual_histograms"].get(target, [])
            self.assertGreater(len(hist), 0)
            self.assertGreater(sum(b["count"] for b in hist), 0)

        # Chronological split boundaries strictly ordered
        sp = res["splits"]
        self.assertLess(sp["train_end"], sp["val_start"])
        self.assertLess(sp["val_end"], sp["test_start"])

    def test_azureml_four_components_end_to_end(self):
        df_daily = _synthetic_daily_argo(days=45)
        df_od = pd.DataFrame(
            [
                {
                    "period_start": "2024-01-01",
                    "period_end": "2024-02-14",
                    "pulocationid": 230,
                    "pu_zone": "Times Sq",
                    "pu_borough": "Manhattan",
                    "dolocationid": 234,
                    "do_zone": "Union Sq",
                    "do_borough": "Manhattan",
                    "trip_count": 5000,
                    "total_passengers": 6500,
                    "avg_trip_distance_miles": 2.0,
                    "avg_trip_km": 3.22,
                    "avg_haversine_miles": 1.6,
                    "total_revenue_usd": 85000.0,
                    "route_density_tier": "Rame",
                }
            ]
        )
        df_hourly = pd.DataFrame(
            [
                {
                    "pickup_date": "2024-01-01",
                    "pulocationid": 230,
                    "pu_zone": "Times Sq",
                    "pu_borough": "Manhattan",
                    "pickup_hour": 18,
                    "is_weekend": 0,
                    "trip_orders": 120,
                    "total_passengers": 160,
                    "orders_with_known_passengers": 115,
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            gold_ts = root / "gold_ts"
            gold_routes = root / "gold_routes"
            gold_hourly = root / "gold_hourly"
            prep_out = root / "prep_out"
            train_out = root / "train_out"
            eval_out = root / "eval_out"
            fc_out = root / "fc_out"

            for d in (gold_ts, gold_routes, gold_hourly):
                d.mkdir(parents=True)
            df_daily.to_parquet(gold_ts / "daily_timeseries.parquet", index=False)
            df_od.to_parquet(gold_routes / "od_route_summary.parquet", index=False)
            df_hourly.to_parquet(gold_hourly / "hourly_demand.parquet", index=False)

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "azureml.components.prepare_timeseries.run",
                    "--gold-timeseries-input",
                    str(gold_ts),
                    "--run-id",
                    "aml-test-run-1",
                    "--data-watermark",
                    "2024-02",
                    "--data-mode",
                    "historical_replay",
                    "--prepared-output",
                    str(prep_out),
                ],
                cwd=BASE_DIR,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "azureml.components.train_gru.run",
                    "--prepared-input",
                    str(prep_out),
                    "--horizon-days",
                    "14",
                    "--epochs",
                    "4",
                    "--seq-len",
                    "10",
                    "--trained-output",
                    str(train_out),
                ],
                cwd=BASE_DIR,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "azureml.components.evaluate_register.run",
                    "--prepared-input",
                    str(prep_out),
                    "--trained-input",
                    str(train_out),
                    "--trigger-event",
                    "adf_schedule_trigger",
                    "--evaluation-output",
                    str(eval_out),
                ],
                cwd=BASE_DIR,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "azureml.components.generate_forecast.run",
                    "--prepared-input",
                    str(prep_out),
                    "--trained-input",
                    str(train_out),
                    "--evaluation-input",
                    str(eval_out),
                    "--gold-routes-input",
                    str(gold_routes),
                    "--gold-hourly-input",
                    str(gold_hourly),
                    "--horizon-days",
                    "14",
                    "--forecast-output",
                    str(fc_out),
                ],
                cwd=BASE_DIR,
                check=True,
            )

            snap = json.loads((fc_out / "analytics_snapshot.json").read_text(encoding="utf-8"))
            ptr = json.loads((fc_out / "latest_pointer.json").read_text(encoding="utf-8"))
            self.assertEqual(snap["run_id"], "aml-test-run-1")
            self.assertEqual(snap["model"]["production_version"], "v1.0")
            self.assertEqual(snap["model"]["retraining_count"], 0)
            self.assertEqual(ptr["snapshot_blob"], "gold/published/runs/aml-test-run-1/analytics_snapshot.json")
            self.assertTrue((fc_out / "retraining_history" / "retraining_history.parquet").exists())
            self.assertTrue((fc_out / "model_diagnostics" / "model_diagnostics.parquet").exists())

    def test_snapshot_builder_compact_hourly_profile(self):
        df_daily = _synthetic_daily_argo(days=35)
        res = train_and_evaluate_gru(df_daily, seq_len=10, epochs=4, horizon_days=7)
        reg = {
            "production_version": "v1.0",
            "latest_candidate_version": "v1.0",
            "completed_retraining_count": 0,
            "versions": [],
        }
        snap = build_analytics_snapshot(
            df_daily=df_daily,
            df_forecast=res["forecast_df"],
            df_od=None,
            df_hourly=None,
            eval_result=res,
            registry_state=reg,
            run_id="snap-1",
            data_watermark="2024-02",
            horizon_days=7,
        )
        self.assertEqual(snap["forecast_horizon_days"], 7)
        self.assertEqual(snap["routes"]["classification_type"], "historical_ranking")
        self.assertIn("daily_trip_orders", snap["diagnostics"]["residual_histogram"])


class TestTrainingProtocol(unittest.TestCase):
    """Guards the fixes for the three silent forecasting defects (val split unused,
    vendor-shortest seq_len, un-filled calendar gaps)."""

    def test_date_gaps_are_zero_filled_before_windowing(self):
        df_daily = _synthetic_daily_argo(days=30)
        gap_days = {"2024-01-05", "2024-01-06", "2024-01-07"}
        gapped = df_daily[~df_daily["pickup_date"].isin(gap_days)].copy()

        raw = prepare_daily_panel(gapped)
        filled = prepare_daily_panel(gapped, fill_covered_date_gaps=True)

        self.assertEqual(len(raw), len(gapped))
        self.assertEqual(len(filled), 30 * gapped["vendorid"].nunique())
        gap_rows = filled[filled["pickup_date"].isin(pd.to_datetime(sorted(gap_days)))]
        self.assertEqual(len(gap_rows), 3 * gapped["vendorid"].nunique())
        self.assertTrue((gap_rows["trip_orders"] == 0).all())

    def test_short_vendor_does_not_shrink_window_and_early_stopping_is_recorded(self):
        df_daily = _synthetic_daily_argo(days=45)
        short_vendor = df_daily["vendorid"] == 2
        truncated = df_daily[~short_vendor | (df_daily["pickup_date"] < "2024-01-16")]

        res = train_and_evaluate_gru(truncated, seq_len=28, epochs=12, horizon_days=7)

        self.assertEqual(res["model_config"]["seq_len"], 28)
        self.assertEqual(res["training"]["date_gaps_zero_filled"], True)
        self.assertLessEqual(res["training"]["epochs_ran"], 12)
        self.assertIsNotNone(res["training"]["best_val_loss"])
        self.assertNotIn(2, set(int(v) for v in res["forecast_df"]["vendorid"]))

    def test_per_segment_scaling_handles_unbalanced_yellow_vs_green(self):
        rng = np.random.default_rng(7)
        dates = pd.date_range("2024-01-01", periods=65, freq="D")
        rows = []
        for d in dates:
            dow = d.day_of_week
            factor = 0.85 if dow >= 5 else 1.10
            for vid, vname, base_orders in ((1, "Yellow Taxi", 140000), (2, "Green Taxi", 1500)):
                orders = int(base_orders * factor + rng.normal(0, base_orders * 0.02))
                pax = int(orders * 1.35)
                miles = round(orders * 3.1, 2)
                km = round(miles * 1.60934, 2)
                rev = round(orders * 27.0, 2)
                rows.append(
                    {
                        "pickup_date": d.strftime("%Y-%m-%d"),
                        "vendorid": vid,
                        "vendor_name": vname,
                        "trip_orders": orders,
                        "total_passengers": pax,
                        "orders_with_known_passengers": orders,
                        "income_observed_count": orders,
                        "total_distance_miles": miles,
                        "distance_observed_count": orders,
                        "total_km": km,
                        "total_revenue_usd": rev,
                        "avg_revenue_per_trip": 27.0,
                        "avg_km_per_trip": 4.99,
                        "day_of_week": dow,
                        "is_weekend": int(dow >= 5),
                    }
                )
        df_daily = pd.DataFrame(rows)
        res = train_and_evaluate_gru(df_daily, seq_len=28, epochs=15, horizon_days=7)

        self.assertEqual(res["model_config"]["segmentation_mode"], "taxi_type")
        self.assertEqual(res["model_config"]["segment_names"], {"1": "Yellow Taxi", "2": "Green Taxi"})
        self.assertIn("1", res["model_config"]["segment_scalers"])
        self.assertIn("2", res["model_config"]["segment_scalers"])
        self.assertEqual(len(res["per_segment_metrics"]), 2)

        fc_df = res["forecast_df"]
        green_inc = fc_df[
            (fc_df["vendorid"] == 2)
            & (fc_df["metric_name"] == "daily_income_usd")
            & (fc_df["record_type"] == "forecast")
        ]
        self.assertEqual(len(green_inc), 7)
        self.assertEqual(set(green_inc["vendor_name"]), {"Green Taxi"})
        # Per-segment scaling & residual std keep Green (~$40k) from inheriting Yellow's millions-scale bands
        self.assertTrue((green_inc["predicted_value"] > 10000).all())
        self.assertTrue((green_inc["predicted_value"] < 120000).all())
        self.assertTrue((green_inc["upper_bound"] < 200000).all())

        snap = build_analytics_snapshot(
            df_daily=df_daily,
            df_forecast=fc_df,
            df_od=None,
            df_hourly=None,
            eval_result=res,
            registry_state={"production_version": "v1.0", "completed_retraining_count": 1, "versions": []},
            run_id="yg-scale-test",
            data_watermark="2024-03",
        )
        self.assertEqual(snap["segmentation_mode"], "taxi_type")
        self.assertEqual(snap["vendor_summary"][0]["taxi_type"], "yellow")
        self.assertEqual(snap["vendor_summary"][1]["taxi_type"], "green")
        self.assertEqual(len(snap["metrics"]["per_segment"]), 2)

    def test_us_federal_holidays_flag_observed_and_floating_dates(self):
        from ml.forecast_corporate import _is_us_federal_holiday

        dates = pd.Series(
            pd.to_datetime(
                [
                    "2024-01-01",  # New Year's Day
                    "2024-01-15",  # MLK Jr. Day (3rd Mon Jan)
                    "2024-07-04",  # Independence Day
                    "2026-07-03",  # Observed Independence Day (Jul 4 2026 is Sat)
                    "2024-11-28",  # Thanksgiving (4th Thu Nov)
                    "2024-12-25",  # Christmas
                    "2024-03-13",  # Regular workday
                    "2025-08-19",  # Regular workday
                    "2026-04-15",  # Regular workday
                ]
            )
        )
        flags = _is_us_federal_holiday(dates)
        self.assertEqual(flags.tolist(), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def test_champion_competition_and_weights_only_checkpoint_reload(self):
        import json
        import tempfile
        from pathlib import Path
        import torch
        from ml.forecast_corporate import (
            CANDIDATE_MODELS,
            TARGET_NAMES,
            _is_us_federal_holiday,
            predict_with_gru_checkpoint,
        )
        from src.config import REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS

        rng = np.random.default_rng(123)
        dates = pd.date_range("2025-01-01", periods=90, freq="D")
        rows = []
        for vid, vname, scale_factor in [(1, "Yellow Taxi", 1.0), (2, "Green Taxi", 0.12)]:
            for i, dt in enumerate(dates):
                hol = float(_is_us_federal_holiday(pd.Series([dt]))[0])
                wknd = 1.15 if dt.dayofweek in (4, 5) else 1.0
                signal = (1.0 + 0.008 * i) * wknd * (0.85 if hol > 0.5 else 1.0)
                noise = 1.0 + float(rng.normal(0.0, 0.01))
                base = 100000.0 * scale_factor * signal * noise
                rows.append(
                    {
                        "pickup_date": dt.strftime("%Y-%m-%d"),
                        "vendorid": vid,
                        "vendor_name": vname,
                        "total_revenue_usd": round(base, 2),
                        "trip_orders": max(1, int(round(4000 * scale_factor * signal * noise))),
                        "total_passengers": max(1, int(round(5200 * scale_factor * signal * noise))),
                        "total_km": round(11000.0 * scale_factor * signal * noise, 2),
                    }
                )
        df_daily = pd.DataFrame(rows)
        res = train_and_evaluate_gru(df_daily, seq_len=14, epochs=12, horizon_days=7, seed=42)

        self.assertEqual(res["model_config"]["candidate_families"], list(CANDIDATE_MODELS))
        self.assertEqual(res["model_config"]["num_dynamic_features"], 10)
        self.assertTrue(res["training"]["us_holidays_enabled"])
        self.assertEqual(len(res["model_comparison"]), 8)

        for entry in res["model_comparison"]:
            self.assertIn(entry["champion_model"], {"pytorch_gru", "lightgbm", "xgboost", "ridge"})
            for cand_name in CANDIDATE_MODELS:
                self.assertIn(cand_name, entry["models"])
                self.assertTrue(np.isfinite(entry["models"][cand_name]["wape"]))

        self.assertTrue(len(res["model_config"]["ridge_models"]) > 0)
        self.assertTrue(len(res["model_config"]["lightgbm_models"]) > 0)
        self.assertTrue(len(res["model_config"]["xgboost_models"]) > 0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            torch.save(
                {"state_dict": res["model_state_dict"], "model_config": res["model_config"]},
                ckpt,
            )
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertIn("champion_by_segment_target", loaded["model_config"])
            self.assertIn("lightgbm_models", loaded["model_config"])
            self.assertIn("xgboost_models", loaded["model_config"])

            df_fc = predict_with_gru_checkpoint(ckpt, df_daily, res, horizon_days=7)
            self.assertEqual(list(df_fc.columns), REQUIRED_GOLD_CORPORATE_FORECAST_COLUMNS)
            fut = df_fc[df_fc["record_type"] == "forecast"]
            self.assertEqual(len(fut), 2 * len(TARGET_NAMES) * 7)
            self.assertTrue(np.isfinite(fut["predicted_value"]).all())

        snap = build_analytics_snapshot(
            df_daily=df_daily,
            df_forecast=df_fc,
            df_od=None,
            df_hourly=None,
            eval_result=res,
            registry_state={"production_version": "v2.0", "completed_retraining_count": 2, "versions": []},
            run_id="champ-test",
            data_watermark="2025-03",
        )
        json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["model"]["candidate_families"], list(CANDIDATE_MODELS))
        self.assertEqual(len(snap["metrics"]["model_comparison"]), 8)
        self.assertTrue(all(len(v["champion_models"]) == 4 for v in snap["vendor_summary"]))
        self.assertTrue(all(len(t["champion_models"]) == 2 for t in snap["metrics"]["per_target"]))
        yellow_rev = next(
            x for x in res["model_comparison"] if x["vendorid"] == 1 and x["metric_name"] == "daily_income_usd"
        )
        self.assertLess(
            yellow_rev["models"][yellow_rev["champion_model"]]["wape"],
            yellow_rev["models"]["seasonal_naive"]["wape"],
        )


if __name__ == "__main__":
    unittest.main()
