from __future__ import annotations

import ast
import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.config import (
    BASE_DIR,
    MULTI_YEAR_BASELINE_END,
    MULTI_YEAR_DEFAULT_START,
    MULTI_YEAR_REPLAY_END,
    REPLAY_CURSOR_BLOB,
    SAMPLE_DATA_DIR,
)
from src.ingest import (
    _format_ym,
    _parse_ym,
    commit_replay_cursor,
    ingest_tlc_range_parquet,
    iter_year_months,
    load_multiyear_replay_cursor,
    next_year_month,
    resolve_replay_window,
    validate_bronze_gate,
)
from src.validate import prepare_silver_trips


def _make_sample_parquet_bytes(
    year: int,
    month: int,
    rows_per_month: int = 3,
    taxi_type: str = "yellow",
) -> bytes:
    base_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_trips.csv").head(rows_per_month).copy()
    pickup_dates = [f"{year:04d}-{month:02d}-{day + 1:02d} 09:00:00" for day in range(len(base_df))]
    dropoff_dates = [f"{year:04d}-{month:02d}-{day + 1:02d} 09:15:00" for day in range(len(base_df))]
    if taxi_type == "green":
        base_df = base_df.rename(
            columns={
                "tpep_pickup_datetime": "lpep_pickup_datetime",
                "tpep_dropoff_datetime": "lpep_dropoff_datetime",
            }
        ).drop(columns=["airport_fee"])
        base_df["lpep_pickup_datetime"] = pickup_dates
        base_df["lpep_dropoff_datetime"] = dropoff_dates
    else:
        base_df["tpep_pickup_datetime"] = pickup_dates
        base_df["tpep_dropoff_datetime"] = dropoff_dates
    buf = BytesIO()
    pq.write_table(pa.Table.from_pandas(base_df, preserve_index=False), buf)
    return buf.getvalue()


def _load_pyspark_helper_namespace() -> dict:
    script_path = BASE_DIR / "synapse" / "pyspark_silver_gold.py"
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    wanted = {"_parse_years_spec", "_resolve_silver_year_filter_and_glob"}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    module_ast = ast.Module(body=selected, type_ignores=[])
    ns: dict = {}
    exec(compile(module_ast, filename=str(script_path), mode="exec"), ns)
    return ns


class _MockStreamingResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 1024 * 1024):
        for idx in range(0, len(self.content), chunk_size):
            yield self.content[idx:idx + chunk_size]

    def json(self):
        return json.loads(self.content.decode("utf-8"))


class TestMultiYearConfigAndHelpers(unittest.TestCase):
    def test_multiyear_constants_and_year_month_helpers(self):
        self.assertEqual(MULTI_YEAR_DEFAULT_START, "2022-01")
        self.assertEqual(MULTI_YEAR_BASELINE_END, "2025-12")
        self.assertEqual(MULTI_YEAR_REPLAY_END, "2026-10")
        self.assertEqual(REPLAY_CURSOR_BLOB, "raw/cursors/historical_replay_cursor.json")

        baseline = iter_year_months("2022-01", "2025-12")
        self.assertEqual(len(baseline), 48)
        self.assertEqual(baseline[0], (2022, 1))
        self.assertEqual(baseline[-1], (2025, 12))

        reserved = iter_year_months("2026-01", "2026-10")
        self.assertEqual(len(reserved), 10)
        self.assertEqual(next_year_month("2025-12"), "2026-01")
        self.assertEqual(next_year_month("2026-10"), "2026-11")
        self.assertEqual(_format_ym(*_parse_ym("2024-07")), "2024-07")

        with self.assertRaises(ValueError):
            _parse_ym("2024/01")
        with self.assertRaises(ValueError):
            iter_year_months("2025-05", "2025-04")


class TestMultiYearBronzeIngestAndGate(unittest.TestCase):
    def test_ingest_tlc_range_parquet_lands_multiyear_and_reuses_existing(self):
        import tempfile

        zones_bytes = (SAMPLE_DATA_DIR / "sample_zones.json").read_bytes()
        downloaded_urls: list[str] = []

        def fake_get(url: str, **kwargs):
            downloaded_urls.append(url)
            if url.endswith(".parquet"):
                fname = url.rsplit("/", 1)[-1]
                t_type = "green" if fname.startswith("green_tripdata_") else "yellow"
                tail = url.rsplit("_", 1)[-1].replace(".parquet", "")
                y, m = _parse_ym(tail)
                return _MockStreamingResponse(_make_sample_parquet_bytes(y, m, rows_per_month=3, taxi_type=t_type))
            return _MockStreamingResponse(zones_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp) / "raw"
            with patch("src.ingest.requests.get", side_effect=fake_get):
                res = ingest_tlc_range_parquet(
                    start_ym="2022-12",
                    end_ym="2023-02",
                    taxi_types=("yellow", "green"),
                    raw_root=raw_root,
                    run_id="test-range-01",
                    min_bronze_source_rows=18,
                    skip_existing=True,
                )

            manifest = res["manifest"]
            self.assertEqual(manifest["years"], [2022, 2023])
            self.assertEqual(manifest["taxi_types"], ["yellow", "green"])
            self.assertEqual(manifest["start_watermark"], "2022-12")
            self.assertEqual(manifest["source_watermark"], "2023-02")
            self.assertEqual(manifest["partitions"], ["2022-12", "2023-01", "2023-02"])
            self.assertEqual(manifest["bronze_source_rows"], 18)
            self.assertTrue(manifest["bronze_quality_gate"]["gate_passed"])
            for y, m in [(2022, 12), (2023, 1), (2023, 2)]:
                y_pq = (
                    raw_root / "tlc_trips" / f"year={y}" / f"month={m:02d}" / f"yellow_tripdata_{y}-{m:02d}.parquet"
                )
                g_pq = (
                    raw_root
                    / "tlc_green_trips"
                    / f"year={y}"
                    / f"month={m:02d}"
                    / f"green_tripdata_{y}-{m:02d}.parquet"
                )
                self.assertTrue(y_pq.exists(), f"Missing Yellow Bronze partition {y_pq}")
                self.assertTrue(g_pq.exists(), f"Missing Green Bronze partition {g_pq}")

            # Second pass with skip_existing=True should NOT re-download any .parquet files
            downloaded_urls.clear()

            def fake_get_zones_only(url: str, **kwargs):
                if url.endswith(".parquet"):
                    raise AssertionError(f"Should reuse existing Bronze file instead of downloading {url}")
                return _MockStreamingResponse(zones_bytes)

            with patch("src.ingest.requests.get", side_effect=fake_get_zones_only):
                reused = ingest_tlc_range_parquet(
                    start_ym="2022-12",
                    end_ym="2023-02",
                    taxi_types=("yellow", "green"),
                    raw_root=raw_root,
                    run_id="test-range-02",
                    min_bronze_source_rows=18,
                    skip_existing=True,
                )

            self.assertTrue(all(f["reused_existing"] is True for f in reused["manifest"]["tlc_files"]))

    def test_validate_bronze_gate_rejects_missing_partition(self):
        with self.assertRaises(RuntimeError) as ctx:
            validate_bronze_gate(
                bronze_source_rows=500,
                min_bronze_source_rows=100,
                expected_partitions=["2022-01", "2022-02"],
                landed_partitions=["2022-01"],
            )
        self.assertIn("2022-02", str(ctx.exception))


class TestMultiYearReplayCursorAndSchedule(unittest.TestCase):
    def test_multiyear_cursor_reserves_10_retrain_months_and_advances_monthly(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cursor_path = Path(tmp) / "cursors" / "historical_replay_cursor.json"
            cursor = load_multiyear_replay_cursor(
                cursor_path=cursor_path,
                start_watermark="2022-01",
                initial_end_watermark="2025-12",
                max_watermark="2026-10",
                allow_live_advance=True,
            )

            win0 = resolve_replay_window(cursor, probe_month_fn=lambda _y, _m: False)
            self.assertEqual(win0["action"], "initial_baseline")
            self.assertEqual(win0["target_watermark"], "2025-12")
            self.assertEqual(win0["years"], [2022, 2023, 2024, 2025])
            self.assertEqual(len(win0["year_months"]), 48)
            self.assertEqual(win0["reserved_retrain_months_remaining"], 10)
            self.assertIsNone(win0["incremental_year_month"])
            self.assertTrue(win0["has_new_data"])

            cur = commit_replay_cursor(cursor_path, cursor, run_id="r-init", target_watermark="2025-12")
            self.assertEqual(cur["last_committed_watermark"], "2025-12")

            # Advance across all 10 reserved months 2026-01 .. 2026-10
            for idx in range(1, 11):
                loaded = load_multiyear_replay_cursor(cursor_path)
                win = resolve_replay_window(loaded, probe_month_fn=lambda _y, _m: False)
                expected_wm = f"2026-{idx:02d}"
                self.assertEqual(win["action"], "replay_retrain_step")
                self.assertEqual(win["target_watermark"], expected_wm)
                self.assertEqual(win["incremental_year_month"], (2026, idx))
                self.assertEqual(win["reserved_retrain_months_remaining"], 10 - idx)
                commit_replay_cursor(cursor_path, loaded, run_id=f"r-{idx}", target_watermark=expected_wm)

            # Beyond 2026-10: probe live CDN 2026-11
            loaded_max = load_multiyear_replay_cursor(cursor_path)
            win_none = resolve_replay_window(loaded_max, probe_month_fn=lambda _y, _m: False)
            self.assertEqual(win_none["action"], "no_new_data")
            self.assertFalse(win_none["has_new_data"])
            self.assertTrue(win_none["should_skip"])
            self.assertTrue(win_none["is_exhausted"])

            probed_targets: list[tuple[int, int]] = []

            def _probe_2026_11(y: int, m: int) -> bool:
                probed_targets.append((y, m))
                return (y, m) == (2026, 11)

            win_live = resolve_replay_window(loaded_max, probe_month_fn=_probe_2026_11)
            self.assertEqual(probed_targets, [(2026, 11)])
            self.assertEqual(win_live["action"], "live_monthly_update")
            self.assertEqual(win_live["target_watermark"], "2026-11")
            self.assertEqual(win_live["incremental_year_month"], (2026, 11))
            self.assertTrue(win_live["has_new_data"])


class TestValidateAndSynapseMultiYearHelpers(unittest.TestCase):
    def test_prepare_silver_trips_valid_years_and_vendor_filter(self):
        sample = pd.read_csv(SAMPLE_DATA_DIR / "sample_trips.csv").head(4).copy()
        sample["vendorid"] = [1, 2, 1, 6]
        sample["tpep_pickup_datetime"] = [
            "2019-06-01 10:00:00",
            "2022-03-15 10:00:00",
            "2025-11-20 10:00:00",
            "2025-11-21 10:00:00",
        ]
        sample["tpep_dropoff_datetime"] = [
            "2019-06-01 10:15:00",
            "2022-03-15 10:15:00",
            "2025-11-20 10:15:00",
            "2025-11-21 10:15:00",
        ]
        df_clean, report = prepare_silver_trips(
            sample,
            run_id="multiyear-val",
            valid_years=[2022, 2025],
        )
        kept_years = sorted(pd.to_datetime(df_clean["tpep_pickup_datetime"]).dt.year.unique().tolist())
        self.assertEqual(kept_years, [2022, 2025])
        self.assertEqual(report["quarantined_out_of_period"], 1)
        self.assertEqual(report["quarantined_unsupported_vendor"], 1)
        self.assertEqual(report["unknown_vendor_count"], 0)
        self.assertTrue(df_clean["vendorid"].isin([1, 2]).all())
        self.assertTrue(df_clean["source_record_key"].is_unique)

    def test_pyspark_resolve_silver_year_filter_and_glob_single_and_multiyear(self):
        ns = _load_pyspark_helper_namespace()
        resolve_fn = ns["_resolve_silver_year_filter_and_glob"]

        single_glob, single_y, single_years = resolve_fn("abfss://c@a/raw", 2024, years="")
        self.assertEqual(single_glob, "abfss://c@a/raw/tlc_trips/year=2024/month=*/yellow_tripdata_*.parquet")
        self.assertEqual(single_y, 2024)
        self.assertIsNone(single_years)

        multi_glob, multi_y, multi_years = resolve_fn("abfss://c@a/raw", 2022, years="2022..2025")
        self.assertEqual(multi_glob, "abfss://c@a/raw/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet")
        self.assertIsNone(multi_y)
        self.assertEqual(multi_years, [2022, 2023, 2024, 2025])

        span_glob, span_y, span_years = resolve_fn(
            "abfss://c@a/raw",
            2022,
            years="",
            period_start="2022-01-01",
            period_end="2025-12-31",
        )
        self.assertEqual(span_glob, "abfss://c@a/raw/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet")
        self.assertIsNone(span_y)
        self.assertEqual(span_years, [2022, 2023, 2024, 2025])


class TestMonthlySchedulerContracts(unittest.TestCase):
    def test_adf_trigger_monthly_schedule_and_stopped_state(self):
        trig = json.loads((BASE_DIR / "adf" / "trigger" / "trigger_adf.json").read_text(encoding="utf-8"))
        props = trig["properties"]
        self.assertEqual(props["runtimeState"], "Stopped")
        self.assertEqual(props["type"], "ScheduleTrigger")

        rec = props["typeProperties"]["recurrence"]
        self.assertEqual(rec["frequency"], "Month")
        self.assertEqual(rec["interval"], 1)
        self.assertEqual(rec["schedule"]["monthDays"], [5])

        params = props["pipelines"][0]["parameters"]
        self.assertEqual(params["year"], 2022)
        self.assertEqual(params["data_mode"], "historical_replay")
        self.assertEqual(params["period_start"], "2022-01-01")
        self.assertEqual(params["period_end"], "2026-10-31")
        self.assertTrue(params["incremental_bronze_only"])

    def test_github_monthly_workflow_yaml_and_pinned_actions(self):
        wf_path = BASE_DIR / ".github" / "workflows" / "monthly-ingest-retrain.yml"
        self.assertTrue(wf_path.exists())
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

        triggers = wf.get("on") or wf.get(True)
        # Single scheduler lives exclusively in Azure Data Factory (trigger_adf); GitHub stays manual-only
        self.assertNotIn("schedule", triggers)

        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        for key in ("mode", "start_ym", "initial_end_ym", "max_watermark", "incremental_only", "taxi_types"):
            self.assertIn(key, dispatch_inputs)
        self.assertIn("upload_azure", dispatch_inputs)
        self.assertIn("trigger_retrain", dispatch_inputs)

        steps = wf["jobs"]["ingest_and_retrain"]["steps"]
        uses_vals = [s["uses"].split()[0] for s in steps if "uses" in s]
        self.assertIn("actions/checkout@11d5960a326750d5838078e36cf38b85af677262", uses_vals)
        self.assertIn("actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065", uses_vals)
        self.assertIn("azure/login@a641126d1b8aa4d1fa005f4f92df94a3a4c4c906", uses_vals)

        # Ensure all GitHub workflows remain schedule-free so ADF trigger_adf owns production schedule
        for restricted in ("ci.yml", "deploy.yml", "monthly-ingest-retrain.yml"):
            text = (BASE_DIR / ".github" / "workflows" / restricted).read_text(encoding="utf-8")
            self.assertNotIn("\n  schedule:", text)

    def test_azure_function_taxi_type_filter(self):
        import types
        from tests.unit.test_hardening_matrix import _install_azure_functions_stub

        _install_azure_functions_stub()
        import azure_function.function_app as fa

        fake_snapshot = {
            "generated_at_utc": "2026-12-08T00:00:00Z",
            "run_id": "test-taxi-filter",
            "segmentation_mode": "taxi_type",
            "vendor_summary": [
                {"vendorid": 1, "vendor_name": "Yellow Taxi", "taxi_type": "yellow"},
                {"vendorid": 2, "vendor_name": "Green Taxi", "taxi_type": "green"},
            ],
            "forecasts": [
                {"forecast_date": "2026-11-01", "vendorid": 1, "vendor_name": "Yellow Taxi", "daily_income_usd": 100},
                {"forecast_date": "2026-11-01", "vendorid": 2, "vendor_name": "Green Taxi", "daily_income_usd": 20},
            ],
            "forecast_series": [
                {"forecast_date": "2026-11-01", "vendorid": 1, "metric_name": "daily_income_usd"},
                {"forecast_date": "2026-11-01", "vendorid": 2, "metric_name": "daily_income_usd"},
            ],
        }
        with patch.object(fa, "_load_published_snapshot", return_value={"snapshot": fake_snapshot}):
            req_green = types.SimpleNamespace(method="GET", params={"taxi_type": "green"})
            resp_green = fa.get_forecast(req_green)
            self.assertEqual(resp_green.status_code, 200)
            body_green = json.loads(resp_green.get_body().decode("utf-8"))
            self.assertEqual(len(body_green["forecasts"]), 1)
            self.assertEqual(body_green["forecasts"][0]["vendor_name"], "Green Taxi")

            req_bad = types.SimpleNamespace(method="GET", params={"taxi_type": "fhv"})
            resp_bad = fa.get_forecast(req_bad)
            self.assertEqual(resp_bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
