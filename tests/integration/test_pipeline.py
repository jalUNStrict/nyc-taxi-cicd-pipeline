import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pyarrow.orc as orc
import pyarrow.parquet as pq

from src.config import (
    POST_TRIP_LEAKAGE_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
    SAMPLE_DATA_DIR,
)
from src.pipeline import _parse_months, main, run_pipeline


class TestPipelineIntegration(unittest.TestCase):
    def test_full_pipeline_fixture(self):
        summary = run_pipeline(mode="fixture", batch_number=1, upload_azure=False)

        self.assertEqual(summary["mode"], "fixture")
        self.assertGreater(summary["valid_records_processed"], 0)
        self.assertIn("storage_metrics", summary)

        # Check that output files exist
        parquet_file = Path(summary["storage_metrics"]["parquet_path"])
        orc_file = Path(summary["storage_metrics"]["orc_path"])
        verified_csv = Path(summary["processed_output_csv"])

        self.assertTrue(parquet_file.exists(), f"Parquet not found: {parquet_file}")
        self.assertTrue(orc_file.exists(), f"ORC not found: {orc_file}")
        self.assertTrue(verified_csv.exists(), f"Verified CSV not found: {verified_csv}")

        # Verify Parquet & ORC physical columns stay synced with Silver schema contract
        parquet_cols = set(pq.read_schema(parquet_file).names)
        orc_cols = set(orc.ORCFile(orc_file).schema.names)
        for required_col in REQUIRED_SILVER_COLUMNS:
            self.assertIn(required_col, parquet_cols)
            self.assertIn(required_col, orc_cols)
        self.assertNotIn("fare_deviation", parquet_cols)
        self.assertTrue(set(POST_TRIP_LEAKAGE_COLUMNS).issuperset({"total_amount", "tip_amount", "tolls_amount"}))

    def test_live_pipeline_upload_bronze_only_without_processed_overlap(self):
        sample_csv = (SAMPLE_DATA_DIR / "sample_trips.csv").read_text(encoding="utf-8")
        sample_zones = json.loads((SAMPLE_DATA_DIR / "sample_zones.json").read_text(encoding="utf-8"))

        def fake_requests_get(url, timeout=90, **kwargs):
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            if "8meu-9t5y.json" in url:
                resp.json.return_value = sample_zones
            else:
                resp.text = sample_csv
            return resp

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            raw_dir.mkdir()
            proc_dir.mkdir()

            with patch("src.ingest.RAW_DATA_DIR", raw_dir), patch(
                "src.transform.PROCESSED_DATA_DIR", proc_dir
            ), patch("src.pipeline.PROCESSED_DATA_DIR", proc_dir), patch(
                "src.ingest.requests.get", side_effect=fake_requests_get
            ), patch("src.pipeline.upload_file_to_blob", return_value=True) as mock_upload_file:
                summary = run_pipeline(mode="live", batch_number=2, limit=10, upload_azure=True)

        self.assertIsNone(summary["processed_output_csv"])
        file_dests = [call.args[1] for call in mock_upload_file.call_args_list]

        self.assertIn("raw/trips/batch=02/trips_raw.csv", file_dests)
        self.assertIn("raw/trips/batch=02/run_metadata.json", file_dests)
        self.assertIn("raw/zones/zones_raw.json", file_dests)
        # Tidak boleh ada duplikasi pseudo-Silver processed/ di Azure (Silver dikelola sekuensial oleh src.medallion)
        self.assertFalse(any(d.startswith("processed/") for d in file_dests))
        self.assertFalse(any("trips_fixture_verified.csv" in d for d in file_dests))
        self.assertTrue(summary["azure_upload_status"]["bronze_uploaded"])

    def test_main_exits_nonzero_when_azure_upload_incomplete(self):
        failed_summary = {
            "azure_upload_status": {
                "bronze_uploaded": False,
            }
        }
        with patch("src.pipeline.run_pipeline", return_value=failed_summary), patch.object(
            sys, "argv", ["src.pipeline", "live", "--batch", "1", "--upload-azure"]
        ):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 1)

    def test_parse_months_ranges_and_mode_flag_alias(self):
        self.assertEqual(_parse_months("1..12"), list(range(1, 13)))
        self.assertEqual(_parse_months("1-3, 10, 12"), [1, 2, 3, 10, 12])
        self.assertIsNone(_parse_months(""))
        with self.assertRaises(ValueError):
            _parse_months("0..13")

        with patch("src.pipeline.run_year_parquet_pipeline") as mock_year, patch.object(
            sys, "argv", ["src.pipeline", "--mode", "year_parquet", "--year", "2024"]
        ):
            mock_year.return_value = {"mode": "year_parquet", "azure_upload_status": {"bronze_uploaded": False}}
            main()
            mock_year.assert_called_once()
            self.assertEqual(mock_year.call_args.kwargs["months"], list(range(1, 13)))


if __name__ == "__main__":
    unittest.main()
