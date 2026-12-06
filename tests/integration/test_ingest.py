import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import SAMPLE_DATA_DIR
from src.ingest import (
    commit_replay_cursor,
    fetch_socrata_csv_batch,
    fetch_taxi_zones,
    ingest_tlc_year_parquet,
    load_replay_cursor,
    resolve_replay_window,
    validate_bronze_gate,
)


class TestIngest(unittest.TestCase):
    def test_fetch_socrata_csv_batch_preserves_raw_payload_without_cleaning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir)
            meta = fetch_socrata_csv_batch(
                batch_number=1,
                limit=25000,
                use_fixture=True,
                run_id="r-raw-1",
                raw_root=raw_root,
            )
            sample_bytes = (SAMPLE_DATA_DIR / "sample_trips.csv").read_bytes()
            landed = Path(meta["local_path"])
            self.assertEqual(landed.read_bytes(), sample_bytes)
            self.assertIn("socrata_csv", str(landed))
            self.assertFalse((raw_root / "population_aggregates").exists())

    def test_fetch_taxi_zones_fixture(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df_zones, path = fetch_taxi_zones(use_fixture=True, raw_root=Path(tmpdir))
            self.assertFalse(df_zones.empty)
            self.assertIn("locationid", df_zones.columns)
            self.assertTrue(path.exists())

    def test_tlc_year_parquet_keeps_bronze_raw_and_enforces_volume_gate(self):
        sample_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_trips.csv")
        # Duplicate sample rows so we can test raw Parquet landing + metadata row counting
        big_df = pd.concat([sample_df] * 5, ignore_index=True)

        def fake_download(_url: str, dest_path: Path):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(big_df, preserve_index=False), dest_path)

        zones_bytes = (SAMPLE_DATA_DIR / "sample_zones.json").read_bytes()
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = json.loads(zones_bytes.decode("utf-8"))

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "src.ingest._download_binary_file", side_effect=fake_download
        ), patch("src.ingest.requests.get", return_value=mock_resp):
            res = ingest_tlc_year_parquet(
                year=2024,
                months=[1],
                raw_root=Path(tmpdir),
                run_id="tlc-r1",
                min_bronze_source_rows=10,
            )
            manifest = res["manifest"]
            self.assertEqual(manifest["bronze_source_rows"], len(big_df))
            self.assertTrue(manifest["bronze_quality_gate"]["gate_passed"])
            self.assertFalse((Path(tmpdir) / "population_aggregates").exists())

            # Bronze Volume Gate must fail when below threshold
            with self.assertRaises(RuntimeError):
                validate_bronze_gate(bronze_source_rows=50000, min_bronze_source_rows=100000)

    def test_historical_replay_cursor_non_commit_and_advance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cursor_path = Path(tmpdir) / "historical_replay_cursor.json"
            c0 = load_replay_cursor(cursor_path, default_year=2024, initial_end_month=8)
            w0 = resolve_replay_window(c0)
            self.assertEqual(w0["target_watermark"], "2024-08")
            self.assertEqual(w0["months"], list(range(1, 9)))
            # Before commit, re-reading cursor must still yield 2024-08 (fail-safe on pipeline failure)
            self.assertEqual(resolve_replay_window(load_replay_cursor(cursor_path))["target_watermark"], "2024-08")

            c1 = commit_replay_cursor(cursor_path, c0, run_id="run-aug", target_end_month=w0["target_end_month"])
            self.assertEqual(c1["last_committed_watermark"], "2024-08")

            w1 = resolve_replay_window(load_replay_cursor(cursor_path))
            self.assertEqual(w1["target_watermark"], "2024-09")
            self.assertEqual(w1["months"], list(range(1, 10)))


if __name__ == "__main__":
    unittest.main()
