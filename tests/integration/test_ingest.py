import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import SAMPLE_DATA_DIR
from src.ingest import fetch_taxi_trips, fetch_taxi_zones


class TestIngest(unittest.TestCase):
    def test_fetch_taxi_trips_fixture(self):
        df, meta = fetch_taxi_trips(batch_number=1, limit=10, use_fixture=True)
        self.assertFalse(df.empty)
        self.assertIn("vendorid", df.columns)
        self.assertEqual(meta["source"], "fixture")
        self.assertTrue(Path(meta["metadata_path"]).exists())

    def test_fetch_taxi_zones_fixture(self):
        df_zones, path = fetch_taxi_zones(use_fixture=True)
        self.assertFalse(df_zones.empty)
        self.assertIn("locationid", df_zones.columns)
        self.assertTrue(path.exists())

    def test_fetch_taxi_trips_live_pagination_and_order(self):
        sample_csv = (SAMPLE_DATA_DIR / "sample_trips.csv").read_text(encoding="utf-8")
        mock_response = MagicMock()
        mock_response.text = sample_csv
        mock_response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "src.ingest.RAW_DATA_DIR", Path(tmpdir)
        ), patch("src.ingest.requests.get", return_value=mock_response) as mock_get:
            df, meta = fetch_taxi_trips(
                batch_number=3,
                limit=25000,
                use_fixture=False,
                run_id="20261130T000000Z",
            )
            self.assertTrue(Path(meta["metadata_path"]).exists())

        self.assertFalse(df.empty)
        called_url = mock_get.call_args[0][0]
        self.assertIn("$limit=25000", called_url)
        self.assertIn("$offset=50000", called_url)
        self.assertIn("$order=:id", called_url)
        self.assertEqual(meta["offset"], 50000)
        self.assertEqual(meta["order_by"], ":id")
        self.assertEqual(meta["run_id"], "20261130T000000Z")
        self.assertIn("batch=03", meta["local_path"])

    def test_fetch_taxi_trips_invalid_batch_or_limit(self):
        with self.assertRaises(ValueError):
            fetch_taxi_trips(batch_number=0, use_fixture=True)
        with self.assertRaises(ValueError):
            fetch_taxi_trips(batch_number=1, limit=0, use_fixture=True)


if __name__ == "__main__":
    unittest.main()
