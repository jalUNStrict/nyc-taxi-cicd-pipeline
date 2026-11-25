import unittest
from src.ingest import fetch_taxi_trips, fetch_taxi_zones


class TestIngest(unittest.TestCase):
    def test_fetch_taxi_trips_fixture(self):
        df, meta = fetch_taxi_trips(batch_number=1, limit=10, use_fixture=True)
        self.assertFalse(df.empty)
        self.assertIn("vendorid", df.columns)
        self.assertEqual(meta["source"], "fixture")

    def test_fetch_taxi_zones_fixture(self):
        df_zones, path = fetch_taxi_zones(use_fixture=True)
        self.assertFalse(df_zones.empty)
        self.assertIn("locationid", df_zones.columns)
        self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
