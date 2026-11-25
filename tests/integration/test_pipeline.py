import unittest
from pathlib import Path
from src.config import PROCESSED_DATA_DIR
from src.pipeline import run_pipeline


class TestPipelineIntegration(unittest.TestCase):
    def test_full_pipeline_fixture(self):
        summary = run_pipeline(mode="fixture", batch_number=1, retrain_cycles=4, upload_azure=False)

        self.assertEqual(summary["mode"], "fixture")
        self.assertGreater(summary["valid_rows"], 0)
        self.assertIn("storage_benchmark", summary)

        # Check that output files exist
        parquet_file = Path(summary["storage_benchmark"]["parquet_path"])
        orc_file = Path(summary["storage_benchmark"]["orc_path"])
        verified_csv = Path(summary["verified_fixture_path"])

        self.assertTrue(parquet_file.exists(), f"Parquet not found: {parquet_file}")
        self.assertTrue(orc_file.exists(), f"ORC not found: {orc_file}")
        self.assertTrue(verified_csv.exists(), f"Verified CSV not found: {verified_csv}")


if __name__ == "__main__":
    unittest.main()
