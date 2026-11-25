import unittest
from pathlib import Path
from src.pipeline import run_pipeline


class TestPipelineIntegration(unittest.TestCase):
    def test_full_pipeline_fixture(self):
        summary = run_pipeline(mode="fixture", batch_number=1, upload_azure=False)

        self.assertEqual(summary["mode"], "fixture")
        self.assertGreater(summary["valid_records_processed"], 0)
        self.assertIn("storage_metrics", summary)

        # Check that output files exist
        parquet_file = Path(summary["storage_metrics"]["parquet_path"])
        verified_csv = Path(summary["processed_output_csv"])

        self.assertTrue(parquet_file.exists(), f"Parquet not found: {parquet_file}")
        self.assertTrue(verified_csv.exists(), f"Verified CSV not found: {verified_csv}")


if __name__ == "__main__":
    unittest.main()
