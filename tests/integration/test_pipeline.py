import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.orc as orc
import pyarrow.parquet as pq

from src.config import REQUIRED_SILVER_COLUMNS
from src.medallion import run_medallion
from src.pipeline import _parse_months, run_fixture_bronze
from src.query_benchmark import benchmark_parquet_vs_orc


class TestPipelineIntegration(unittest.TestCase):
    def test_fixture_bronze_to_silver_to_gold_sequential_parity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_dir = root / "raw"
            silver_dir = root / "silver"
            gold_dir = root / "gold"

            with patch("src.pipeline.PROCESSED_DATA_DIR", root / "processed"):
                bronze_res = run_fixture_bronze(raw_root=raw_dir, run_id="seq-1")
            self.assertTrue(bronze_res["manifest"]["bronze_quality_gate"]["gate_passed"])

            res = run_medallion(
                raw_dir=raw_dir,
                silver_root=silver_dir,
                gold_out_root=gold_dir,
                run_id="seq-1",
                min_silver_valid_rows=1,
                write_delta=False,
            )
            self.assertEqual(res["silver"]["silver_status"], "Succeeded")
            self.assertEqual(res["silver"]["parquet_row_count"], res["silver"]["orc_row_count"])
            self.assertEqual(res["gold"]["gold_status"], "Succeeded")
            self.assertTrue(res["gold"]["reconciliation"]["reconciled"])

            pq_file = silver_dir / "parquet" / "trips_enriched" / "trips_enriched.parquet"
            orc_file = silver_dir / "orc" / "trips_enriched" / "trips_enriched.orc"
            self.assertEqual(set(pq.read_schema(pq_file).names), set(REQUIRED_SILVER_COLUMNS))
            self.assertEqual(set(orc.ORCFile(orc_file).schema.names), set(REQUIRED_SILVER_COLUMNS))

            bench = benchmark_parquet_vs_orc(silver_root=silver_dir, min_distance=0.5)
            self.assertGreater(bench["rows_matched"], 0)

    def test_parse_months(self):
        self.assertEqual(_parse_months("1..8"), list(range(1, 9)))
        self.assertEqual(_parse_months("1-3, 10, 12"), [1, 2, 3, 10, 12])
        self.assertIsNone(_parse_months(""))
        with self.assertRaises(ValueError):
            _parse_months("0..13")


if __name__ == "__main__":
    unittest.main()
