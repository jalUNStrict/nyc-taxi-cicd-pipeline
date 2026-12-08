import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import (
    REQUIRED_GOLD_DAILY_ARGO_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
)
from src.medallion import build_gold_stage, build_silver_stage
from src.transform import enrich_trips, process_zones_lookup
from src.validate import (
    DataContractError,
    prepare_silver_trips,
    validate_bronze_schema,
    validate_gold_daily_argo_contract,
    validate_silver_contract,
    validate_silver_readback_gate,
)


def _sample_row(**overrides) -> dict:
    row = {
        "vendorid": 1,
        "tpep_pickup_datetime": "2024-05-10T09:00:00",
        "tpep_dropoff_datetime": "2024-05-10T09:15:00",
        "passenger_count": 2,
        "trip_distance": 3.5,
        "ratecodeid": 1,
        "store_and_fwd_flag": "N",
        "pulocationid": 230,
        "dolocationid": 234,
        "payment_type": 1,
        "fare_amount": 15.0,
        "extra": 1.0,
        "mta_tax": 0.5,
        "tip_amount": 3.0,
        "tolls_amount": 0.0,
        "improvement_surcharge": 1.0,
        "total_amount": 20.5,
        "congestion_surcharge": 2.5,
        "airport_fee": 0.0,
    }
    row.update(overrides)
    return row


class TestValidate(unittest.TestCase):
    def test_validate_bronze_schema_strict(self):
        df_ok = pd.DataFrame([_sample_row()])
        norm = validate_bronze_schema(df_ok)
        self.assertEqual(list(norm.columns), REQUIRED_RAW_TRIP_COLUMNS)

        df_missing = df_ok.drop(columns=["airport_fee"])
        with self.assertRaises(DataContractError):
            validate_bronze_schema(df_missing)

    def test_metric_specific_flags_preserve_valid_orders_and_drop_unsupported_vendors(self):
        rows = [
            _sample_row(),  # fully valid (vendorid=1)
            _sample_row(passenger_count=None),  # unknown pax with supported vendor -> STILL valid order
            _sample_row(vendorid=None),  # unknown vendor -> dropped in Silver
            _sample_row(vendorid=6),  # unsupported minority vendor -> dropped in Silver
            _sample_row(trip_distance=-1.0),  # invalid distance -> STILL valid order & revenue
            _sample_row(tpep_dropoff_datetime=None, total_amount=-5.0),  # missing dropoff & refund -> flagged
            _sample_row(tpep_pickup_datetime="not-a-date"),  # unparseable pickup -> quarantined
            _sample_row(tpep_pickup_datetime="2023-12-31T23:50:00"),  # out of 2024 -> quarantined
        ]
        cleaned, report = prepare_silver_trips(pd.DataFrame(rows), run_id="r1", valid_year=2024)

        self.assertEqual(len(cleaned), 4)
        self.assertEqual(report["quarantined_parse_error"], 1)
        self.assertEqual(report["quarantined_out_of_period"], 1)
        self.assertEqual(report["quarantined_unsupported_vendor"], 2)
        self.assertEqual(report["revenue_observed_count"], 4)
        self.assertEqual(report["nonpositive_amount_count"], 1)
        self.assertEqual(report["passenger_observed_count"], 3)
        self.assertEqual(report["distance_observed_count"], 3)
        self.assertEqual(report["duration_observed_count"], 3)
        self.assertEqual(report["unknown_vendor_count"], 0)
        self.assertTrue(cleaned["vendorid"].isin([1, 2]).all())

    def test_deterministic_record_key_preserves_identical_rows(self):
        r = _sample_row()
        df1, _ = prepare_silver_trips(pd.DataFrame([r, r]), run_id="r1", source_file="fileA.parquet")
        df2, _ = prepare_silver_trips(pd.DataFrame([r, r]), run_id="r1", source_file="fileA.parquet")

        self.assertEqual(len(df1), 2)
        self.assertEqual(df1["source_record_key"].nunique(), 2)
        self.assertEqual(list(df1["source_record_key"]), list(df2["source_record_key"]))
        self.assertTrue(df1.iloc[0]["source_record_key"].endswith("_0"))
        self.assertTrue(df1.iloc[1]["source_record_key"].endswith("_1"))

    def test_business_timezone_america_new_york(self):
        # 2024-05-10 03:30 UTC == 2024-05-09 23:30 EDT (America/New_York)
        row = _sample_row(
            tpep_pickup_datetime="2024-05-10T03:30:00Z",
            tpep_dropoff_datetime="2024-05-10T03:45:00Z",
        )
        cleaned, _ = prepare_silver_trips(pd.DataFrame([row]), run_id="tz-test")
        zones = process_zones_lookup(
            pd.DataFrame([{"locationid": 230, "zone": "Times Sq", "borough": "Manhattan", "the_geom": None}])
        )
        enriched = enrich_trips(cleaned, zones)
        self.assertEqual(enriched.iloc[0]["pickup_date"], "2024-05-09")
        self.assertEqual(int(enriched.iloc[0]["pickup_hour"]), 23)

    def test_silver_readback_gate_and_gold_dependency_barrier(self):
        zones = process_zones_lookup(
            pd.DataFrame([{"locationid": 230, "zone": "Times Sq", "borough": "Manhattan", "the_geom": None}])
        )
        cleaned, _ = prepare_silver_trips(pd.DataFrame([_sample_row()]), run_id="gate-1")
        enriched = enrich_trips(cleaned, zones)[REQUIRED_SILVER_COLUMNS]
        validate_silver_contract(enriched)

        with self.assertRaises(DataContractError):
            validate_silver_readback_gate(enriched, enriched.iloc[0:0], min_distinct_trips=1)
        with self.assertRaises(DataContractError):
            validate_silver_readback_gate(enriched, enriched, min_distinct_trips=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            silver_root = root / "silver"
            gold_root = root / "gold"
            with self.assertRaises(FileNotFoundError):
                build_gold_stage(silver_root=silver_root, gold_out_root=gold_root, expected_run_id="gate-1")

            raw_zones = pd.DataFrame(
                [{"locationid": 230, "zone": "Times Sq", "borough": "Manhattan", "the_geom": None}]
            )
            _, _, manifest = build_silver_stage(
                pd.DataFrame([_sample_row()]),
                raw_zones,
                silver_root=silver_root,
                run_id="gate-1",
                min_silver_valid_rows=1,
                write_delta=False,
            )
            self.assertEqual(manifest["silver_status"], "Succeeded")
            gold_manifest = build_gold_stage(silver_root=silver_root, gold_out_root=gold_root, expected_run_id="gate-1")
            self.assertEqual(gold_manifest["gold_status"], "Succeeded")
            self.assertEqual(gold_manifest["reconciliation"]["gold_orders"], 1)

            df_daily = pd.read_parquet(gold_root / "daily_corporate_argo" / "daily_corporate_argo.parquet")
            self.assertEqual(list(df_daily.columns), REQUIRED_GOLD_DAILY_ARGO_COLUMNS)
            validate_gold_daily_argo_contract(df_daily)


if __name__ == "__main__":
    unittest.main()
