import unittest
import pandas as pd

from src.config import (
    REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
)
from src.validate import (
    DataContractError,
    clean_and_filter_trips,
    validate_bronze_schema,
    validate_gold_zone_summary_contract,
    validate_silver_contract,
)


class TestValidate(unittest.TestCase):
    def test_validate_bronze_schema_success(self):
        data = {col: [1] for col in REQUIRED_RAW_TRIP_COLUMNS}
        df = pd.DataFrame(data)
        validate_bronze_schema(df)

    def test_validate_bronze_schema_missing_column(self):
        data = {col: [1] for col in REQUIRED_RAW_TRIP_COLUMNS if col != "airport_fee"}
        df = pd.DataFrame(data)
        with self.assertRaises(DataContractError):
            validate_bronze_schema(df)

    def test_clean_and_filter_trips(self):
        data = {
            col: [
                # Row 1: Valid
                "1" if "id" in col or "flag" in col else (
                    "2024-01-15T08:00:00.000" if "pickup" in col else (
                        "2024-01-15T08:15:00.000" if "dropoff" in col else (
                            10.0 if "fare" in col or "total" in col else 2.5
                        )
                    )
                ),
                # Row 2: Negative fare
                "1" if "id" in col or "flag" in col else (
                    "2024-01-15T08:00:00.000" if "pickup" in col else (
                        "2024-01-15T08:15:00.000" if "dropoff" in col else (
                            -5.0 if "fare" in col else 2.5
                        )
                    )
                ),
                # Row 3: Invalid trip distance (0.0)
                "1" if "id" in col or "flag" in col else (
                    "2024-01-15T08:00:00.000" if "pickup" in col else (
                        "2024-01-15T08:15:00.000" if "dropoff" in col else (
                            0.0 if col == "trip_distance" else 10.0
                        )
                    )
                ),
            ]
            for col in REQUIRED_RAW_TRIP_COLUMNS
        }
        df = pd.DataFrame(data)
        cleaned, drop_report = clean_and_filter_trips(df)

        self.assertEqual(len(cleaned), 1)
        self.assertGreaterEqual(drop_report["negative_fare_or_total"], 1)
        self.assertGreaterEqual(drop_report["invalid_distance"], 1)

    def test_validate_silver_contract_sync(self):
        df = pd.DataFrame({col: [1] for col in REQUIRED_SILVER_COLUMNS})
        validate_silver_contract(df)

        df_missing = df.drop(columns=["distance_ratio"])
        with self.assertRaises(DataContractError):
            validate_silver_contract(df_missing)

    def test_validate_gold_zone_summary_contract_sync(self):
        df = pd.DataFrame({col: [1] for col in REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS})
        validate_gold_zone_summary_contract(df)

        df_missing = df.drop(columns=["total_revenue"])
        with self.assertRaises(DataContractError):
            validate_gold_zone_summary_contract(df_missing)

    def test_strict_silver_filters_passenger_duration_and_year(self):
        base_row = {
            col: (
                "1" if "id" in col or "flag" in col else (
                    "2024-05-10T09:00:00.000" if "pickup" in col else (
                        "2024-05-10T09:12:00.000" if "dropoff" in col else (
                            12.0 if "fare" in col or "total" in col else 2.0
                        )
                    )
                )
            )
            for col in REQUIRED_RAW_TRIP_COLUMNS
        }
        rows = [
            dict(base_row),  # Valid 2024
            {**base_row, "passenger_count": 0},  # Invalid pax=0
            {**base_row, "passenger_count": 9},  # Invalid pax=9
            {**base_row, "tpep_dropoff_datetime": "2024-05-10T09:00:30.000"},  # Invalid duration <1 min
            {**base_row, "fare_amount": 0.0, "total_amount": 0.0},  # Invalid free fare $0
            {
                **base_row,
                "tpep_pickup_datetime": "2022-10-25T09:00:00.000",
                "tpep_dropoff_datetime": "2022-10-25T09:12:00.000",
            },  # Out of 2024 period
        ]
        cleaned, report = clean_and_filter_trips(pd.DataFrame(rows), valid_year=2024)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report["invalid_passenger_count"], 2)
        self.assertEqual(report["invalid_duration"], 1)
        self.assertEqual(report["negative_fare_or_total"], 1)
        self.assertEqual(report["out_of_period"], 1)


if __name__ == "__main__":
    unittest.main()
