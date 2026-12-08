from __future__ import annotations

import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import SAMPLE_DATA_DIR
from src.ingest import _parse_ym
from src.medallion import run_medallion
from src.pipeline import run_monthly_ingest_step


def _valid_zone_ids() -> tuple[int, int]:
    zones = json.loads((SAMPLE_DATA_DIR / "sample_zones.json").read_text(encoding="utf-8"))
    z_ids = [int(z["locationid"]) for z in zones if z.get("locationid") is not None]
    pu = z_ids[0]
    do = z_ids[1] if len(z_ids) > 1 else z_ids[0]
    return pu, do


def _build_valid_month_df(
    year: int,
    month: int,
    taxi_type: str = "yellow",
    include_unsupported_vendor: bool = False,
) -> pd.DataFrame:
    pu_id, do_id = _valid_zone_ids()
    vendors = [1, 2, 1, 2]
    if include_unsupported_vendor:
        vendors.extend([6, 7])
    rows = []
    for idx, vendor in enumerate(vendors, start=1):
        day = idx * 3
        row = {
            "vendorid": vendor,
            "tpep_pickup_datetime": f"{year:04d}-{month:02d}-{day:02d} 10:00:00",
            "tpep_dropoff_datetime": f"{year:04d}-{month:02d}-{day:02d} 10:15:00",
            "passenger_count": float((idx % 3) + 1),
            "trip_distance": float(2.5 + idx),
            "ratecodeid": 1.0,
            "store_and_fwd_flag": "N",
            "pulocationid": pu_id,
            "dolocationid": do_id,
            "payment_type": 1,
            "fare_amount": 16.0 + idx,
            "extra": 1.0,
            "mta_tax": 0.5,
            "tip_amount": 2.5,
            "tolls_amount": 0.0,
            "improvement_surcharge": 1.0,
            "total_amount": 21.0 + idx,
            "congestion_surcharge": 2.5,
            "airport_fee": 0.0,
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    if taxi_type == "green":
        df = df.rename(
            columns={
                "tpep_pickup_datetime": "lpep_pickup_datetime",
                "tpep_dropoff_datetime": "lpep_dropoff_datetime",
            }
        ).drop(columns=["airport_fee"])
    return df


def _parquet_bytes_for_df(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


class _MockResponse:
    def __init__(self, content: bytes):
        self.content = content
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1024 * 1024):
        for idx in range(0, len(self.content), chunk_size):
            yield self.content[idx:idx + chunk_size]

    def json(self):
        return json.loads(self.content.decode("utf-8"))


class TestMultiYearPipelineIntegration(unittest.TestCase):
    def test_monthly_ingest_step_end_to_end_cycles(self):
        import tempfile

        zones_bytes = (SAMPLE_DATA_DIR / "sample_zones.json").read_bytes()
        fetched_parquets: list[str] = []

        def fake_get(url: str, **kwargs):
            if url.endswith(".parquet"):
                fetched_parquets.append(url)
                fname = url.rsplit("/", 1)[-1]
                t_type = "green" if fname.startswith("green_tripdata_") else "yellow"
                ym = url.rsplit("_", 1)[-1].replace(".parquet", "")
                y, m = _parse_ym(ym)
                return _MockResponse(_parquet_bytes_for_df(_build_valid_month_df(y, m, taxi_type=t_type)))
            return _MockResponse(zones_bytes)

        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp) / "raw"
            cursor_path = raw_root / "cursors" / "historical_replay_cursor.json"

            with patch("src.ingest.requests.get", side_effect=fake_get):
                # Cycle 1: Initial baseline pulls 2024-11..2025-02 (4 months * 2 taxi types = 8 files)
                step1 = run_monthly_ingest_step(
                    raw_root=raw_root,
                    cursor_path=cursor_path,
                    start_ym="2024-11",
                    initial_end_ym="2025-02",
                    max_watermark="2025-04",
                    min_bronze_source_rows=32,
                    incremental_only=True,
                    run_id="cycle-1",
                )
                self.assertEqual(step1["status"], "succeeded")
                self.assertEqual(step1["window"]["action"], "initial_baseline")
                self.assertEqual(step1["window"]["target_watermark"], "2025-02")
                self.assertEqual(step1["window"]["reserved_retrain_months_remaining"], 2)
                self.assertEqual(len(step1["ingest"]["manifest"]["tlc_files"]), 8)
                self.assertEqual(step1["committed_cursor"]["last_committed_watermark"], "2025-02")

                # Cycle 2: Incremental retrain step pulls ONLY 2025-03 (yellow + green = 2 files)
                fetched_parquets.clear()
                step2 = run_monthly_ingest_step(
                    raw_root=raw_root,
                    cursor_path=cursor_path,
                    incremental_only=True,
                    min_bronze_source_rows=8,
                    run_id="cycle-2",
                )
                self.assertEqual(step2["status"], "succeeded")
                self.assertEqual(step2["window"]["action"], "replay_retrain_step")
                self.assertEqual(step2["window"]["target_watermark"], "2025-03")
                self.assertEqual(step2["window"]["reserved_retrain_months_remaining"], 1)
                self.assertEqual(len(fetched_parquets), 2)
                self.assertTrue(all("2025-03" in u for u in fetched_parquets))

                # Cycle 3: Incremental retrain step pulls ONLY 2025-04 (exhausts reserved cap)
                fetched_parquets.clear()
                step3 = run_monthly_ingest_step(
                    raw_root=raw_root,
                    cursor_path=cursor_path,
                    incremental_only=True,
                    min_bronze_source_rows=8,
                    run_id="cycle-3",
                )
                self.assertEqual(step3["status"], "succeeded")
                self.assertEqual(step3["window"]["target_watermark"], "2025-04")
                self.assertEqual(step3["window"]["reserved_retrain_months_remaining"], 0)
                self.assertEqual(len(fetched_parquets), 2)

                # Cycle 4: Live monthly CDN probe detects 2025-05
                fetched_parquets.clear()
                step4 = run_monthly_ingest_step(
                    raw_root=raw_root,
                    cursor_path=cursor_path,
                    incremental_only=True,
                    min_bronze_source_rows=8,
                    run_id="cycle-4",
                    probe_month_fn=lambda y, m: (y, m) == (2025, 5),
                )
                self.assertEqual(step4["status"], "succeeded")
                self.assertEqual(step4["window"]["action"], "live_monthly_update")
                self.assertEqual(step4["window"]["target_watermark"], "2025-05")
                self.assertEqual(len(fetched_parquets), 2)

                # Cycle 5: Probe returns False -> skips download and returns no_new_data
                fetched_parquets.clear()
                step5 = run_monthly_ingest_step(
                    raw_root=raw_root,
                    cursor_path=cursor_path,
                    incremental_only=True,
                    min_bronze_source_rows=8,
                    run_id="cycle-5",
                    probe_month_fn=lambda _y, _m: False,
                )
                self.assertEqual(step5["status"], "no_new_data")
                self.assertFalse(step5["window"]["has_new_data"])
                self.assertEqual(len(fetched_parquets), 0)

    def test_medallion_multiyear_yellow_green_and_drop_other_vendors(self):
        import tempfile

        zones_bytes = (SAMPLE_DATA_DIR / "sample_zones.json").read_bytes()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            silver_dir = root / "silver"
            gold_dir = root / "gold"

            (raw_dir / "zones").mkdir(parents=True, exist_ok=True)
            (raw_dir / "zones" / "zones_raw.json").write_bytes(zones_bytes)

            for y, m in ((2022, 12), (2025, 1)):
                y_dir = raw_dir / "tlc_trips" / f"year={y}" / f"month={m:02d}"
                y_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    pa.Table.from_pandas(
                        _build_valid_month_df(y, m, taxi_type="yellow", include_unsupported_vendor=True),
                        preserve_index=False,
                    ),
                    y_dir / f"yellow_tripdata_{y}-{m:02d}.parquet",
                )
                g_dir = raw_dir / "tlc_green_trips" / f"year={y}" / f"month={m:02d}"
                g_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    pa.Table.from_pandas(
                        _build_valid_month_df(y, m, taxi_type="green", include_unsupported_vendor=True),
                        preserve_index=False,
                    ),
                    g_dir / f"green_tripdata_{y}-{m:02d}.parquet",
                )

            out = run_medallion(
                raw_dir=raw_dir,
                silver_root=silver_dir,
                gold_out_root=gold_dir,
                run_id="multiyear-medallion-01",
                years=[2022, 2025],
                min_silver_valid_rows=16,
                write_delta=False,
            )

            self.assertEqual(out["silver"]["silver_status"], "Succeeded")
            self.assertEqual(out["silver"]["quality_report"]["quarantined_unsupported_vendor"], 8)
            self.assertEqual(out["gold"]["gold_status"], "Succeeded")
            self.assertEqual(out["gold"]["reconciliation"]["silver_orders"], 16)
            self.assertEqual(out["gold"]["reconciliation"]["gold_orders"], 16)

            silver_df = pd.read_parquet(silver_dir / "parquet" / "trips_enriched" / "trips_enriched.parquet")
            self.assertTrue(silver_df["vendorid"].isin([1, 2]).all())
            self.assertEqual(set(silver_df["taxi_type"]), {"yellow", "green"})

            daily_df = pd.read_parquet(gold_dir / "daily_corporate_argo" / "daily_corporate_argo.parquet")
            years_in_gold = sorted(pd.to_datetime(daily_df["pickup_date"]).dt.year.unique().tolist())
            self.assertEqual(years_in_gold, [2022, 2025])
            self.assertEqual(set(daily_df["vendor_name"]), {"Yellow Taxi", "Green Taxi"})


if __name__ == "__main__":
    unittest.main()
