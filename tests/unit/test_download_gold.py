import logging
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import ml.download_gold as dg
from ml.download_gold import MANIFEST_FILENAME, download_prefix
from src.upload_blob import configure_azure_sdk_logging


def _make_mock_storage(blobs_spec: list[dict]):
    """Bangun mock BlobServiceClient dengan daftar blob dan konten byte masing-masing."""
    content_by_name = {b["name"]: b.get("content", b"") for b in blobs_spec}
    blob_props = [
        SimpleNamespace(
            name=b["name"],
            size=b.get("size", len(b.get("content", b""))),
            etag=b.get("etag"),
            last_modified=b.get("last_modified", datetime(2026, 12, 1, 4, 0, 0, tzinfo=timezone.utc)),
        )
        for b in blobs_spec
    ]

    download_mock = MagicMock()

    def _get_blob_client(blob_name: str):
        bc = MagicMock()

        def _download_blob():
            download_mock(blob_name)
            resp = MagicMock()
            resp.readall.return_value = content_by_name[blob_name]
            return resp

        bc.download_blob.side_effect = _download_blob
        return bc

    container_client = MagicMock()
    container_client.list_blobs.return_value = blob_props
    container_client.get_blob_client.side_effect = _get_blob_client

    service_client = MagicMock()
    service_client.get_container_client.return_value = container_client
    return service_client, download_mock


class TestDownloadGoldCache(unittest.TestCase):
    def test_etag_cache_hit_miss_and_force(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir) / "ml_features"
            specs_v1 = [
                {"name": "gold/ml_features/_SUCCESS", "size": 0, "etag": '"0x0"', "content": b""},
                {"name": "gold/ml_features/part-000.parquet", "etag": '"0xA1"', "content": b"parquet-v1-a"},
                {"name": "gold/ml_features/part-001.parquet", "etag": '"0xB1"', "content": b"parquet-v1-b"},
            ]

            # 1) Run awal: unduh 2 file valid (_SUCCESS 0-byte di-skip)
            client_v1, dl_v1 = _make_mock_storage(specs_v1)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_v1):
                files_1 = download_prefix("gold/ml_features/", local_dir)

            self.assertEqual(len(files_1), 2)
            self.assertEqual(dl_v1.call_count, 2)
            self.assertTrue((local_dir / MANIFEST_FILENAME).exists())

            # 2) Run kedua dengan ETag & size identik: wajib skip total (0 download)
            client_v2, dl_v2 = _make_mock_storage(specs_v1)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_v2):
                files_2 = download_prefix("gold/ml_features/", local_dir)

            self.assertEqual(len(files_2), 2)
            self.assertEqual(dl_v2.call_count, 0)

            # 3) Hanya 1 file berubah ETag -> hanya 1 file tersebut yang diunduh ulang
            specs_v2 = [
                {"name": "gold/ml_features/part-000.parquet", "etag": '"0xA1"', "content": b"parquet-v1-a"},
                {"name": "gold/ml_features/part-001.parquet", "etag": '"0xB2"', "content": b"parquet-v2-bbb"},
            ]
            client_v3, dl_v3 = _make_mock_storage(specs_v2)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_v3):
                files_3 = download_prefix("gold/ml_features/", local_dir)

            self.assertEqual(len(files_3), 2)
            self.assertEqual(dl_v3.call_count, 1)
            dl_v3.assert_called_once_with("gold/ml_features/part-001.parquet")
            self.assertEqual((local_dir / "part-001.parquet").read_bytes(), b"parquet-v2-bbb")

            # 4) Flag force=True -> unduh ulang semuanya
            client_v4, dl_v4 = _make_mock_storage(specs_v2)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_v4):
                download_prefix("gold/ml_features/", local_dir, force=True)

            self.assertEqual(dl_v4.call_count, 2)

    def test_size_tamper_recovery_and_stale_shard_pruning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir) / "zones"
            specs = [
                {
                    "name": "raw/zones/zones_raw.json",
                    "etag": None,
                    "last_modified": datetime(2026, 12, 1, 5, 0, 0, tzinfo=timezone.utc),
                    "content": b'[{"locationid": 1}, {"locationid": 2}]',
                }
            ]

            client_1, dl_1 = _make_mock_storage(specs)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_1):
                download_prefix("raw/zones/", local_dir)
            self.assertEqual(dl_1.call_count, 1)

            # Simulasi file lokal tertimpa fixture ukuran berbeda -> harus re-download walau last_modified sama
            (local_dir / "zones_raw.json").write_bytes(b"tiny")
            client_2, dl_2 = _make_mock_storage(specs)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_2):
                download_prefix("raw/zones/", local_dir)
            self.assertEqual(dl_2.call_count, 1)
            self.assertEqual((local_dir / "zones_raw.json").read_bytes(), specs[0]["content"])

            # Simulasi Spark menulis shard UUID baru dan menghapus shard lama
            pq_dir = Path(tmpdir) / "ml_features"
            pq_dir.mkdir(parents=True, exist_ok=True)
            stale_shard = pq_dir / "part-old-uuid.parquet"
            stale_shard.write_bytes(b"old-spark-shard")
            pq_specs = [{"name": "gold/ml_features/part-new-uuid.parquet", "etag": '"0xC1"', "content": b"new"}]
            client_3, _ = _make_mock_storage(pq_specs)
            with patch("ml.download_gold.get_blob_service_client", return_value=client_3):
                download_prefix("gold/ml_features/", pq_dir)

            self.assertFalse(stale_shard.exists())
            self.assertTrue((pq_dir / "part-new-uuid.parquet").exists())

    def test_azure_sdk_logging_control(self):
        azure_logger = logging.getLogger("azure")
        http_logger = logging.getLogger("azure.core.pipeline.policies.http_logging_policy")
        prev_azure = azure_logger.level
        prev_http = http_logger.level
        try:
            configure_azure_sdk_logging(verbose=False)
            self.assertEqual(azure_logger.level, logging.WARNING)
            self.assertEqual(http_logger.level, logging.WARNING)

            configure_azure_sdk_logging(verbose=True)
            self.assertEqual(azure_logger.level, logging.INFO)
            self.assertEqual(http_logger.level, logging.INFO)
        finally:
            azure_logger.setLevel(prev_azure)
            http_logger.setLevel(prev_http)

    def test_include_analytics_forwards_force_flag_to_production_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_dir = tmp_path / "raw"
            gold_cache = tmp_path / "gold_cache"
            base_dir = tmp_path

            with patch.object(dg, "BASE_DIR", base_dir), patch.object(
                dg, "RAW_DATA_DIR", raw_dir
            ), patch.object(dg, "GOLD_CACHE_DIR", gold_cache), patch.object(
                dg, "download_prefix", return_value=[gold_cache / "ml_features" / "ml_features.parquet"]
            ) as mock_dl, patch.object(dg.shutil, "copy2"), patch.object(
                sys, "argv", ["ml.download_gold", "--include-analytics", "--force"]
            ):
                dg.main()

            prod_calls = [c for c in mock_dl.call_args_list if c.args[0] == "gold/models/production/"]
            self.assertEqual(len(prod_calls), 1)
            self.assertTrue(prod_calls[0].kwargs.get("force"))


if __name__ == "__main__":
    unittest.main()
