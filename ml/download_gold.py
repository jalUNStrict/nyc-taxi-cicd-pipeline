"""
Unduh dataset Gold (`gold/ml_features/` dan `raw/zones/zones_raw.json`) dari ADLS Gen2 `nyctaxil0224`
ke cache lokal agar eksperimen training ML di VS Code berjalan cepat & biaya compute Azure = $0.

Prasyarat lokal:
    az login
Lalu jalankan:
    python -m ml.download_gold
Opsi:
    --force     Paksa unduh ulang seluruh file meskipun ETag/ukuran cache cocok
    --verbose   Tampilkan log HTTP rinci Azure SDK (default: WARNING)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

from src.config import AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_CONTAINER, BASE_DIR, RAW_DATA_DIR
from src.upload_blob import configure_azure_sdk_logging, get_blob_service_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ML-Gold-Downloader")

GOLD_CACHE_DIR = BASE_DIR / "data" / "gold_cache"
DEFAULT_STORAGE_ACCOUNT = AZURE_STORAGE_ACCOUNT
DEFAULT_CONTAINER = AZURE_STORAGE_CONTAINER
MANIFEST_FILENAME = ".download_manifest.json"


def _normalize_etag(etag: str | None) -> str | None:
    if not etag:
        return None
    cleaned = str(etag).strip('"').strip()
    return cleaned or None


def _load_manifest(manifest_path: Path) -> dict[str, dict]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _is_cache_valid(dest_path: Path, remote_meta: dict, cached_entry: dict | None) -> bool:
    if not dest_path.exists() or not cached_entry:
        return False

    remote_size = remote_meta.get("size")
    if remote_size is not None and dest_path.stat().st_size != remote_size:
        return False

    remote_etag = remote_meta.get("etag")
    cached_etag = cached_entry.get("etag")
    if remote_etag and cached_etag:
        return remote_etag == cached_etag

    remote_lm = remote_meta.get("last_modified")
    cached_lm = cached_entry.get("last_modified")
    if remote_lm and cached_lm:
        return remote_lm == cached_lm

    return False


def download_prefix(
    prefix: str,
    local_dir: Path,
    account_name: str = DEFAULT_STORAGE_ACCOUNT,
    container_name: str = DEFAULT_CONTAINER,
    force: bool = False,
) -> list[Path]:
    """Unduh blob di bawah `prefix` dengan cache ETag/Last-Modified agar file up-to-date di-skip."""
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", account_name)
    client = get_blob_service_client()
    container_client = client.get_container_client(container_name)

    local_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = local_dir / MANIFEST_FILENAME
    old_manifest = _load_manifest(manifest_path)
    new_manifest: dict[str, dict] = {}

    synced_files: list[Path] = []
    remote_filenames: set[str] = set()
    downloaded_count = 0
    skipped_count = 0

    for blob in container_client.list_blobs(name_starts_with=prefix):
        if blob.name.endswith("/") or (blob.size is not None and blob.size == 0):
            continue
        filename = Path(blob.name).name
        if not filename or filename.startswith("_"):
            continue

        remote_filenames.add(filename)
        dest_path = local_dir / filename
        last_mod = getattr(blob, "last_modified", None)
        remote_meta = {
            "filename": filename,
            "etag": _normalize_etag(getattr(blob, "etag", None)),
            "last_modified": last_mod.isoformat() if last_mod is not None else None,
            "size": getattr(blob, "size", None),
        }

        if not force and _is_cache_valid(dest_path, remote_meta, old_manifest.get(blob.name)):
            logger.info(f"Cache hit (skip): az://{container_name}/{blob.name} -> {dest_path}")
            skipped_count += 1
        else:
            logger.info(f"Downloading az://{container_name}/{blob.name} -> {dest_path}")
            blob_client = container_client.get_blob_client(blob.name)
            with open(dest_path, "wb") as f:
                f.write(blob_client.download_blob().readall())
            downloaded_count += 1

        new_manifest[blob.name] = remote_meta
        synced_files.append(dest_path)

    # Bersihkan file usang (misalnya shard Spark overwrite lama) jika remote tidak kosong
    if remote_filenames:
        for stale_entry in old_manifest.values():
            old_name = stale_entry.get("filename")
            if old_name and old_name not in remote_filenames:
                stale_path = local_dir / old_name
                if stale_path.exists():
                    stale_path.unlink()
                    logger.info(f"Removed stale cached file: {stale_path}")
        if any(name.endswith(".parquet") for name in remote_filenames):
            for local_pq in local_dir.glob("*.parquet"):
                if local_pq.name not in remote_filenames:
                    local_pq.unlink()
                    logger.info(f"Removed stale parquet shard: {local_pq}")

    if synced_files:
        manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

    logger.info(
        f"Sync prefix '{prefix}' selesai: {downloaded_count} diunduh, {skipped_count} skip dari cache."
    )
    return synced_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Gold ML Features from ADLS Gen2 to local cache")
    parser.add_argument("--account", default=os.getenv("AZURE_STORAGE_ACCOUNT", DEFAULT_STORAGE_ACCOUNT))
    parser.add_argument("--container", default=os.getenv("AZURE_STORAGE_CONTAINER", DEFAULT_CONTAINER))
    parser.add_argument("--force", action="store_true", help="Unduh ulang semua file tanpa memeriksa cache ETag")
    parser.add_argument("--include-analytics", action="store_true", help="Sekalian sinkronkan tabel Gold harian/rute")
    parser.add_argument("--verbose", action="store_true", help="Tampilkan log HTTP detail dari Azure SDK")
    args = parser.parse_args()

    if args.verbose:
        os.environ["AZURE_SDK_VERBOSE"] = "true"
    configure_azure_sdk_logging(verbose=args.verbose)

    ml_dir = GOLD_CACHE_DIR / "ml_features"
    files = download_prefix("gold/ml_features/", ml_dir, args.account, args.container, force=args.force)
    if not files:
        raise RuntimeError(
            f"Tidak ada file ditemukan di {args.account}/{args.container}/gold/ml_features/. "
            "Pastikan `src.medallion` atau `pyspark_silver_gold.ipynb` sudah selesai dijalankan dan `az login` aktif."
        )

    zones_dir = RAW_DATA_DIR / "zones"
    zone_files = download_prefix("raw/zones/", zones_dir, args.account, args.container, force=args.force)
    GOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for zf in zone_files:
        shutil.copy2(zf, GOLD_CACHE_DIR / zf.name)

    if args.include_analytics:
        gold_out = BASE_DIR / "data" / "gold_outputs"
        for sub in ("daily_corporate_argo", "od_route_summary", "hourly_demand", "corporate_forecast"):
            download_prefix(f"gold/{sub}/", gold_out / sub, args.account, args.container, force=args.force)
        download_prefix(
            "gold/models/production/",
            BASE_DIR / "models" / "production",
            args.account,
            args.container,
            force=args.force,
        )

    logger.info(f"Total file Gold ML aktif di {ml_dir}: {len(files)} file Parquet.")


if __name__ == "__main__":
    main()
