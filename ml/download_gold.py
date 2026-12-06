"""
Local Development & Fixture Cache Downloader for Gold Forecasting Tables.

In production, Azure Machine Learning v2 reads Gold Parquet directly via Azure ML
Datastore (`adls_nyctaxi`) on Azure ML compute. This utility supports local offline
testing/debugging using ETag-cached downloads from ADLS Gen2.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from src.config import AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_CONTAINER, BASE_DIR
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
    """Download blobs under `prefix` with ETag/Last-Modified caching and stale shard pruning."""
    os.environ.setdefault("AZURE_STORAGE_ACCOUNT", account_name)
    client = get_blob_service_client()
    container_client = client.get_container_client(container_name)

    local_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = local_dir / MANIFEST_FILENAME
    old_manifest = _load_manifest(manifest_path)
    new_manifest: dict[str, dict] = {}

    synced_files: list[Path] = []
    remote_filenames: set[str] = set()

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
            logger.info(f"Cache hit (skip): az://{container_name}/{blob.name}")
        else:
            logger.info(f"Downloading az://{container_name}/{blob.name} -> {dest_path}")
            blob_client = container_client.get_blob_client(blob.name)
            with open(dest_path, "wb") as f:
                f.write(blob_client.download_blob().readall())

        new_manifest[blob.name] = remote_meta
        synced_files.append(dest_path)

    if remote_filenames:
        for stale_entry in old_manifest.values():
            old_name = stale_entry.get("filename")
            if old_name and old_name not in remote_filenames:
                stale_path = local_dir / old_name
                if stale_path.exists():
                    stale_path.unlink()
        if any(name.endswith(".parquet") for name in remote_filenames):
            for local_pq in local_dir.glob("*.parquet"):
                if local_pq.name not in remote_filenames:
                    local_pq.unlink()

    if synced_files:
        manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

    return synced_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Gold Forecasting Tables to local dev cache")
    parser.add_argument("--account", default=os.getenv("AZURE_STORAGE_ACCOUNT", DEFAULT_STORAGE_ACCOUNT))
    parser.add_argument("--container", default=os.getenv("AZURE_STORAGE_CONTAINER", DEFAULT_CONTAINER))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-analytics", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        os.environ["AZURE_SDK_VERBOSE"] = "true"
    configure_azure_sdk_logging(verbose=args.verbose)

    daily_dir = GOLD_CACHE_DIR / "daily_corporate_argo"
    files = download_prefix("gold/daily_corporate_argo/", daily_dir, args.account, args.container, force=args.force)
    if not files:
        raise RuntimeError(
            f"No files found under {args.account}/{args.container}/gold/daily_corporate_argo/."
        )

    if args.include_analytics:
        gold_out = BASE_DIR / "data" / "gold_outputs"
        for sub in ("daily_corporate_argo", "od_route_summary", "route_daily_demand", "hourly_demand"):
            download_prefix(f"gold/{sub}/", gold_out / sub, args.account, args.container, force=args.force)
        download_prefix("gold/published/", gold_out / "published", args.account, args.container, force=args.force)

    logger.info(f"Synced {len(files)} Gold daily_corporate_argo file(s) to {daily_dir}.")


if __name__ == "__main__":
    main()
