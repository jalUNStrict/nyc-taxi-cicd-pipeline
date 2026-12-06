import json
import logging
import os
from pathlib import Path

from src.config import AZURE_STORAGE_ACCOUNT, AZURE_STORAGE_CONTAINER

logger = logging.getLogger(__name__)


def configure_azure_sdk_logging(verbose: bool | None = None) -> None:
    """Redam log HTTP REDACTED Azure SDK kecuali diminta secara eksplisit."""
    if verbose is None:
        verbose = os.getenv("AZURE_SDK_VERBOSE", "").lower() == "true"
    level = logging.INFO if verbose else logging.WARNING
    logging.getLogger("azure").setLevel(level)
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(level)


def get_blob_service_client():
    """
    Instantiate Azure Blob Service Client using Zero-Secret Entra ID (OIDC)
    or AZURE_STORAGE_CONNECTION_STRING if available.
    """
    configure_azure_sdk_logging()
    try:
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient
    except ImportError:
        raise ImportError("azure-storage-blob or azure-identity not installed. Run: pip install -r requirements.txt")

    chunk_bytes = 4 * 1024 * 1024
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if conn_str:
        logger.info("Connecting to Azure Blob Storage via connection string.")
        return BlobServiceClient.from_connection_string(
            conn_str,
            max_single_put_size=chunk_bytes,
            max_block_size=chunk_bytes,
        )

    account_name = os.getenv("AZURE_STORAGE_ACCOUNT", AZURE_STORAGE_ACCOUNT)
    if not account_name:
        raise ValueError("AZURE_STORAGE_ACCOUNT environment variable is not defined.")

    account_url = f"https://{account_name}.blob.core.windows.net"
    logger.info(f"Connecting to Azure Blob Storage via DefaultAzureCredential at {account_url}")
    credential = DefaultAzureCredential()
    return BlobServiceClient(
        account_url=account_url,
        credential=credential,
        max_single_put_size=chunk_bytes,
        max_block_size=chunk_bytes,
    )


def upload_file_to_blob(
    local_file_path: Path | str,
    blob_destination_path: str,
    container_name: str | None = None,
    raise_on_error: bool = False,
) -> bool:
    """
    Upload a local file into Azure Blob Storage / ADLS Gen2 container.

    When ``raise_on_error`` is True (used by the CI/CD pipeline), a missing local
    file or any Azure failure raises instead of being silently swallowed, so a
    broken deploy can never be reported as "success".
    """
    local_path = Path(local_file_path)
    if not local_path.exists():
        message = f"Local file does not exist: {local_path}"
        if raise_on_error:
            raise FileNotFoundError(message)
        logger.error(message)
        return False

    container = container_name or os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)

    try:
        blob_service_client = get_blob_service_client()
        blob_client = blob_service_client.get_blob_client(container=container, blob=blob_destination_path)

        logger.info(f"Uploading {local_path} -> az://{container}/{blob_destination_path}")
        with open(local_path, "rb") as data:
            blob_client.upload_blob(data, overwrite=True, max_concurrency=4, timeout=180)

        logger.info(f"Successfully uploaded: az://{container}/{blob_destination_path}")
        return True
    except Exception as e:
        if raise_on_error:
            raise
        logger.warning(f"Azure upload skipped or encountered error (ensure OIDC or access is configured): {e}")
        return False


def upload_directory_to_blob(
    local_dir_path: Path | str,
    blob_prefix: str,
    container_name: str | None = None,
    raise_on_error: bool = False,
) -> int:
    """
    Recursively upload all files in a directory to Blob Storage under blob_prefix.
    """
    local_dir = Path(local_dir_path)
    if not local_dir.exists():
        if raise_on_error:
            raise FileNotFoundError(f"Local directory does not exist: {local_dir}")
        return 0

    uploaded_count = 0
    failures: list[str] = []
    for file_path in local_dir.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(local_dir).as_posix()
            dest_blob = f"{blob_prefix.rstrip('/')}/{rel_path}"
            if upload_file_to_blob(file_path, dest_blob, container_name, raise_on_error=raise_on_error):
                uploaded_count += 1
            else:
                failures.append(dest_blob)

    if raise_on_error and failures:
        raise RuntimeError(f"Failed to upload {len(failures)} file(s): {failures[:5]}")
    return uploaded_count


def prune_stale_blobs(
    blob_prefix: str,
    keep_blob_names: set[str],
    container_name: str | None = None,
    keep_prefixes: tuple[str, ...] = ("synapse/workspaces/",),
    raise_on_error: bool = False,
) -> int:
    """
    Delete only *stale* blobs under ``blob_prefix`` that are not part of the
    freshly uploaded set. This replaces destructive "prune before upload" logic:
    new data is uploaded first, then leftover shards from older runs are removed.
    """
    if any(blob_prefix.startswith(k) for k in keep_prefixes):
        logger.warning(f"Skipping protected prefix during prune: {blob_prefix}")
        return 0

    container = container_name or os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    client = get_blob_service_client()
    container_client = client.get_container_client(container)

    deleted = 0
    errors: list[str] = []
    for blob in container_client.list_blobs(name_starts_with=blob_prefix):
        if blob.name in keep_blob_names:
            continue
        if any(blob.name.startswith(k) for k in keep_prefixes):
            continue
        try:
            container_client.get_blob_client(blob.name).delete_blob()
            deleted += 1
        except Exception as exc:
            if "BlobNotFound" in str(exc) or "ResourceNotFound" in str(exc):
                continue
            logger.warning(f"Could not delete stale blob {blob.name}: {exc}")
            errors.append(f"{blob.name}: {exc}")
    if raise_on_error and errors:
        raise RuntimeError(f"Failed to prune {len(errors)} stale blob(s) under {blob_prefix}: {errors[:3]}")
    logger.info(f"Pruned {deleted} stale blob(s) under az://{container}/{blob_prefix}")
    return deleted


def sync_directory_to_blob(
    local_dir_path: Path | str,
    blob_prefix: str,
    container_name: str | None = None,
) -> dict:
    """
    Upload every file in ``local_dir_path`` then delete stale blobs under
    ``blob_prefix`` that are not part of this upload. Fail-closed on any error.
    """
    local_dir = Path(local_dir_path)
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")

    expected: set[str] = set()
    uploaded = 0
    for file_path in local_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel_path = file_path.relative_to(local_dir).as_posix()
        dest_blob = f"{blob_prefix.rstrip('/')}/{rel_path}"
        upload_file_to_blob(file_path, dest_blob, container_name, raise_on_error=True)
        expected.add(dest_blob)
        uploaded += 1

    pruned = prune_stale_blobs(blob_prefix, expected, container_name, raise_on_error=True)
    return {"uploaded": uploaded, "pruned": pruned}


def upload_json_blob(payload: dict | list, blob_destination_path: str, container_name: str | None = None) -> bool:
    """Upload dictionary/list JSON langsung ke ADLS Gen2."""
    container = container_name or os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    try:
        client = get_blob_service_client()
        blob_client = client.get_blob_client(container=container, blob=blob_destination_path)
        blob_client.upload_blob(json.dumps(payload, indent=2), overwrite=True, timeout=60)
        return True
    except Exception as e:
        logger.warning(f"JSON upload failed for {blob_destination_path}: {e}")
        return False


def download_blob_json(blob_path: str, container_name: str | None = None) -> dict | None:
    """Unduh dokumen JSON dari ADLS Gen2; kembalikan None jika belum ada."""
    container = container_name or os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    try:
        client = get_blob_service_client()
        blob_client = client.get_blob_client(container=container, blob=blob_path)
        if not blob_client.exists():
            return None
        return json.loads(blob_client.download_blob().readall().decode("utf-8"))
    except Exception as e:
        logger.warning(f"Failed reading JSON blob {blob_path}: {e}")
        return None


def prune_prefix_blobs(
    prefixes_to_delete: list[str],
    keep_prefixes: tuple[str, ...] = ("synapse/workspaces/",),
    container_name: str | None = None,
    raise_on_error: bool = False,
) -> dict[str, int]:
    """
    Hapus blob lama/tumpang-tindih di ADLS Gen2 untuk menjaga kebersihan struktur Lakehouse.
    Melindungi prefix penting (mis. `synapse/workspaces/`) agar tidak ikut terhapus.
    """
    container = container_name or os.getenv("AZURE_STORAGE_CONTAINER", AZURE_STORAGE_CONTAINER)
    deleted_counts: dict[str, int] = {}
    client = get_blob_service_client()
    container_client = client.get_container_client(container)

    errors: list[str] = []
    for prefix in prefixes_to_delete:
        if any(prefix.startswith(k) for k in keep_prefixes):
            logger.warning(f"Skipping protected prefix during prune: {prefix}")
            deleted_counts[prefix] = 0
            continue

        count = 0
        # Urutkan terdalam dulu agar directory placeholder HNS dapat dihapus bersih setelah file di dalamnya
        blobs = sorted(
            [b for b in container_client.list_blobs(name_starts_with=prefix)],
            key=lambda b: b.name.count("/"),
            reverse=True,
        )
        for blob in blobs:
            if any(blob.name.startswith(k) for k in keep_prefixes):
                continue
            try:
                container_client.get_blob_client(blob.name).delete_blob()
                count += 1
            except Exception as exc:
                if "BlobNotFound" in str(exc) or "ResourceNotFound" in str(exc):
                    continue
                logger.warning(f"Could not delete stale blob {blob.name}: {exc}")
                errors.append(f"{blob.name}: {exc}")
        deleted_counts[prefix] = count
        logger.info(f"Pruned prefix az://{container}/{prefix}: {count} blob(s) deleted.")

    if raise_on_error and errors:
        raise RuntimeError(f"Failed deleting {len(errors)} legacy blob(s): {errors[:3]}")
    return deleted_counts
