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
) -> bool:
    """
    Upload a local file into Azure Blob Storage / ADLS Gen2 container.
    """
    local_path = Path(local_file_path)
    if not local_path.exists():
        logger.error(f"Local file does not exist: {local_path}")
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
        logger.warning(f"Azure upload skipped or encountered error (ensure OIDC or access is configured): {e}")
        return False


def upload_directory_to_blob(
    local_dir_path: Path | str,
    blob_prefix: str,
    container_name: str | None = None,
) -> int:
    """
    Recursively upload all files in a directory to Blob Storage under blob_prefix.
    """
    local_dir = Path(local_dir_path)
    if not local_dir.exists():
        return 0

    uploaded_count = 0
    for file_path in local_dir.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(local_dir).as_posix()
            dest_blob = f"{blob_prefix.rstrip('/')}/{rel_path}"
            if upload_file_to_blob(file_path, dest_blob, container_name):
                uploaded_count += 1

    return uploaded_count
