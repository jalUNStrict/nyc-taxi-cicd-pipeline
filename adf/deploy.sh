#!/usr/bin/env bash
# Deploy every asset in adf/ to an existing Azure Data Factory.
#
#   RG=my-rg DF=my-adf AML_WORKSPACE_STORAGE_ACCOUNT=... WORKSPACE_BLOB_CONTAINER_ID=... ./adf/deploy.sh
#   DRY_RUN=1 RG=my-rg DF=my-adf AZURE_SUBSCRIPTION_ID=... AML_WORKSPACE_STORAGE_ACCOUNT=... WORKSPACE_BLOB_CONTAINER_ID=... ./adf/deploy.sh
#
# When AZURE_ML_WORKSPACE (or AML_WORKSPACE) is set and az CLI is logged in, missing
# AML_WORKSPACE_STORAGE_ACCOUNT / WORKSPACE_BLOB_CONTAINER_ID are auto-resolved from
# `az ml datastore show --name workspaceblobstore`.
#
# ADF Studio exports wrap each asset as {"name": ..., "properties": {...}}, while
# `az datafactory ... --properties @file` expects the bare properties object, so
# every file is unwrapped into a scratch file first (assets are deployed one at a
# time, so a single scratch path is enough).
set -euo pipefail

: "${RG:?set RG to the resource group}"
: "${DF:?set DF to the data factory name}"
DRY_RUN="${DRY_RUN:-0}"
START_TRIGGER="${START_TRIGGER:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
TMP="$HERE/.deploy_payload.json"
export AZURE_RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-$RG}"
export AZURE_ML_WORKSPACE="${AZURE_ML_WORKSPACE:-${AML_WORKSPACE:-}}"
export ADF_TEMPLATE_ROOT="$HERE"

if [ -n "${AZURE_ML_WORKSPACE:-}" ] && command -v az >/dev/null 2>&1; then
    if [ -z "${AML_WORKSPACE_STORAGE_ACCOUNT:-}" ]; then
        AML_WORKSPACE_STORAGE_ACCOUNT="$(az ml datastore show \
            --name workspaceblobstore \
            --resource-group "$RG" --workspace-name "$AZURE_ML_WORKSPACE" \
            --query account_name -o tsv 2>/dev/null || true)"
    fi
    if [ -z "${WORKSPACE_BLOB_CONTAINER_ID:-}" ]; then
        _ws_container="$(az ml datastore show \
            --name workspaceblobstore \
            --resource-group "$RG" --workspace-name "$AZURE_ML_WORKSPACE" \
            --query container_name -o tsv 2>/dev/null || true)"
        WORKSPACE_BLOB_CONTAINER_ID="${_ws_container#azureml-blobstore-}"
    fi
fi
export AML_WORKSPACE_STORAGE_ACCOUNT="${AML_WORKSPACE_STORAGE_ACCOUNT:-}"
export WORKSPACE_BLOB_CONTAINER_ID="${WORKSPACE_BLOB_CONTAINER_ID:-}"

placeholder_matches="$(
    "$PY" - <<'PY'
import os
import pathlib
import re
import sys

root = pathlib.Path(os.environ["ADF_TEMPLATE_ROOT"])
matches = []
angle_pattern = re.compile(r"<[A-Z][A-Z0-9_]*>")
template_pattern = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
for path in sorted(root.rglob("*")):
    if path.is_file():
        if path.suffix.lower() not in {".json", ".yml", ".yaml", ".sh"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for value in sorted(set(angle_pattern.findall(text))):
            matches.append(f"{path}: {value}")
        for value in sorted(set(template_pattern.findall(text))):
            if not os.getenv(value, "").strip():
                matches.append(f"{path}: ${{{{{value}}}}}")
print("\n".join(matches))
PY
)"
if [ -n "$placeholder_matches" ]; then
    echo "Deployment blocked: unresolved ADF placeholders found:" >&2
    printf '%s\n' "$placeholder_matches" >&2
    exit 1
fi

run() {
    if [ "$DRY_RUN" = "1" ]; then
        printf '+ %s\n' "$*"
    else
        "$@"
    fi
}

winpath() { # git-bash hands /d/... paths to native tools; convert to D:\...
    if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$1"
    else
        printf '%s' "$1"
    fi
}

unwrap() { # $1 = source asset, writes properties-only JSON to $TMP
    "$PY" -c 'import json,os,sys; data=json.load(open(sys.argv[1], encoding="utf-8")); text=json.dumps(data); exec("for key, value in os.environ.items():\n    text = text.replace(\"{{\" + key + \"}}\", value)"); json.dump(json.loads(text)["properties"], open(sys.argv[2], "w", encoding="utf-8"))' "$(winpath "$1")" "$(winpath "$TMP")"
}

cleanup() { rm -f "$TMP"; }
trap cleanup EXIT

for file in "$HERE"/linked_service/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    run az datafactory linked-service create -g "$RG" --factory-name "$DF" --name "$name" --properties "@$(winpath "$TMP")"
done

for file in "$HERE"/dataset/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    run az datafactory dataset create -g "$RG" --factory-name "$DF" --name "$name" --properties "@$(winpath "$TMP")"
done

for file in "$HERE"/pipeline/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    run az datafactory pipeline create -g "$RG" --factory-name "$DF" --name "$name" --pipeline "@$(winpath "$TMP")"
done

for file in "$HERE"/trigger/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    run az datafactory trigger create -g "$RG" --factory-name "$DF" --name "$name" --properties "@$(winpath "$TMP")"
    if [ "$START_TRIGGER" = "1" ]; then
        run az datafactory trigger start -g "$RG" --factory-name "$DF" --name "$name"
    else
        echo "Trigger '$name' deployed in stopped state (set START_TRIGGER=1 only after CI, validation, and controlled E2E run)."
    fi
done

echo "done (DRY_RUN=$DRY_RUN)"
