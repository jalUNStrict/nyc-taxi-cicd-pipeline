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
LIVE_TMP="$HERE/.deploy_live.json"
IDEMPOTENT="${IDEMPOTENT:-1}"
FORCE_REDEPLOY="${FORCE_REDEPLOY:-0}"
RETRY_MAX_ATTEMPTS="${RETRY_MAX_ATTEMPTS:-3}"
ADF_STATUS_FILE="${ADF_STATUS_FILE:-}"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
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
        "$PY" "$(winpath "$REPO_ROOT/scripts/deploy_common.py")" cli-run --max-attempts "$RETRY_MAX_ATTEMPTS" -- "$@"
    fi
}

winpath() { # git-bash hands /d/... paths to native tools; convert to D:\...
    if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$1"
    else
        printf '%s' "$1"
    fi
}

unwrap() { # $1 = source asset, writes properties-only JSON to $TMP (safe AST string substitution, never logs values)
    "$PY" - "$(winpath "$1")" "$(winpath "$TMP")" <<'PY'
import json
import os
import re
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
token_re = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")

def resolve(node):
    if isinstance(node, dict):
        return {k: resolve(v) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(v) for v in node]
    if isinstance(node, str):
        return token_re.sub(lambda m: os.environ.get(m.group(1), m.group(0)), node)
    return node

with open(src_path, encoding="utf-8") as fh:
    data = json.load(fh)
resolved = resolve(data["properties"])
with open(dst_path, "w", encoding="utf-8") as out:
    json.dump(resolved, out)
PY
}

cleanup() { rm -f "$TMP" "$LIVE_TMP"; }
trap cleanup EXIT

SUCCEEDED_ASSETS=()
UNCHANGED_ASSETS=()
FAILED_ASSETS=()

write_adf_status() {
    local overall_status="$1"
    local err_msg="${2:-}"
    if [ -z "$ADF_STATUS_FILE" ]; then
        return 0
    fi
    "$PY" - "$(winpath "$ADF_STATUS_FILE")" "$overall_status" "$err_msg" "${SUCCEEDED_ASSETS[*]:-}" "${UNCHANGED_ASSETS[*]:-}" "${FAILED_ASSETS[*]:-}" <<'PY'
import json, os, pathlib, sys
sys.path.insert(0, os.getcwd())
from scripts.deploy_common import write_module_status

out_path = pathlib.Path(sys.argv[1])
write_module_status(
    out_path,
    module="adf",
    commit_sha=os.getenv("GITHUB_SHA", ""),
    status=sys.argv[2],
    succeeded_resources=sys.argv[4].split() if sys.argv[4] else [],
    unchanged_resources=sys.argv[5].split() if sys.argv[5] else [],
    failed_resources=sys.argv[6].split() if sys.argv[6] else [],
    error=sys.argv[3] or None,
)
PY
}

is_unchanged() { # $1 = kind (linked-service|dataset|pipeline|trigger), $2 = name
    if [ "$DRY_RUN" = "1" ] || [ "$IDEMPOTENT" != "1" ] || [ "$FORCE_REDEPLOY" = "1" ]; then
        return 1
    fi
    if ! "$PY" "$(winpath "$REPO_ROOT/scripts/deploy_common.py")" cli-run --max-attempts 2 -- az datafactory "$1" show -g "$RG" --factory-name "$DF" --name "$2" --only-show-errors -o json > "$LIVE_TMP" 2>/dev/null; then
        return 1
    fi
    if "$PY" "$(winpath "$REPO_ROOT/scripts/deploy_common.py")" json-equal --local "$(winpath "$TMP")" --remote "$(winpath "$LIVE_TMP")"; then
        return 0
    fi
    return 1
}

deploy_asset() { # $1 = kind, $2 = label, $3 = extra create cmd flag (--properties|--pipeline), $4 = query
    local kind="$1" name="$2" prop_flag="$3" query_expr="$4"
    if is_unchanged "$kind" "$name"; then
        printf 'unchanged %s/%s\n' "$kind" "$name"
        UNCHANGED_ASSETS+=("${kind}/${name}")
        return 0
    fi
    if run az datafactory "$kind" create -g "$RG" --factory-name "$DF" --name "$name" "$prop_flag" "@$(winpath "$TMP")" --only-show-errors --query "$query_expr" -o tsv; then
        SUCCEEDED_ASSETS+=("${kind}/${name}")
        return 0
    fi
    FAILED_ASSETS+=("${kind}/${name}")
    write_adf_status "failed" "Failed deploying ADF ${kind}/${name}"
    return 1
}

for file in "$HERE"/linked_service/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    deploy_asset linked-service "$name" --properties "{name:name,type:properties.type}"
done

for file in "$HERE"/dataset/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    deploy_asset dataset "$name" --properties "{name:name,type:properties.type}"
done

for file in "$HERE"/pipeline/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    deploy_asset pipeline "$name" --pipeline "{name:name}"
done

for file in "$HERE"/trigger/*.json; do
    name="$(basename "$file" .json)"
    unwrap "$file"
    live_state=""
    if [ "$DRY_RUN" != "1" ]; then
        live_state="$("$PY" "$(winpath "$REPO_ROOT/scripts/deploy_common.py")" cli-run --max-attempts 2 -- az datafactory trigger show -g "$RG" --factory-name "$DF" --name "$name" --query "properties.runtimeState" -o tsv 2>/dev/null || true)"
    fi
    if [ "$live_state" = "Started" ] && [ "$FORCE_REDEPLOY" != "1" ]; then
        printf 'preserving live Started trigger %s/%s (stopping/restarting skipped to protect production schedule)\n' "trigger" "$name"
        UNCHANGED_ASSETS+=("trigger/${name}")
        continue
    fi
    if [ "$live_state" = "Started" ]; then
        run az datafactory trigger stop -g "$RG" --factory-name "$DF" --name "$name" --only-show-errors
    fi
    deploy_asset trigger "$name" --properties "{name:name,state:properties.runtimeState}"
    if [ "$START_TRIGGER" = "1" ]; then
        run az datafactory trigger start -g "$RG" --factory-name "$DF" --name "$name" --only-show-errors
    elif [ "$live_state" = "Started" ]; then
        run az datafactory trigger start -g "$RG" --factory-name "$DF" --name "$name" --only-show-errors
    else
        echo "Trigger '$name' deployed in stopped state (set START_TRIGGER=1 only after CI, validation, and controlled E2E run)."
    fi
done

write_adf_status "succeeded" ""
echo "done (DRY_RUN=$DRY_RUN succeeded=${#SUCCEEDED_ASSETS[@]} unchanged=${#UNCHANGED_ASSETS[@]})"
