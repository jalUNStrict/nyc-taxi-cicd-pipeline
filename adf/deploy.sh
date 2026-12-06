#!/usr/bin/env bash
# Deploy every asset in adf/ to an existing Azure Data Factory.
#
#   RG=my-rg DF=my-adf ./adf/deploy.sh
#   DRY_RUN=1 RG=my-rg DF=my-adf ./adf/deploy.sh    # print commands, call nothing
#
# ADF Studio exports wrap each asset as {"name": ..., "properties": {...}}, while
# `az datafactory ... --properties @file` expects the bare properties object, so
# every file is unwrapped into a scratch file first (assets are deployed one at a
# time, so a single scratch path is enough).
set -euo pipefail

: "${RG:?set RG to the resource group}"
: "${DF:?set DF to the data factory name}"
DRY_RUN="${DRY_RUN:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
TMP="$HERE/.deploy_payload.json"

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
    "$PY" -c 'import json,sys; json.dump(json.load(open(sys.argv[1], encoding="utf-8"))["properties"], open(sys.argv[2], "w", encoding="utf-8"))' "$(winpath "$1")" "$(winpath "$TMP")"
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
    run az datafactory trigger start -g "$RG" --factory-name "$DF" --name "$name"
done

echo "done (DRY_RUN=$DRY_RUN)"
