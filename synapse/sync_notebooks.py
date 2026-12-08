"""Synchronize or verify embedded PySpark core code in Synapse notebooks.

Single source of truth: `synapse/pyspark_silver_gold.py`.
Target cells in `NB_NYCTAXI_SILVER.ipynb` and `NB_NYCTAXI_GOLD.ipynb` are identified
strictly via cell metadata tag `"pyspark_silver_gold"` (never by hardcoded cell index)
while preserving all notebook-level and cell-level metadata, kernelspec, outputs,
and execution_count fields.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

SYNAPSE_DIR = Path(__file__).resolve().parent
DEFAULT_SCRIPT_PATH = SYNAPSE_DIR / "pyspark_silver_gold.py"
DEFAULT_NOTEBOOKS = (
    SYNAPSE_DIR / "NB_NYCTAXI_SILVER.ipynb",
    SYNAPSE_DIR / "NB_NYCTAXI_GOLD.ipynb",
)
SYNC_CELL_TAG = "pyspark_silver_gold"


def load_source_lines(script_path: Path) -> list[str]:
    """Read `pyspark_silver_gold.py`, validate syntax, and split into nbformat lines."""
    raw = script_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    compile(raw, str(script_path), "exec")
    stripped = raw.rstrip("\n")
    return stripped.splitlines(keepends=True) if stripped else []


def find_sync_cell_index(nb: dict, notebook_label: str = "<notebook>") -> int:
    """Locate the unique code cell tagged with `SYNC_CELL_TAG` (fail-closed)."""
    cells = nb.get("cells")
    if not isinstance(cells, list):
        raise ValueError(f"{notebook_label}: invalid notebook JSON ('cells' is not a list).")

    matches: list[int] = []
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        meta = cell.get("metadata") or {}
        tags = meta.get("tags") if isinstance(meta, dict) else None
        if isinstance(tags, list) and SYNC_CELL_TAG in tags:
            matches.append(idx)

    if not matches:
        raise ValueError(
            f"{notebook_label}: no code cell found with metadata.tags containing '{SYNC_CELL_TAG}'."
        )
    if len(matches) > 1:
        raise ValueError(
            f"{notebook_label}: ambiguous marker '{SYNC_CELL_TAG}' found on multiple cells: {matches}."
        )
    return matches[0]


def check_notebooks(
    script_path: Path = DEFAULT_SCRIPT_PATH,
    notebook_paths: Iterable[Path] = DEFAULT_NOTEBOOKS,
) -> list[str]:
    """Return a list of drift/validation errors; empty list means notebooks match source."""
    if not script_path.exists():
        return [f"Source script missing: {script_path}"]
    expected_lines = load_source_lines(script_path)

    errors: list[str] = []
    for nb_path in notebook_paths:
        if not nb_path.exists():
            errors.append(f"Notebook missing: {nb_path}")
            continue
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            idx = find_sync_cell_index(nb, notebook_label=str(nb_path))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(str(exc))
            continue

        actual_lines = nb["cells"][idx].get("source")
        if actual_lines != expected_lines:
            errors.append(
                f"{nb_path} (cell[{idx}]): embedded code is out of sync with {script_path.name}. "
                f"Run `python synapse/sync_notebooks.py --write`."
            )
    return errors


def write_notebooks(
    script_path: Path = DEFAULT_SCRIPT_PATH,
    notebook_paths: Iterable[Path] = DEFAULT_NOTEBOOKS,
) -> list[Path]:
    """Update tagged code cells from `script_path` while preserving all notebook metadata."""
    expected_lines = load_source_lines(script_path)
    updated: list[Path] = []

    for nb_path in notebook_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        idx = find_sync_cell_index(nb, notebook_label=str(nb_path))
        cell = nb["cells"][idx]
        if cell.get("source") != expected_lines:
            cell["source"] = expected_lines
            serialized = json.dumps(nb, indent=2, ensure_ascii=False) + "\n"
            with nb_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(serialized)
            updated.append(nb_path)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or synchronize Synapse notebooks against synapse/pyspark_silver_gold.py."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify notebooks match source without editing.")
    mode.add_argument("--write", action="store_true", help="Write source code into tagged notebook cells.")
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT_PATH, help="Source PySpark module path.")
    parser.add_argument(
        "--notebooks",
        type=Path,
        nargs="+",
        default=list(DEFAULT_NOTEBOOKS),
        help="Target Synapse notebook paths.",
    )
    args = parser.parse_args(argv)

    if args.check:
        errors = check_notebooks(script_path=args.script, notebook_paths=args.notebooks)
        if errors:
            for err in errors:
                print(f"ERROR: {err}")
            return 1
        print("OK: Synapse notebooks are synchronized with", args.script)
        return 0

    updated = write_notebooks(script_path=args.script, notebook_paths=args.notebooks)
    if updated:
        print("Updated notebooks:", ", ".join(str(p) for p in updated))
    else:
        print("No changes needed; Synapse notebooks already synchronized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
