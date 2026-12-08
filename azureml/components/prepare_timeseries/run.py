from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.forecast_corporate import (
    compute_data_signature,
    evaluate_retraining_gate,
    load_registry_state,
    prepare_daily_panel,
)


def _read_parquet_input(input_path: Path) -> pd.DataFrame:
    if input_path.is_file():
        return pd.read_parquet(input_path)
    parts = sorted(input_path.rglob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet files found under {input_path}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-timeseries-input", required=True)
    parser.add_argument("--registry-state-input", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--actual-pipeline-run-id", default="")
    parser.add_argument("--output-run-path", default="")
    parser.add_argument("--data-watermark", required=True)
    parser.add_argument("--data-mode", default="production")
    parser.add_argument("--prepared-output", required=True)
    args = parser.parse_args()

    out_dir = Path(args.prepared_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_daily = _read_parquet_input(Path(args.gold_timeseries_input))
    # Keep the observed rows here: the data signature must identify real data, not synthetic
    # zero rows. Gap filling happens in train_and_evaluate_gru, which owns window building.
    panel = prepare_daily_panel(df_daily)
    data_sig = compute_data_signature(panel)

    reg_path = Path(args.registry_state_input) / "registry_state.json" if args.registry_state_input else Path("missing")
    reg_state = load_registry_state(reg_path)
    gate = evaluate_retraining_gate(
        registry_state=reg_state,
        run_id=args.run_id,
        data_signature=data_sig,
        data_watermark=args.data_watermark,
    )

    panel.to_parquet(out_dir / "panel.parquet", index=False)
    (out_dir / "registry_state.json").write_text(json.dumps(reg_state, indent=2), encoding="utf-8")
    (out_dir / "gate_decision.json").write_text(
        json.dumps(
            {
                **gate,
                "run_id": args.run_id,
                "actual_pipeline_run_id": args.actual_pipeline_run_id,
                "output_run_path": args.output_run_path,
                "data_signature": data_sig,
                "data_watermark": args.data_watermark,
                "data_mode": args.data_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
