import ast
import json
import unittest
from pathlib import Path

from src.config import (
    BASE_DIR,
    REQUIRED_GOLD_DAILY_ARGO_COLUMNS,
    REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS,
    REQUIRED_GOLD_OD_ROUTE_COLUMNS,
    REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS,
    REQUIRED_RAW_TRIP_COLUMNS,
    REQUIRED_SILVER_COLUMNS,
)


def _extract_module_constants(py_path: Path) -> dict:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {
                "STORAGE_ACCOUNT",
                "CONTAINER",
                "BUSINESS_TIMEZONE",
                "REQUIRED_RAW_TRIP_COLUMNS",
                "REQUIRED_SILVER_COLUMNS",
                "REQUIRED_GOLD_DAILY_ARGO_COLUMNS",
                "REQUIRED_GOLD_OD_ROUTE_COLUMNS",
                "REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS",
                "REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS",
            }:
                env[name] = eval(compile(ast.Expression(node.value), str(py_path), "eval"), {}, env)
    return env


class TestSynapseArtifacts(unittest.TestCase):
    def test_pyspark_script_separated_silver_and_gold_contracts(self):
        pyspark_path = BASE_DIR / "synapse" / "pyspark_silver_gold.py"
        self.assertTrue(pyspark_path.exists())

        source = pyspark_path.read_text(encoding="utf-8")
        compile(source, str(pyspark_path), "exec")

        constants = _extract_module_constants(pyspark_path)
        self.assertEqual(constants["STORAGE_ACCOUNT"], "nyctaxil0224")
        self.assertEqual(constants["CONTAINER"], "nyc-taxi-data")
        self.assertEqual(constants["BUSINESS_TIMEZONE"], "America/New_York")
        self.assertEqual(constants["REQUIRED_RAW_TRIP_COLUMNS"], REQUIRED_RAW_TRIP_COLUMNS)
        self.assertEqual(constants["REQUIRED_SILVER_COLUMNS"], REQUIRED_SILVER_COLUMNS)
        self.assertEqual(constants["REQUIRED_GOLD_DAILY_ARGO_COLUMNS"], REQUIRED_GOLD_DAILY_ARGO_COLUMNS)
        self.assertEqual(constants["REQUIRED_GOLD_OD_ROUTE_COLUMNS"], REQUIRED_GOLD_OD_ROUTE_COLUMNS)
        self.assertEqual(
            constants["REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS"], REQUIRED_GOLD_ROUTE_DAILY_DEMAND_COLUMNS
        )
        self.assertEqual(constants["REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS"], REQUIRED_GOLD_HOURLY_DEMAND_COLUMNS)

        # Must have separated Silver & Gold entrypoints, zero Bronze aggregate bypass, zero monotonically_increasing_id
        self.assertIn("def run_silver(", source)
        self.assertIn("def run_gold(", source)
        self.assertNotIn("def run_all(", source)
        self.assertNotIn("BRONZE_AGG_", source)
        self.assertNotIn("daily_corporate_raw", source)
        self.assertNotIn("monotonically_increasing_id", source)

    def test_split_synapse_notebooks_valid_and_synced(self):
        silver_nb = BASE_DIR / "synapse" / "NB_NYCTAXI_SILVER.ipynb"
        gold_nb = BASE_DIR / "synapse" / "NB_NYCTAXI_GOLD.ipynb"
        self.assertTrue(silver_nb.exists())
        self.assertTrue(gold_nb.exists())
        self.assertFalse((BASE_DIR / "synapse" / "pyspark_silver_gold.ipynb").exists())

        for nb_path, expected_fn in ((silver_nb, "run_silver("), (gold_nb, "run_gold(")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 3)
            for idx, cell_src in enumerate(code_cells):
                compile(cell_src, f"{nb_path}#cell-{idx}", "exec")
            joined = "\n".join(code_cells)
            self.assertIn(expected_fn, joined)
            self.assertNotIn("BRONZE_AGG_", joined)
            self.assertNotIn("daily_corporate_raw", joined)
            self.assertNotIn("monotonically_increasing_id", joined)

        for aux_name in ("NB_NYCTAXI_BRONZE_GATE.ipynb", "NB_NYCTAXI_COMMIT_CURSOR.ipynb"):
            aux_nb_path = BASE_DIR / "synapse" / aux_name
            self.assertTrue(aux_nb_path.exists(), msg=f"Missing Synapse notebook: {aux_name}")
            aux_nb = json.loads(aux_nb_path.read_text(encoding="utf-8"))
            aux_cells = ["".join(c["source"]) for c in aux_nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(aux_cells), 2)
            for idx, cell_src in enumerate(aux_cells):
                compile(cell_src, f"{aux_nb_path}#cell-{idx}", "exec")

    def test_period_end_month_clamping(self):
        source = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_normalize_period_end"
        )
        ns = {"calendar": __import__("calendar")}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<ast>", "exec"), ns)
        norm = ns["_normalize_period_end"]
        self.assertEqual(norm("2024-02-31"), "2024-02-29")
        self.assertEqual(norm("2025-02-31"), "2025-02-28")
        self.assertEqual(norm("2024-04-31"), "2024-04-30")
        self.assertIsNone(norm(None))

    def test_serverless_sql_benchmark_targets_expected_paths(self):
        sql_path = BASE_DIR / "synapse" / "sql_rq1_benchmark.sql"
        self.assertTrue(sql_path.exists())
        sql_text = sql_path.read_text(encoding="utf-8")

        for expected in [
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/parquet/trips_enriched/*.parquet",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/delta/trips_enriched/",
            "vw_gold_daily_corporate_argo",
            "vw_gold_corporate_forecast",
            "vw_gold_od_route_summary",
            "vw_gold_route_daily_demand",
            "vw_gold_hourly_demand",
            "vw_gold_retraining_history",
            "vw_gold_model_diagnostics",
            "FORMAT = 'DELTA'",
            "FORMAT = 'PARQUET'",
        ]:
            self.assertIn(expected, sql_text)
        self.assertNotIn("anomaly_logs", sql_text)
        self.assertNotIn("FORMAT = 'CSV'", sql_text)
        self.assertNotIn("*.csv", sql_text)
        self.assertNotIn("*.json", sql_text)

    def test_bronze_tlc_paths_match_between_adf_bronze_gate_and_silver(self):
        ds_tlc = json.loads((BASE_DIR / "adf" / "dataset" / "DS_ADLS_BRONZE_TLC.json").read_text(encoding="utf-8"))
        loc = ds_tlc["properties"]["typeProperties"]["location"]
        self.assertIn("raw/tlc_trips/year=", loc["folderPath"]["value"])
        self.assertIn("/month=", loc["folderPath"]["value"])
        self.assertIn("yellow_tripdata_", loc["fileName"]["value"])

        pl = json.loads((BASE_DIR / "adf" / "pipeline" / "PL_NYCTAXI_DAILY_FORECAST.json").read_text(encoding="utf-8"))
        acts = {a["name"]: a for a in pl["properties"]["activities"]}
        tlc_loop = acts["BronzeLandingTLCParquet"]["typeProperties"]["activities"][0]
        self.assertEqual(tlc_loop["outputs"][0]["referenceName"], "DS_ADLS_BRONZE_TLC")
        gate_params = acts["BronzeVolumeGate"]["typeProperties"]["parameters"]
        self.assertIn("bronze_root", gate_params)
        self.assertIn("year", gate_params)

        bronze_gate_nb = json.loads(
            (BASE_DIR / "synapse" / "NB_NYCTAXI_BRONZE_GATE.ipynb").read_text(encoding="utf-8")
        )
        bronze_src = "\n".join("".join(c["source"]) for c in bronze_gate_nb["cells"] if c["cell_type"] == "code")
        self.assertIn("tlc_trips/year={int(year)}/month=*/yellow_tripdata_{int(year)}-*.parquet", bronze_src)
        self.assertNotIn('"{root}/tlc/yellow_tripdata_', bronze_src)
        self.assertIn("zones/zones_raw.json", bronze_src)
        self.assertIn("tlc_rows < int(min_bronze_source_rows)", bronze_src)

        silver_nb = json.loads((BASE_DIR / "synapse" / "NB_NYCTAXI_SILVER.ipynb").read_text(encoding="utf-8"))
        silver_src = "\n".join("".join(c["source"]) for c in silver_nb["cells"] if c["cell_type"] == "code")
        pyspark_src = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        for src in (silver_src, pyspark_src):
            self.assertIn("tlc_trips/year={year}/month=*/yellow_tripdata_*.parquet", src)
            self.assertIn("zones/zones_raw.json", src)


if __name__ == "__main__":
    unittest.main()
