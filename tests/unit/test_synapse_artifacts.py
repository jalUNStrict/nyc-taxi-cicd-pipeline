import ast
import json
import unittest
from pathlib import Path

from src.config import (
    BASE_DIR,
    ML_FEATURE_COLUMNS,
    POST_TRIP_LEAKAGE_COLUMNS,
    REQUIRED_GOLD_OD_ROUTE_COLUMNS,
    REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS,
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
                "REQUIRED_RAW_TRIP_COLUMNS",
                "REQUIRED_SILVER_COLUMNS",
                "POST_TRIP_LEAKAGE_COLUMNS",
                "ML_FEATURE_COLUMNS",
                "REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS",
                "REQUIRED_GOLD_OD_ROUTE_COLUMNS",
            }:
                env[name] = eval(compile(ast.Expression(node.value), str(py_path), "eval"), {}, env)
    return env


class TestSynapseArtifacts(unittest.TestCase):
    def test_pyspark_script_syntax_and_contract_sync(self):
        pyspark_path = BASE_DIR / "synapse" / "pyspark_silver_gold.py"
        self.assertTrue(pyspark_path.exists())

        source = pyspark_path.read_text(encoding="utf-8")
        compile(source, str(pyspark_path), "exec")

        constants = _extract_module_constants(pyspark_path)
        self.assertEqual(constants["STORAGE_ACCOUNT"], "nyctaxil0224")
        self.assertEqual(constants["CONTAINER"], "nyc-taxi-data")
        self.assertEqual(constants["REQUIRED_RAW_TRIP_COLUMNS"], REQUIRED_RAW_TRIP_COLUMNS)
        self.assertEqual(constants["REQUIRED_SILVER_COLUMNS"], REQUIRED_SILVER_COLUMNS)
        self.assertEqual(constants["REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS"], REQUIRED_GOLD_ZONE_SUMMARY_COLUMNS)
        self.assertEqual(constants["REQUIRED_GOLD_OD_ROUTE_COLUMNS"], REQUIRED_GOLD_OD_ROUTE_COLUMNS)

        # Seluruh 21 fitur Set C wajib sinkron 100% antara src.config dan Synapse Gold ML export
        synapse_cols = set(constants["ML_FEATURE_COLUMNS"])
        self.assertEqual(synapse_cols, set(ML_FEATURE_COLUMNS))

        # Pastikan Gold OD rute Synapse menghitung route_density_tier & membaca agregat populasi
        self.assertIn("route_density_tier", source)
        self.assertIn("BRONZE_AGG_DAILY_PATH", source)

        # Anti-leakage guarantee: ML features cannot contain target or post-trip/receipt leakage columns
        forbidden = set(POST_TRIP_LEAKAGE_COLUMNS) | {"fare_amount"}
        self.assertTrue(set(ML_FEATURE_COLUMNS).isdisjoint(forbidden))

        # Delta advanced features required by rubric (MERGE, OPTIMIZE, Time Travel)
        for token in [".merge(", "executeCompaction()", ".history()", "versionAsOf"]:
            self.assertIn(token, source)

    def test_pyspark_notebook_valid_and_run_all_defined(self):
        nb_path = BASE_DIR / "synapse" / "pyspark_silver_gold.ipynb"
        self.assertTrue(nb_path.exists())

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code_cells), 0)

        for idx, cell_src in enumerate(code_cells):
            compile(cell_src, f"{nb_path}#cell-{idx}", "exec")

        joined = "\n".join(code_cells)
        def_pos = joined.find("def run_all(")
        call_pos = joined.find("run_all(stop_session=False)")
        self.assertNotEqual(def_pos, -1, "Notebook must define def run_all()")
        self.assertGreater(call_pos, def_pos, "run_all() must be called after def run_all()")

        for token in [".merge(", "executeCompaction()", ".history()", "versionAsOf"]:
            self.assertIn(token, joined)

    def test_serverless_sql_benchmark_targets_expected_paths(self):
        sql_path = BASE_DIR / "synapse" / "sql_rq1_benchmark.sql"
        self.assertTrue(sql_path.exists())
        sql_text = sql_path.read_text(encoding="utf-8")

        for expected in [
            "vw_bronze_trips_csv",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/raw/trips_benchmark_csv/*.csv",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/parquet/trips_enriched/*.parquet",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/silver/delta/trips_enriched/",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/zone_summary/parquet/*.parquet",
            "nyctaxil0224.dfs.core.windows.net/nyc-taxi-data/gold/ml_features/*.parquet",
            "vw_gold_daily_corporate_argo",
            "vw_gold_corporate_forecast",
            "vw_gold_od_route_summary",
            "vw_gold_hourly_demand",
            "FORMAT = 'DELTA'",
            "FORMAT = 'PARQUET'",
        ]:
            self.assertIn(expected, sql_text)


if __name__ == "__main__":
    unittest.main()
