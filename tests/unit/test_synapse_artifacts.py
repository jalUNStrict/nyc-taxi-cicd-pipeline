import ast
import json
import tempfile
import unittest
from pathlib import Path

from synapse.deploy_notebooks import (
    HttpResponse,
    REQUIRED_NOTEBOOK_NAMES,
    deploy_notebooks,
    dry_run_notebooks,
    ipynb_to_synapse_notebook_resource,
    verify_deployed_notebooks,
)
from synapse.sync_notebooks import (
    SYNC_CELL_TAG,
    check_notebooks,
    find_sync_cell_index,
    write_notebooks,
)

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
        tlc_loop_acts = acts["BronzeLandingTLCParquet"]["typeProperties"]["activities"]
        self.assertEqual(len(tlc_loop_acts), 1)
        self.assertEqual(tlc_loop_acts[0]["outputs"][0]["referenceName"], "DS_ADLS_BRONZE_TLC")
        taxi_type_expr = tlc_loop_acts[0]["inputs"][0]["parameters"]["taxi_type"]
        self.assertIn("yellow", taxi_type_expr)
        self.assertIn("green", taxi_type_expr)
        self.assertEqual(tlc_loop_acts[0]["outputs"][0]["parameters"]["taxi_type"], taxi_type_expr)
        bronze_gate = acts["ExecuteBronzeGate"]["typeProperties"]["ifTrueActivities"][0]
        gate_params = bronze_gate["typeProperties"]["parameters"]
        self.assertIn("bronze_root", gate_params)
        self.assertIn("year", gate_params)
        self.assertIn("period_start", gate_params)
        self.assertIn("period_end", gate_params)

        bronze_gate_nb = json.loads(
            (BASE_DIR / "synapse" / "NB_NYCTAXI_BRONZE_GATE.ipynb").read_text(encoding="utf-8")
        )
        bronze_src = "\n".join("".join(c["source"]) for c in bronze_gate_nb["cells"] if c["cell_type"] == "code")
        self.assertIn("tlc_trips/year={int(year)}/month=*/yellow_tripdata_{int(year)}-*.parquet", bronze_src)
        self.assertIn("green_tripdata_", bronze_src)
        self.assertNotIn('"{root}/tlc/yellow_tripdata_', bronze_src)
        self.assertIn("zones/zones_raw.json", bronze_src)
        self.assertIn("tlc_rows < int(min_bronze_source_rows)", bronze_src)

        silver_nb = json.loads((BASE_DIR / "synapse" / "NB_NYCTAXI_SILVER.ipynb").read_text(encoding="utf-8"))
        silver_src = "\n".join("".join(c["source"]) for c in silver_nb["cells"] if c["cell_type"] == "code")
        pyspark_src = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        for src in (silver_src, pyspark_src):
            self.assertIn("tlc_trips/year={year}/month=*/yellow_tripdata_*.parquet", src)
            self.assertIn("zones/zones_raw.json", src)

    def test_synapse_notebooks_synced_via_stable_marker(self):
        self.assertEqual(check_notebooks(), [])

        pyspark_src = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        for nb_name in ("NB_NYCTAXI_SILVER.ipynb", "NB_NYCTAXI_GOLD.ipynb"):
            nb_path = BASE_DIR / "synapse" / nb_name
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            idx = find_sync_cell_index(nb, notebook_label=nb_name)
            cell_src = "".join(nb["cells"][idx]["source"])
            self.assertEqual(cell_src.strip(), pyspark_src.strip(), msg=f"{nb_name} cell[{idx}] out of sync")

    def test_sync_notebooks_write_check_and_marker_guards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            script_path = root / "pyspark_silver_gold.py"
            script_path.write_text("def run_silver():\n    return 'ok'\n", encoding="utf-8")

            nb_path = root / "NB_TEST.ipynb"
            nb_payload = {
                "cells": [
                    {"cell_type": "markdown", "metadata": {}, "source": ["# Header\n"]},
                    {"cell_type": "markdown", "metadata": {}, "source": ["# Extra cell shifting index\n"]},
                    {
                        "cell_type": "code",
                        "execution_count": 7,
                        "metadata": {"tags": ["parameters"]},
                        "outputs": [],
                        "source": ["x = 1\n"],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": 42,
                        "metadata": {"tags": [SYNC_CELL_TAG], "custom_key": "keep-me"},
                        "outputs": [{"output_type": "stream", "text": ["old"]}],
                        "source": ["stale = True\n"],
                    },
                ],
                "metadata": {
                    "kernelspec": {"display_name": "PySpark", "language": "python", "name": "synapse_pyspark"},
                    "language_info": {"name": "python", "version": "3.10"},
                },
                "nbformat": 4,
                "nbformat_minor": 4,
            }
            nb_path.write_text(json.dumps(nb_payload, indent=2) + "\n", encoding="utf-8")

            # Drift detected before write
            errors = check_notebooks(script_path=script_path, notebook_paths=[nb_path])
            self.assertEqual(len(errors), 1)
            self.assertIn("out of sync", errors[0])

            # Write updates tagged cell (at index 3, not hardcoded 2) and preserves metadata/execution_count
            updated = write_notebooks(script_path=script_path, notebook_paths=[nb_path])
            self.assertEqual(updated, [nb_path])
            self.assertEqual(check_notebooks(script_path=script_path, notebook_paths=[nb_path]), [])

            saved = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["metadata"], nb_payload["metadata"])
            self.assertEqual(saved["nbformat"], 4)
            self.assertEqual(saved["cells"][3]["execution_count"], 42)
            self.assertEqual(saved["cells"][3]["metadata"]["custom_key"], "keep-me")
            self.assertEqual(saved["cells"][3]["outputs"], nb_payload["cells"][3]["outputs"])

            # Missing or duplicate marker fails closed (never falls back to cell[2])
            saved["cells"][3]["metadata"]["tags"] = []
            with self.assertRaises(ValueError):
                find_sync_cell_index(saved, notebook_label="missing")
            saved["cells"][2]["metadata"]["tags"] = [SYNC_CELL_TAG]
            saved["cells"][3]["metadata"]["tags"] = [SYNC_CELL_TAG]
            with self.assertRaises(ValueError):
                find_sync_cell_index(saved, notebook_label="duplicate")

    def test_synapse_notebook_deployment_conversion_and_verification_mocks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            summaries = dry_run_notebooks(spark_pool="sparknyctaxi", output_dir=out_dir)
            self.assertEqual([s["name"] for s in summaries], list(REQUIRED_NOTEBOOK_NAMES))

            for name in REQUIRED_NOTEBOOK_NAMES:
                payload = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(payload["name"], name)
                props = payload["properties"]
                self.assertEqual(props["bigDataPool"]["referenceName"], "sparknyctaxi")
                self.assertEqual(props["bigDataPool"]["type"], "BigDataPoolReference")
                self.assertIn("sessionProperties", props)
                self.assertIn("kernelspec", props["metadata"])
                self.assertTrue(any("parameters" in (c.get("metadata", {}).get("tags") or []) for c in props["cells"]))

            silver_payload = ipynb_to_synapse_notebook_resource(
                BASE_DIR / "synapse" / "NB_NYCTAXI_SILVER.ipynb",
                spark_pool="sparknyctaxi",
            )
            self.assertTrue(
                any(
                    SYNC_CELL_TAG in (c.get("metadata", {}).get("tags") or [])
                    for c in silver_payload["properties"]["cells"]
                )
            )

            # Mocked REST API PUT + 202 LRO polling + GET list/show verification
            store: dict[str, dict] = {}
            poll_count = {"n": 0}

            def fake_put(url, headers=None, json=None, timeout=60):
                self.assertIn("api-version=2020-12-01", url)
                self.assertNotIn("If-Match", headers or {})
                nb_name = url.split("/notebooks/")[1].split("?")[0]
                store[nb_name] = json
                return HttpResponse(
                    status_code=202,
                    headers={"Operation-Location": f"https://syn-nyctaxi-ea.dev.azuresynapse.net/op/{nb_name}"},
                    text="{}",
                )

            def fake_get(url, headers=None, timeout=60):
                if "/op/" in url:
                    poll_count["n"] += 1
                    return HttpResponse(status_code=200, headers={}, text='{"status": "Succeeded"}')
                if "/notebooks?" in url:
                    return HttpResponse(
                        status_code=200,
                        headers={},
                        text=json.dumps({"value": [{"name": k} for k in sorted(store)]}),
                    )
                if "/notebooks/" in url:
                    nb_name = url.split("/notebooks/")[1].split("?")[0]
                    return HttpResponse(status_code=200, headers={}, text=json.dumps(store[nb_name]))
                return HttpResponse(status_code=404, headers={}, text="{}")

            deployed = deploy_notebooks(
                workspace_name="syn-nyctaxi-ea",
                spark_pool="sparknyctaxi",
                token_provider=lambda: "mock-token",
                http_put=fake_put,
                http_get=fake_get,
            )
            self.assertEqual(len(deployed), 4)
            self.assertEqual(poll_count["n"], 4)

            verified = verify_deployed_notebooks(
                workspace_name="syn-nyctaxi-ea",
                spark_pool="sparknyctaxi",
                token_provider=lambda: "mock-token",
                http_get=fake_get,
            )
            self.assertEqual(len(verified), 4)
            self.assertTrue(all(v["verified"] for v in verified))

            # Fail verification if Spark pool mismatches
            store["NB_NYCTAXI_GOLD"]["properties"]["bigDataPool"]["referenceName"] = "wrongpool"
            with self.assertRaises(RuntimeError):
                verify_deployed_notebooks(
                    workspace_name="syn-nyctaxi-ea",
                    spark_pool="sparknyctaxi",
                    token_provider=lambda: "mock-token",
                    http_get=fake_get,
                )

    def test_synapse_http_error_diagnosis_and_secret_redaction(self):
        cases = [
            (401, {}, "401 Unauthorized", "Entra"),
            (403, {}, "403 Forbidden", "Synapse Artifact Publisher"),
            (404, {}, "404 Not Found", "tidak ditemukan"),
            (409, {}, "409 Conflict", "concurrent"),
            (429, {"Retry-After": "15"}, "429 Too Many Requests", "Retry-After=15s"),
            (503, {}, "503 Server Error", "gangguan internal"),
        ]
        for code, extra_headers, expected_label, expected_hint in cases:
            calls = {"put": 0}

            def failing_put(url, headers=None, json=None, timeout=60, _code=code, _eh=extra_headers):
                calls["put"] += 1
                hdrs = {"x-ms-request-id": "req-corr-123", **_eh}
                body = '{"error":{"message":"Failure with Bearer secret_tok_999"}}'
                return HttpResponse(status_code=_code, headers=hdrs, text=body)

            with self.assertRaises(RuntimeError) as ctx:
                deploy_notebooks(
                    workspace_name="syn-nyctaxi-ea",
                    spark_pool="sparknyctaxi",
                    notebook_names=("NB_NYCTAXI_BRONZE_GATE",),
                    token_provider=lambda: "super-secret-token-xyz",
                    http_put=failing_put,
                    max_attempts=3,
                    sleep_fn=lambda _: None,
                )
            msg = str(ctx.exception)
            expected_attempts = 3 if code in (429, 503) else 1
            self.assertEqual(
                calls["put"],
                expected_attempts,
                msg=f"Unexpected retry count for HTTP {code}",
            )
            self.assertIn(expected_label, msg)
            self.assertIn(expected_hint, msg)
            self.assertIn("request_id=req-corr-123", msg)
            self.assertNotIn("super-secret-token-xyz", msg)
            self.assertNotIn("secret_tok_999", msg)
            self.assertIn("Bearer [REDACTED]", msg)

    def test_synapse_location_lro_waits_for_202_updating_to_200(self):
        polls = {"n": 0}

        def fake_put(url, headers=None, json=None, timeout=60):
            return HttpResponse(
                status_code=202,
                headers={
                    "location": "https://syn-nyctaxi-ea.dev.azuresynapse.net/notebookOperationResults/op-1",
                    "retry-after": "0",
                },
                text='{"state":"Updating","operationId":"op-1"}',
            )

        def fake_get(url, headers=None, timeout=60):
            if "notebookOperationResults" in url:
                polls["n"] += 1
                if polls["n"] == 1:
                    return HttpResponse(
                        status_code=202,
                        headers={"retry-after": "0"},
                        text='{"state":"Updating","operationId":"op-1"}',
                    )
                return HttpResponse(
                    status_code=200,
                    headers={},
                    text='{"name":"NB_NYCTAXI_BRONZE_GATE","properties":{"cells":[]}}',
                )
            return HttpResponse(status_code=404, headers={}, text="{}")

        deployed = deploy_notebooks(
            workspace_name="syn-nyctaxi-ea",
            spark_pool="sparknyctaxi",
            notebook_names=("NB_NYCTAXI_BRONZE_GATE",),
            token_provider=lambda: "mock-token",
            http_put=fake_put,
            http_get=fake_get,
        )
        self.assertEqual(len(deployed), 1)
        self.assertEqual(polls["n"], 2)

    def test_per_file_bronze_schema_normalization_and_balanced_union(self):
        import re as _re

        source = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        self.assertIn("def _read_canonical_bronze_parquet_glob(", source)
        self.assertIn("def _normalize_raw_trip_df(", source)
        self.assertIn("def _union_balanced(", source)
        self.assertIn('_read_canonical_bronze_parquet_glob(\n            spark_sess,\n            tlc_glob,', source)

        tree = ast.parse(source)
        wanted = {"_union_balanced", "_normalize_raw_trip_df", "_read_canonical_bronze_parquet_glob"}
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        self.assertEqual(len(fns), 3)

        class _FakeCol:
            def __init__(self, expr: str):
                self.expr = expr

            def cast(self, t: str):
                return _FakeCol(f"{self.expr}::{t}")

            def alias(self, name: str):
                return _FakeCol(f"{self.expr}->{name}")

        class _FakeF:
            col = staticmethod(lambda c: _FakeCol(c))
            lit = staticmethod(lambda v: _FakeCol(repr(v)))

        class _FakeDF:
            def __init__(self, cols, tag="df"):
                self.columns = list(cols)
                self.tag = tag
                self.selected = None
                self.unions = []

            def toDF(self, *cols):
                return _FakeDF(cols, tag=self.tag)

            def withColumn(self, name, _col):
                cols = list(self.columns)
                if name not in cols:
                    cols.append(name)
                return _FakeDF(cols, tag=self.tag)

            def select(self, *cols):
                df = _FakeDF([c.expr for c in cols], tag=self.tag)
                df.selected = [c.expr for c in cols]
                return df

            def union(self, other):
                merged = _FakeDF(self.columns, tag=f"({self.tag}+{other.tag})")
                return merged

        class _FakeStatus:
            def __init__(self, uri):
                self._u = uri

            def getPath(self):
                return self

            def toString(self):
                return self._u

        class _FakeFS:
            def globStatus(self, jpath):
                if "tlc_green_trips" in jpath.uri:
                    return [
                        _FakeStatus(
                            "abfss://c@a/raw/tlc_green_trips/year=2022/month=01/green_tripdata_2022-01.parquet"
                        ),
                        _FakeStatus(
                            "abfss://c@a/raw/tlc_green_trips/year=2026/month=01/green_tripdata_2026-01.parquet"
                        ),
                    ]
                return [
                    _FakeStatus("abfss://c@a/raw/tlc_trips/year=2022/month=01/yellow_tripdata_2022-01.parquet"),
                    _FakeStatus("abfss://c@a/raw/tlc_trips/year=2025/month=05/yellow_tripdata_2025-05.parquet"),
                    _FakeStatus("abfss://c@a/raw/tlc_trips/year=2026/month=01/yellow_tripdata_2026-01.parquet"),
                ]

        class _FakePath:
            def __init__(self, uri):
                self.uri = uri

            def getFileSystem(self, _conf):
                return _FakeFS()

        class _FakeSpark:
            def __init__(self):
                self.read_uris = []
                fs_mod = type("_FSMod", (), {"Path": _FakePath})
                hd = type("_Hd", (), {"fs": fs_mod})
                ap = type("_Ap", (), {"hadoop": hd})
                org = type("_Org", (), {"apache": ap})
                self._jvm = type("_JVM", (), {"org": org})()
                self._jsc = type("_JSC", (), {"hadoopConfiguration": lambda _self: None})()
                self.read = self

            def parquet(self, uri):
                self.read_uris.append(uri)
                if "green_tripdata" in uri:
                    cols = [
                        "VendorID", "lpep_pickup_datetime", "lpep_dropoff_datetime",
                        "passenger_count", "trip_distance", "RatecodeID", "store_and_fwd_flag",
                        "PULocationID", "DOLocationID", "payment_type", "fare_amount", "extra",
                        "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge",
                        "total_amount", "congestion_surcharge",
                    ]
                else:
                    cols = [
                        "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
                        "passenger_count", "trip_distance", "RatecodeID", "store_and_fwd_flag",
                        "PULocationID", "DOLocationID", "payment_type", "fare_amount", "extra",
                        "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge",
                        "total_amount", "congestion_surcharge", "Airport_fee", "cbd_congestion_fee",
                    ]
                return _FakeDF(cols, tag=uri.rsplit("/", 1)[-1])

        raw_aliases = {
            "vendor_id": "vendorid",
            "pu_location_id": "pulocationid",
            "do_location_id": "dolocationid",
            "pickup_datetime": "tpep_pickup_datetime",
            "dropoff_datetime": "tpep_dropoff_datetime",
            "lpep_pickup_datetime": "tpep_pickup_datetime",
            "lpep_dropoff_datetime": "tpep_dropoff_datetime",
        }
        ns = {
            "DataFrame": _FakeDF,
            "SparkSession": _FakeSpark,
            "F": _FakeF,
            "re": _re,
            "RAW_COLUMN_ALIASES": raw_aliases,
            "REQUIRED_RAW_TRIP_COLUMNS": REQUIRED_RAW_TRIP_COLUMNS,
        }
        exec(compile(ast.Module(body=fns, type_ignores=[]), "<ast>", "exec"), ns)

        sp = _FakeSpark()
        df_y = ns["_read_canonical_bronze_parquet_glob"](
            sp,
            "abfss://c@a/raw/tlc_trips/year=*/month=*/yellow_tripdata_*.parquet",
            taxi_type="yellow",
            allowed_years=[2022, 2023, 2024, 2025],
            required=True,
        )
        # 2026 partition excluded when allowed_years=2022..2025
        self.assertEqual(len(sp.read_uris), 2)
        self.assertIn("vendorid::double::long->vendorid", df_y.columns)
        self.assertIn("passenger_count::double->passenger_count", df_y.columns)
        self.assertIn("airport_fee::double->airport_fee", df_y.columns)
        self.assertNotIn("cbd_congestion_fee", " ".join(df_y.columns))

        sp_g = _FakeSpark()
        df_g = ns["_read_canonical_bronze_parquet_glob"](
            sp_g,
            "abfss://c@a/raw/tlc_green_trips/year=*/month=*/green_tripdata_*.parquet",
            taxi_type="green",
            allowed_years=[2022, 2023, 2024, 2025],
            required=False,
        )
        self.assertEqual(len(sp_g.read_uris), 1)
        self.assertEqual(df_y.columns[:19], df_g.columns[:19])
        self.assertIn("'yellow'::string->taxi_type", df_y.columns)
        self.assertIn("'green'::string->taxi_type", df_g.columns)


if __name__ == "__main__":
    unittest.main()
