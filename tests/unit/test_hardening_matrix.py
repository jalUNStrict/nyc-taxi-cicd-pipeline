import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from src.config import BASE_DIR


def _install_azure_functions_stub():
    try:
        import azure as azure_pkg
    except ImportError:
        azure_pkg = types.ModuleType("azure")
        azure_pkg.__path__ = []
        sys.modules["azure"] = azure_pkg

    if "azure.functions" not in sys.modules:
        func_mod = types.ModuleType("azure.functions")

        class _AuthLevel:
            ANONYMOUS = "anonymous"

        class _HttpResponse:
            def __init__(self, body="", status_code=200, mimetype="application/json", headers=None):
                self._body = body
                self.status_code = status_code
                self.mimetype = mimetype
                self.headers = headers or {}

            def get_body(self):
                return self._body.encode("utf-8") if isinstance(self._body, str) else self._body

        class _FunctionApp:
            def __init__(self, http_auth_level=None):
                self.http_auth_level = http_auth_level

            def route(self, **kwargs):
                def _decorator(fn):
                    return fn

                return _decorator

        func_mod.AuthLevel = _AuthLevel
        func_mod.HttpRequest = MagicMock
        func_mod.HttpResponse = _HttpResponse
        func_mod.FunctionApp = _FunctionApp
        azure_pkg.functions = func_mod
        sys.modules["azure.functions"] = func_mod


class TestTechnicalHardeningMatrix(unittest.TestCase):
    def test_azure_function_snapshot_serving_and_no_predict(self):
        _install_azure_functions_stub()
        import azure_function.function_app as fa

        self.assertFalse(hasattr(fa, "predict_anomaly"))
        self.assertFalse((BASE_DIR / "azure_function" / "scoring_core.py").exists())

        with tempfile.TemporaryDirectory() as tmpdir:
            pub_dir = Path(tmpdir)
            snap = {
                "generated_at_utc": "2026-12-06T00:00:00Z",
                "run_id": "run-hardening-1",
                "data_watermark": "2024-09",
                "data_mode": "historical_replay",
                "date_range": {"start": "2024-01-01", "end": "2024-09-30", "total_days": 274},
                "model": {
                    "name": "nyc_taxi_daily_gru",
                    "production_version": "v1.1",
                    "retraining_count": 1,
                },
                "forecast_horizon_days": 14,
                "vendor_summary": [{"vendorid": 1, "vendor_name": "CMT"}],
                "forecasts": [
                    {
                        "forecast_date": "2024-10-01",
                        "vendorid": 1,
                        "vendor_name": "CMT",
                        "daily_income_usd": 1000.0,
                        "daily_trip_orders": 50,
                        "daily_passengers": 65,
                        "daily_km": 210.0,
                    }
                ],
                "forecast_series": [],
                "metrics": {"mae": 10.0, "rmse": 12.0, "wape": 2.5},
                "diagnostics": {"residual_histogram": {}},
                "routes": {
                    "classification_type": "historical_ranking",
                    "top_routes_rame": [{"pu_zone": "Times Sq", "do_zone": "Union Sq", "trip_count": 500}],
                    "top_routes_sepi": [{"pu_zone": "A", "do_zone": "B", "trip_count": 2}],
                },
                "hourly_passenger_profile": [
                    {"pickup_hour": 8, "is_weekend": 0, "trip_orders": 100, "total_passengers": 130}
                ],
                "retraining_history": [],
            }
            (pub_dir / "analytics_snapshot.json").write_text(json.dumps(snap), encoding="utf-8")
            (pub_dir / "latest.json").write_text(
                json.dumps({"run_id": "run-hardening-1", "snapshot_blob": "analytics_snapshot.json"}),
                encoding="utf-8",
            )

            old_local = os.environ.get("LOCAL_PUBLISHED_DIR")
            os.environ["LOCAL_PUBLISHED_DIR"] = str(pub_dir)
            fa._RUNTIME_CACHE["loaded"] = False
            try:
                req = MagicMock()
                req.method = "GET"
                req.params = {}

                h_resp = fa.health_check(req)
                self.assertEqual(h_resp.status_code, 200)
                h_body = json.loads(h_resp.get_body().decode("utf-8"))
                self.assertTrue(h_body["snapshot_ready"])
                self.assertEqual(h_body["production_model_version"], "v1.1")
                self.assertEqual(h_body["retraining_count"], 1)

                rd_resp = fa.readiness_check(req)
                self.assertEqual(rd_resp.status_code, 200)
                rd_body = json.loads(rd_resp.get_body().decode("utf-8"))
                self.assertTrue(rd_body["snapshot_ready"])

                f_resp = fa.get_forecast(req)
                self.assertEqual(f_resp.status_code, 200)
                f_body = json.loads(f_resp.get_body().decode("utf-8"))
                self.assertEqual(len(f_body["forecasts"]), 1)

                r_resp = fa.get_routes(req)
                self.assertEqual(r_resp.status_code, 200)
                r_body = json.loads(r_resp.get_body().decode("utf-8"))
                self.assertEqual(r_body["classification_type"], "historical_ranking")

                d_resp = fa.get_demand(req)
                self.assertEqual(d_resp.status_code, 200)
                d_body = json.loads(d_resp.get_body().decode("utf-8"))
                self.assertEqual(len(d_body["hourly_passenger_profile"]), 1)

                # Simulate pre-ADF state (no published snapshot yet): /health stays 200, /ready returns 503
                (pub_dir / "latest.json").unlink()
                (pub_dir / "analytics_snapshot.json").unlink()
                fa._RUNTIME_CACHE["loaded"] = False
                h_empty = fa.health_check(req)
                self.assertEqual(h_empty.status_code, 200)
                self.assertFalse(json.loads(h_empty.get_body().decode("utf-8"))["snapshot_ready"])
                rd_empty = fa.readiness_check(req)
                self.assertEqual(rd_empty.status_code, 503)
                self.assertFalse(json.loads(rd_empty.get_body().decode("utf-8"))["snapshot_ready"])
            finally:
                if old_local is None:
                    os.environ.pop("LOCAL_PUBLISHED_DIR", None)
                else:
                    os.environ["LOCAL_PUBLISHED_DIR"] = old_local

    def test_adf_pipeline_and_single_schedule_trigger_contracts(self):
        trig_path = BASE_DIR / "adf" / "trigger" / "trigger_adf.json"
        trig = json.loads(trig_path.read_text(encoding="utf-8"))
        self.assertEqual(trig["properties"]["type"], "ScheduleTrigger")
        self.assertEqual(trig["properties"]["runtimeState"], "Stopped")
        self.assertEqual(
            trig["properties"]["pipelines"][0]["pipelineReference"]["referenceName"],
            "PL_NYCTAXI_DAILY_FORECAST",
        )

        pl = json.loads((BASE_DIR / "adf" / "pipeline" / "PL_NYCTAXI_DAILY_FORECAST.json").read_text(encoding="utf-8"))
        self.assertEqual(pl["properties"]["concurrency"], 1)
        activities = {a["name"]: a for a in pl["properties"]["activities"]}

        # Mandatory sequential barrier checks
        self.assertIn("ExecuteBronzeGate", activities["ExecuteSilverStage"]["dependsOn"][0]["activity"])
        self.assertIn(
            "BronzeVolumeGate",
            [a["name"] for a in activities["ExecuteBronzeGate"]["typeProperties"]["ifTrueActivities"]],
        )
        self.assertIn(
            "Run_NB_NYCTAXI_SILVER",
            [a["name"] for a in activities["ExecuteSilverStage"]["typeProperties"]["ifTrueActivities"]],
        )
        self.assertIn("SilverQualityGate", activities["ExecuteGoldStage"]["dependsOn"][0]["activity"])
        self.assertIn(
            "Run_NB_NYCTAXI_GOLD",
            [a["name"] for a in activities["ExecuteGoldStage"]["typeProperties"]["ifTrueActivities"]],
        )
        self.assertIn("GoldQualityGate", activities["SetAMLOutputId"]["dependsOn"][0]["activity"])
        self.assertIn("Wait_For_AML_Job", activities["VerifyAMLJobCompleted"]["dependsOn"][0]["activity"])
        self.assertIn(
            "VerifyAMLJobCompleted", activities["Copy_AML_Output_To_ADLS_Staging"]["dependsOn"][0]["activity"]
        )
        self.assertIn(
            "Validate_Forecast_Output", activities["Publish_Atomic_Snapshot_Pointer"]["dependsOn"][0]["activity"]
        )
        self.assertIn("Publish_Atomic_Snapshot_Pointer", activities["Commit_Replay_Cursor"]["dependsOn"][0]["activity"])

        # AML Web Activity explicit URI + literal inputs
        submit_inner = {
            a["name"]: a
            for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }
        aml_body_expr = submit_inner["Invoke_AML_Batch_Endpoint"]["typeProperties"]["body"]["value"]
        self.assertIn("InputData", aml_body_expr)
        self.assertIn("OutputData", aml_body_expr)
        self.assertIn("JobInputType", aml_body_expr)
        self.assertIn("JobOutputType", aml_body_expr)
        self.assertIn("UriFolder", aml_body_expr)
        self.assertIn("Literal", aml_body_expr)
        self.assertIn("gold_timeseries_input", aml_body_expr)
        self.assertIn("azureml://datastores/adls_nyctaxi/paths/gold/ml_timeseries_input/run_id=", aml_body_expr)
        self.assertIn("data_watermark", aml_body_expr)
        self.assertIn("workspaceblobstore", aml_body_expr)

    def test_azureml_yaml_definitions_valid(self):
        for rel in (
            "azureml/environment/env.yml",
            "azureml/components/prepare_timeseries/component.yml",
            "azureml/components/train_gru/component.yml",
            "azureml/components/evaluate_register/component.yml",
            "azureml/components/generate_forecast/component.yml",
            "azureml/pipeline.yml",
            "azureml/pipeline_component.yml",
            "azureml/batch_endpoint.yml",
            "azureml/deployment.yml",
        ):
            parsed = yaml.safe_load((BASE_DIR / rel).read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, msg=f"Invalid YAML: {rel}")

        pipeline_cfg = yaml.safe_load((BASE_DIR / "azureml" / "pipeline.yml").read_text(encoding="utf-8"))
        for req_input in ("gold_timeseries_input", "run_id", "data_watermark", "data_mode", "horizon_days"):
            self.assertIn(req_input, pipeline_cfg["inputs"])

    def test_pipeline_job_and_batch_component_stay_in_sync(self):
        """A batch deployment needs a pipelineComponent, not a pipelineJob, and the two DAGs
        must not drift apart: deployment.yml points at the component, pipeline.yml stays the
        manual-run job, and every step/component path must match."""
        job = yaml.safe_load((BASE_DIR / "azureml" / "pipeline.yml").read_text(encoding="utf-8"))
        comp = yaml.safe_load((BASE_DIR / "azureml" / "pipeline_component.yml").read_text(encoding="utf-8"))
        deploy = yaml.safe_load((BASE_DIR / "azureml" / "deployment.yml").read_text(encoding="utf-8"))

        self.assertIn("pipelineJob.schema.json", job["$schema"])
        self.assertIn("pipelineComponent.schema.json", comp["$schema"])
        self.assertEqual(deploy["component"], "pipeline_component.yml")

        for req_input in ("gold_timeseries_input", "run_id", "data_watermark", "data_mode", "horizon_days"):
            self.assertIn(req_input, comp["inputs"])
            # Component inputs are supplied by the caller; hard-coded paths would make the
            # endpoint ignore ADF's gold_timeseries_input.
            self.assertNotIn("path", comp["inputs"][req_input])

        self.assertEqual(sorted(job["jobs"]), sorted(comp["jobs"]))
        for step, job_step in job["jobs"].items():
            self.assertEqual(job_step["component"], comp["jobs"][step]["component"], msg=f"step drift: {step}")
        self.assertIn("forecast_output", comp["outputs"])

    def test_release_observability_and_scale_to_zero_contract(self):
        ci_workflow = (BASE_DIR / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        deploy_workflow = (BASE_DIR / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")

        self.assertIn("release_id", ci_workflow)
        self.assertIn("retention-days: 90", ci_workflow)
        self.assertIn("download-artifact@", deploy_workflow)
        self.assertIn("Verify build manifest commit", deploy_workflow)
        self.assertIn("actions: read", deploy_workflow)
        self.assertIn("azure/login@", deploy_workflow)
        self.assertNotIn("azure/login@v", deploy_workflow)
        self.assertIn("deployment-manifest.json", deploy_workflow)
        self.assertIn("GITHUB_STEP_SUMMARY", deploy_workflow)

        compute = yaml.safe_load(
            (BASE_DIR / "azureml" / "compute" / "cpu-cluster.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(compute["name"], "cpu-cluster-nyctaxi")
        self.assertEqual(compute["type"], "amlcompute")
        self.assertEqual(compute["min_instances"], 0)
        self.assertGreater(compute["max_instances"], compute["min_instances"])
        self.assertGreater(compute["idle_time_before_scale_down"], 0)
        self.assertEqual((compute.get("identity") or {}).get("type"), "system_assigned")

        adls_ds = yaml.safe_load((BASE_DIR / "azureml" / "datastore_adls.yml").read_text(encoding="utf-8"))
        self.assertEqual(adls_ds["name"], "adls_nyctaxi")
        self.assertEqual(adls_ds["type"], "azure_data_lake_gen2")
        self.assertEqual(adls_ds["account_name"], "nyctaxil0224")
        self.assertEqual(adls_ds["filesystem"], "nyc-taxi-data")
        self.assertNotIn("service_data_access_auth_identity", adls_ds)
        self.assertNotIn("credentials", adls_ds)
        self.assertIn("WorkspaceSystemAssignedIdentity", deploy_workflow)

        ls_aml_blob = json.loads(
            (BASE_DIR / "adf" / "linked_service" / "LS_AML_WORKSPACEBLOB.json").read_text(encoding="utf-8")
        )["properties"]["typeProperties"]
        self.assertEqual(ls_aml_blob["accountKind"], "StorageV2")
        self.assertNotIn("accountKey", ls_aml_blob)
        self.assertNotIn("connectionString", ls_aml_blob)
        self.assertNotIn("sasUri", ls_aml_blob)
        self.assertNotEqual(ls_aml_blob.get("authenticationType"), "ManagedServiceIdentity")
        self.assertEqual(
            ls_aml_blob["serviceEndpoint"],
            "https://{{AML_WORKSPACE_STORAGE_ACCOUNT}}.blob.core.windows.net",
        )
        self.assertIn("AML_WORKSPACE_STORAGE_ACCOUNT", deploy_workflow)
        self.assertIn("az ml datastore show", deploy_workflow)
        self.assertIn("az ml datastore create", deploy_workflow)
        self.assertIn("Missing required GitHub variable AZURE_DATA_FACTORY_NAME", deploy_workflow)
        self.assertIn("pytest tests/integration", ci_workflow)

    def test_function_security_contract(self):
        function_app = (BASE_DIR / "azure_function" / "function_app.py").read_text(encoding="utf-8")
        self.assertIn('WEB_UI_ORIGIN', function_app)
        self.assertNotIn('req.params.get("token")', function_app)
        self.assertNotIn('Access-Control-Allow-Origin": "*"', function_app)
        self.assertNotIn("Gagal membaca dataset {dataset}: {exc}", function_app)

    def test_dependency_separation_and_legacy_removal(self):
        func_reqs = (BASE_DIR / "azure_function" / "requirements.txt").read_text(encoding="utf-8").lower()
        for forbidden in ("scikit-learn", "xgboost", "torch", "scipy"):
            self.assertNotIn(forbidden, func_reqs)

        ml_reqs = (BASE_DIR / "ml" / "requirements-ml.txt").read_text(encoding="utf-8").lower()
        for required in ("torch", "mlflow", "azureml-mlflow"):
            self.assertIn(required, ml_reqs)

        for legacy_path in (
            "ml/batch_score.py",
            "ml/train_retrain.py",
            "azure_function/scoring_core.py",
            ".github/workflows/ci-cd-demo.yml",
            "tests/unit/test_anomaly_scoring.py",
        ):
            self.assertFalse((BASE_DIR / legacy_path).exists(), msg=f"Legacy file still exists: {legacy_path}")

        ci_wf = (BASE_DIR / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        deploy_wf = (BASE_DIR / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        self.assertNotIn("schedule:", ci_wf)
        self.assertNotIn("schedule:", deploy_wf)
        self.assertNotIn('"/predict"', deploy_wf)
        self.assertNotIn("'/predict'", deploy_wf)

        ui_html = (BASE_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("/predict", ui_html)
        self.assertNotIn("Cek Struk", ui_html)

    def test_stage2_cicd_synapse_function_webui_and_deploy_order(self):
        ci_wf = (BASE_DIR / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        deploy_wf = (BASE_DIR / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")

        self.assertIn("synapse/sync_notebooks.py --check", ci_wf)
        self.assertIn("synapse/deploy_notebooks.py --dry-run", ci_wf)
        self.assertIn("local.settings.json", ci_wf)

        self.assertIn("synapse/deploy_notebooks.py", deploy_wf)
        self.assertIn("properties.defaultHostName", deploy_wf)
        self.assertNotIn("WEBSITE_RUN_FROM_PACKAGE=", deploy_wf)
        self.assertIn("WEB_UI_ORIGIN", deploy_wf)
        self.assertIn("primaryEndpoints.web", deploy_wf)
        self.assertNotIn("service-properties show", deploy_wf)
        self.assertNotIn("($web)", deploy_wf)
        self.assertNotIn("if: env.UI_STORAGE_ACCOUNT != ''", deploy_wf)
        self.assertIn('UI_STORAGE_ACCOUNT" != "projectnyctaxi9140"', deploy_wf)
        self.assertIn("RESOLVED_WEB_UI_ORIGIN", deploy_wf)
        self.assertNotIn("WEB_UI_ORIGIN_VAR", deploy_wf)
        self.assertIn("actions/setup-python@", deploy_wf)
        self.assertNotIn("python3", deploy_wf)
        self.assertIn("PYTHON=.venv/bin/python", ci_wf)
        self.assertIn("bash ./adf/deploy.sh", ci_wf)
        self.assertIn("START_TRIGGER=0 PYTHON=python bash ./adf/deploy.sh", deploy_wf)

        ordered_markers = [
            "az ml datastore create",
            "az ml compute create",
            "az ml environment create",
            "az ml component create",
            "az ml batch-endpoint create",
            "synapse/deploy_notebooks.py",
            "az functionapp deployment source config-zip",
            "az storage blob upload-batch",
            "START_TRIGGER=0 PYTHON=python bash ./adf/deploy.sh",
            "Verify Deployed Live Resources",
        ]
        positions = [deploy_wf.index(m) for m in ordered_markers]
        self.assertEqual(positions, sorted(positions), msg="Deployment steps in deploy.yml are out of order")

        ui_html = (BASE_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("func-nyctaxi-predict-g8eyhyefbwhgd2dz.indonesiacentral-01.azurewebsites.net/api", ui_html)
        self.assertIn("horizon30Btn", ui_html)
        self.assertIn("xgboost", ui_html)
        self.assertIn("nycMap", ui_html)
        self.assertIn("selectRouteOnMap", ui_html)
        self.assertNotIn("BULK_AUTH_SECRET", ui_html)
        import re as _re
        self.assertEqual(
            len(_re.findall(r'<input id="apiBaseInput" type="text" value="[^"]*"', ui_html)),
            1,
        )
        self.assertTrue((BASE_DIR / "infra" / "main.bicep").exists())

    def test_streaming_bulk_export_and_rate_limiting(self):
        import pandas as pd
        _install_azure_functions_stub()
        import azure_function.function_app as fa
        from azure_function.auth_token import (
            SlidingWindowRateLimiter,
            issue_access_token,
            revoke_token_jti,
            verify_access_token,
        )

        # 1. Verify rate limiter + token revocation
        lim = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        self.assertEqual(lim.allow("1.2.3.4", now_mono=100.0)[0], True)
        self.assertEqual(lim.allow("1.2.3.4", now_mono=101.0)[0], True)
        blocked, retry = lim.allow("1.2.3.4", now_mono=102.0)
        self.assertFalse(blocked)
        self.assertGreaterEqual(retry, 1)

        tok, claims = issue_access_token("Tester", "tester@example.com", secret="unit-secret")
        self.assertEqual(verify_access_token(tok, secret="unit-secret")["email"], "tester@example.com")
        revoke_token_jti(claims["jti"], claims["exp"])
        with self.assertRaises(PermissionError):
            verify_access_token(tok, secret="unit-secret")

        # 2. Verify multi-part Parquet slice reads accurately across file boundaries
        with tempfile.TemporaryDirectory() as tmpdir:
            gold_dir = Path(tmpdir)
            ds_dir = gold_dir / "daily_corporate_argo"
            ds_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"id": i} for i in range(5)]).to_parquet(ds_dir / "part-000.parquet", index=False)
            pd.DataFrame([{"id": i} for i in range(5, 11)]).to_parquet(ds_dir / "part-001.parquet", index=False)
            old_gold = os.environ.get("LOCAL_GOLD_DIR")
            os.environ["LOCAL_GOLD_DIR"] = str(gold_dir)
            try:
                df_slice, total = fa._read_bulk_parquet_slice("gold/daily_corporate_argo/", offset=3, limit=5)
                self.assertEqual(total, 11)
                self.assertEqual(df_slice["id"].tolist(), [3, 4, 5, 6, 7])
            finally:
                if old_gold is None:
                    os.environ.pop("LOCAL_GOLD_DIR", None)
                else:
                    os.environ["LOCAL_GOLD_DIR"] = old_gold

        # 3. Verify _enrich_routes_with_coords maps zone centroids accurately
        with tempfile.TemporaryDirectory() as tmpdir:
            silver_dir = Path(tmpdir)
            z_dir = silver_dir / "parquet" / "zones_lookup"
            z_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {"locationid": 237, "zone": "UES South", "centroid_lat": 40.768, "centroid_lon": -73.965},
                    {"locationid": 236, "zone": "UES North", "centroid_lat": 40.780, "centroid_lon": -73.956},
                ]
            ).to_parquet(z_dir / "part-000.parquet", index=False)
            old_silver = os.environ.get("LOCAL_SILVER_DIR")
            os.environ["LOCAL_SILVER_DIR"] = str(silver_dir)
            try:
                c_map = fa._load_zones_centroids()
                enr = fa._enrich_routes_with_coords(
                    [{"pulocationid": 237, "dolocationid": 236, "trip_count": 100}], c_map
                )
                self.assertAlmostEqual(enr[0]["pu_centroid_lat"], 40.768, places=3)
                self.assertAlmostEqual(enr[0]["do_centroid_lon"], -73.956, places=3)

                # Normalize literal "Unknown" / "N/A" placeholders for TLC #264 / #265
                enr_unk = fa._enrich_routes_with_coords(
                    [{"pulocationid": 264, "pu_zone": "Unknown", "dolocationid": 265, "do_zone": "N/A"}],
                    c_map,
                )
                self.assertEqual(enr_unk[0]["pu_zone"], "Unknown Zone (TLC #264)")
                self.assertEqual(enr_unk[0]["do_zone"], "Outside of NYC (TLC #265)")
            finally:
                if old_silver is None:
                    os.environ.pop("LOCAL_SILVER_DIR", None)
                else:
                    os.environ["LOCAL_SILVER_DIR"] = old_silver

    def test_delta_merge_zone_normalization_and_5model_candidate_snapshot(self):
        import pandas as pd
        from ml.forecast_corporate import build_analytics_snapshot
        from src.transform import process_zones_lookup

        z_df = process_zones_lookup(
            pd.DataFrame(
                [
                    {"locationid": 264, "zone": "Unknown", "borough": "Unknown", "the_geom": None},
                    {"locationid": 265, "zone": "N/A", "borough": "Outside of NYC", "the_geom": None},
                ]
            )
        )
        self.assertEqual(z_df.loc[z_df["locationid"] == 264, "zone"].iloc[0], "Unknown Zone (TLC #264)")
        self.assertEqual(z_df.loc[z_df["locationid"] == 265, "zone"].iloc[0], "Outside of NYC (TLC #265)")

        spark_src = (BASE_DIR / "synapse" / "pyspark_silver_gold.py").read_text(encoding="utf-8")
        self.assertIn(".merge(df_silver.alias(", spark_src)
        self.assertIn(".vacuum(168)", spark_src)
        self.assertIn("gold_delta_root", spark_src)
        self.assertIn("{gold_root}/delta", spark_src)
        sql_src = (BASE_DIR / "synapse" / "sql_rq1_benchmark.sql").read_text(encoding="utf-8")
        self.assertIn("vw_gold_daily_corporate_argo_delta", sql_src)
        ui_html = (BASE_DIR / "web_ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("compSourceGroup", ui_html)
        self.assertIn("latest_candidate_model_comparison", ui_html)

        df_daily = pd.DataFrame(
            [
                {
                    "pickup_date": "2026-04-01",
                    "vendorid": 1,
                    "day_of_week": 2,
                    "is_weekend": 0,
                    "trip_orders": 100,
                    "total_passengers": 120,
                    "orders_with_known_passengers": 100,
                    "income_observed_count": 100,
                    "total_distance_miles": 250.0,
                    "distance_observed_count": 100,
                    "total_km": 402.3,
                    "total_revenue_usd": 2000.0,
                    "vendor_name": "Yellow Taxi",
                    "avg_revenue_per_trip": 20.0,
                    "avg_km_per_trip": 4.023,
                }
            ]
        )
        df_fc = pd.DataFrame(
            [
                {
                    "forecast_date": "2026-04-02",
                    "vendorid": 1,
                    "vendor_name": "Yellow Taxi",
                    "metric_name": "daily_income_usd",
                    "predicted_value": 2100.0,
                    "record_type": "forecast",
                }
            ]
        )
        champ_eval = {
            "aggregate_metrics": {"mae": 10.0, "rmse": 12.0, "wape": 5.5, "baseline_mae": 20.0, "beats_baseline": True},
            "per_target_metrics": [],
            "per_segment_metrics": [],
            "model_comparison": [
                {"taxi_type": "yellow", "metric_name": "daily_income_usd", "models": {"ridge": {"wape": 5.5}}}
            ],
            "residual_histograms": {},
            "splits": {},
        }
        cand_eval = {
            "aggregate_metrics": {"mae": 12.0, "rmse": 14.0, "wape": 6.2},
            "model_comparison": [
                {
                    "taxi_type": "yellow",
                    "metric_name": "daily_income_usd",
                    "models": {"xgboost": {"wape": 9.5}, "ridge": {"wape": 7.1}},
                }
            ],
            "splits": {"test_end": "2026-05-31"},
        }
        snap = build_analytics_snapshot(
            df_daily=df_daily,
            df_forecast=df_fc,
            df_od=None,
            df_hourly=None,
            eval_result=champ_eval,
            registry_state={
                "production_version": "v1.0",
                "latest_candidate_version": "v1.5",
                "completed_retraining_count": 5,
            },
            run_id="r-test",
            data_watermark="2026-05",
            candidate_eval_result=cand_eval,
        )
        self.assertNotIn("xgboost", snap["metrics"]["model_comparison"][0]["models"])
        self.assertIn("xgboost", snap["metrics"]["latest_candidate_model_comparison"][0]["models"])
        self.assertEqual(snap["metrics"]["latest_candidate_eval_meta"]["model_version"], "v1.5")


if __name__ == "__main__":
    unittest.main()
