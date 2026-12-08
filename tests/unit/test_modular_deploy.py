"""Automated tests for modular deployment planning, idempotency, bounded retry, and partial failure recovery."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.deploy_common import (
    ALL_MODULES,
    aggregate_deployment_manifest,
    build_component_content_hashes,
    canonical_json_equal,
    is_transient_error,
    resolve_selected_modules,
    run_cli_with_retry,
    write_module_status,
)
from synapse.deploy_notebooks import (
    REQUIRED_NOTEBOOK_NAMES,
    HttpResponse,
    deploy_notebooks,
    ipynb_to_synapse_notebook_resource,
)

BASE_DIR = Path(__file__).resolve().parents[2]


class TestModularDeployPlanningAndSafety(unittest.TestCase):
    def test_workflow_structure_and_safety_guards(self):
        deploy_path = BASE_DIR / ".github" / "workflows" / "deploy.yml"
        raw_text = deploy_path.read_text(encoding="utf-8")
        wf = yaml.safe_load(raw_text)

        self.assertIn("workflow_run", wf[True] if True in wf else wf["on"])
        self.assertIn("workflow_dispatch", wf[True] if True in wf else wf["on"])
        inputs = (wf[True] if True in wf else wf["on"])["workflow_dispatch"]["inputs"]
        self.assertIn("modules", inputs)
        self.assertIn("target_commit_sha", inputs)
        self.assertIn("force_redeploy", inputs)

        self.assertEqual(wf["concurrency"]["group"], "azure-deploy-main")
        self.assertFalse(wf["concurrency"]["cancel-in-progress"])

        expected_jobs = [
            "prepare",
            "deploy_azureml",
            "deploy_synapse",
            "deploy_function",
            "promote_azureml",
            "deploy_webui",
            "deploy_adf",
            "finalize_report",
        ]
        self.assertEqual(list(wf["jobs"].keys()), expected_jobs)
        self.assertEqual(wf["jobs"]["deploy_webui"]["needs"], ["prepare", "deploy_function"])
        self.assertEqual(wf["jobs"]["promote_azureml"]["needs"], ["prepare", "deploy_azureml", "deploy_function"])
        self.assertEqual(wf["jobs"]["deploy_adf"]["needs"], ["prepare", "deploy_synapse", "promote_azureml"])

        # Never run training/batch scoring, never delete resources, never auto-start ADF trigger
        for forbidden in (
            "az ml job create",
            "az ml batch-endpoint invoke",
            "START_TRIGGER=1",
            "az ml datastore delete",
            "az ml compute delete",
            "az datafactory pipeline delete",
            "az functionapp delete",
        ):
            self.assertNotIn(forbidden, raw_text)

    def test_selective_module_resolution_and_diff_planning(self):
        full = resolve_selected_modules("all")
        self.assertEqual(full["mode"], "full")
        self.assertEqual(full["requested_list"], list(ALL_MODULES))

        adf_only = resolve_selected_modules("adf")
        self.assertEqual(adf_only["mode"], "selective")
        self.assertEqual(adf_only["requested_list"], ["adf"])
        self.assertEqual(adf_only["preflight_dependencies"]["adf"], ["synapse", "azureml"])

        webui_only = resolve_selected_modules("web_ui")
        self.assertEqual(webui_only["requested_list"], ["web_ui"])
        self.assertEqual(webui_only["preflight_dependencies"]["web_ui"], ["azure_function"])

        with self.assertRaises(ValueError):
            resolve_selected_modules("unknown_service")

        # Diff-based skip when baseline exists and only web_ui changed
        web_diff = resolve_selected_modules(
            "all",
            changed_files=["web_ui/index.html"],
            has_baseline_deploy=True,
            force_redeploy=False,
        )
        self.assertEqual(web_diff["requested_list"], ["web_ui"])
        self.assertIn("azureml", web_diff["skipped_by_diff"])
        self.assertIn("synapse", web_diff["skipped_by_diff"])

        # Docs-only diff yields noop when baseline exists
        docs_diff = resolve_selected_modules(
            "all",
            changed_files=["docs/guides/deploy-end-to-end.md"],
            has_baseline_deploy=True,
            force_redeploy=False,
        )
        self.assertEqual(docs_diff["mode"], "noop")
        self.assertEqual(docs_diff["requested_list"], [])


class TestRetryClassificationAndIdempotency(unittest.TestCase):
    def test_transient_vs_permanent_classification(self):
        for code in (429, 500, 502, 503, 504):
            self.assertTrue(is_transient_error(status_code=code))
        for code in (400, 401, 403, 404):
            self.assertFalse(is_transient_error(status_code=code))

        self.assertFalse(is_transient_error(message="ERROR: unrecognized arguments: --yes", exit_code=2))
        self.assertFalse(is_transient_error(message='Failed to update component: field "code" is immutable'))
        self.assertTrue(is_transient_error(message="HTTP 429 Too Many Requests; Retry-After=5"))

    def test_cli_retry_bounded_for_transient_and_fail_fast_for_400(self):
        attempts = {"transient": 0, "permanent": 0}
        sleeps: list[float] = []

        def fake_runner_transient(cmd, **kwargs):
            attempts["transient"] += 1
            if attempts["transient"] < 3:
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        proc_ok = run_cli_with_retry(
            ["az", "noop"], max_attempts=3, runner=fake_runner_transient, sleep_fn=sleeps.append
        )
        self.assertEqual(proc_ok.returncode, 0)
        self.assertEqual(attempts["transient"], 3)
        self.assertEqual(len(sleeps), 2)

        def fake_runner_perm(cmd, **kwargs):
            attempts["permanent"] += 1
            return subprocess.CompletedProcess(cmd, 2, "", "ERROR: BadRequest 400 Invalid YAML")

        proc_fail = run_cli_with_retry(["az", "noop"], max_attempts=3, runner=fake_runner_perm, sleep_fn=sleeps.append)
        self.assertEqual(proc_fail.returncode, 2)
        self.assertEqual(attempts["permanent"], 1)

    def test_synapse_idempotent_deploy_only_updates_drifted_notebook_and_retries_429(self):
        store = {
            name: ipynb_to_synapse_notebook_resource(BASE_DIR / "synapse" / f"{name}.ipynb", spark_pool="sparknyctaxi")
            for name in REQUIRED_NOTEBOOK_NAMES
        }
        # Drift only NB_NYCTAXI_GOLD remotely; 3 others already match repository
        store["NB_NYCTAXI_GOLD"]["properties"]["cells"][0]["source"] = ["# stale"]
        put_calls: list[str] = []
        poll_calls: list[str] = []
        put_attempts = {"n": 0}

        def fake_get(url, headers=None, timeout=60):
            if "/notebooks?" in url:
                return HttpResponse(200, {}, json.dumps({"value": [{"name": n} for n in REQUIRED_NOTEBOOK_NAMES]}))
            if "notebookOperationResults/" in url:
                poll_calls.append(url)
                if len(poll_calls) == 1:
                    return HttpResponse(202, {"retry-after": "0"}, '{"state":"Updating"}')
                return HttpResponse(200, {}, json.dumps(store["NB_NYCTAXI_GOLD"]))
            nb = url.split("/notebooks/")[1].split("?")[0]
            return HttpResponse(200, {}, json.dumps({"etag": f"etag-{nb}", **store[nb]}))

        def fake_put(url, headers=None, json=None, timeout=60):
            nb = url.split("/notebooks/")[1].split("?")[0]
            put_calls.append(nb)
            put_attempts["n"] += 1
            if put_attempts["n"] == 1:
                return HttpResponse(429, {"Retry-After": "0"}, '{"error":{"message":"Too Many Requests"}}')
            store[nb] = json
            return HttpResponse(
                202,
                {"Location": f"https://syn-nyctaxi-ea.dev.azuresynapse.net/notebookOperationResults/{nb}"},
                '{"state":"Updating"}',
            )

        res = deploy_notebooks(
            workspace_name="syn-nyctaxi-ea",
            spark_pool="sparknyctaxi",
            token_provider=lambda: "mock-token",
            http_get=fake_get,
            http_put=fake_put,
            only_if_changed=True,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(put_calls, ["NB_NYCTAXI_GOLD", "NB_NYCTAXI_GOLD"])
        self.assertEqual(len(poll_calls), 2)
        by_name = {r["name"]: r for r in res}
        self.assertEqual(by_name["NB_NYCTAXI_BRONZE_GATE"]["action"], "unchanged")
        self.assertEqual(by_name["NB_NYCTAXI_SILVER"]["action"], "unchanged")
        self.assertEqual(by_name["NB_NYCTAXI_COMMIT_CURSOR"]["action"], "unchanged")
        self.assertEqual(by_name["NB_NYCTAXI_GOLD"]["action"], "deployed")

    def test_canonical_json_equal_and_component_hashes(self):
        local = {"type": "AzureBlobFS", "typeProperties": {"url": "https://nyctaxil0224.dfs.core.windows.net"}}
        remote = {
            "id": "/subscriptions/sub/resourceGroups/rg/...",
            "etag": "abc",
            "provisioningState": "Succeeded",
            "type": "AzureBlobFS",
            "typeProperties": {"url": "https://nyctaxil0224.dfs.core.windows.net"},
        }
        self.assertTrue(canonical_json_equal(local, remote))
        remote["typeProperties"]["url"] = "https://other.dfs.core.windows.net"
        self.assertFalse(canonical_json_equal(local, remote))

        hashes = build_component_content_hashes(BASE_DIR)
        self.assertEqual(len(hashes), 4)
        self.assertTrue(all(len(h) == 64 for h in hashes.values()))


class TestPartialFailureAndSelectiveRecovery(unittest.TestCase):
    def test_partial_failure_manifest_and_selective_adf_recovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            build_manifest = tmp / "build-manifest.json"
            build_manifest.write_text(json.dumps({"source_commit_sha": "abc123456789"}), encoding="utf-8")

            status_dir = tmp / "status"
            write_module_status(
                status_dir / "azureml.json",
                module="azureml",
                commit_sha="abc123456789",
                status="succeeded",
                succeeded_resources=["component/nyctaxi_prepare_timeseries:2.10.1"],
                unchanged_resources=["datastore/adls_nyctaxi"],
                versions={"batch_deployment": "gru-abc123456789"},
                verification={"passed": True},
            )
            write_module_status(
                status_dir / "synapse.json",
                module="synapse",
                commit_sha="abc123456789",
                status="succeeded",
                unchanged_resources=["NB_NYCTAXI_BRONZE_GATE"],
                verification={"passed": True},
            )
            write_module_status(
                status_dir / "azure_function.json",
                module="azure_function",
                commit_sha="abc123456789",
                status="succeeded",
                succeeded_resources=["functionapp/func-nyctaxi-predict"],
                verification={"passed": True, "health": 200},
            )
            write_module_status(
                status_dir / "web_ui.json",
                module="web_ui",
                commit_sha="abc123456789",
                status="succeeded",
                succeeded_resources=["storage/$web/index.html"],
                verification={"passed": True},
            )
            write_module_status(
                status_dir / "adf.json",
                module="adf",
                commit_sha="abc123456789",
                status="failed",
                succeeded_resources=["linked-service/LS_ADLS_GEN2_NYCTAXI"],
                failed_resources=["pipeline/PL_NYCTAXI_DAILY_FORECAST"],
                error="400 BadRequest on pipeline",
            )

            out_manifest = tmp / "deployment-manifest.json"
            manifest, md, has_fail = aggregate_deployment_manifest(
                build_manifest_path=build_manifest,
                status_files=sorted(status_dir.glob("*.json")),
                output_manifest_path=out_manifest,
                deploy_run_id="999",
                deploy_mode="full",
                target_commit_sha="abc123456789",
            )
            self.assertTrue(has_fail)
            self.assertEqual(manifest["deployment"]["status"], "failed")
            self.assertEqual(manifest["deployment"]["failed_modules"], ["adf"])
            self.assertIn("-f modules=adf -f target_commit_sha=abc123456789", md)

            # Now simulate selective re-run of ONLY adf succeeding cleanly
            selective_dir = tmp / "status_selective"
            write_module_status(
                selective_dir / "adf.json",
                module="adf",
                commit_sha="abc123456789",
                status="succeeded",
                succeeded_resources=["pipeline/PL_NYCTAXI_DAILY_FORECAST"],
                unchanged_resources=["linked-service/LS_ADLS_GEN2_NYCTAXI"],
                verification={"passed": True, "trigger_state": "Stopped"},
            )
            manifest2, md2, has_fail2 = aggregate_deployment_manifest(
                build_manifest_path=build_manifest,
                status_files=sorted(selective_dir.glob("*.json")),
                output_manifest_path=out_manifest,
                deploy_run_id="1000",
                deploy_mode="selective",
                target_commit_sha="abc123456789",
            )
            self.assertFalse(has_fail2)
            self.assertEqual(manifest2["deployment"]["status"], "succeeded")
            self.assertEqual(manifest2["deployment"]["modules"]["azureml"]["status"], "skipped")
            self.assertEqual(manifest2["deployment"]["modules"]["adf"]["status"], "succeeded")
            self.assertIn("Mode:** `selective`", md2)

            # Backfill failure if a job crashed before uploading status JSON
            manifest3, _, has_fail3 = aggregate_deployment_manifest(
                build_manifest_path=build_manifest,
                status_files=[],
                output_manifest_path=out_manifest,
                deploy_run_id="1001",
                deploy_mode="selective",
                target_commit_sha="abc123456789",
                job_results={"deploy_webui": "failure"},
            )
            self.assertTrue(has_fail3)
            self.assertEqual(manifest3["deployment"]["failed_modules"], ["web_ui"])


if __name__ == "__main__":
    unittest.main()
