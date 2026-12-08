"""Static contract check for the ADF layer.

The main pipeline referenced 16 datasets that did not exist in the repository, so the pipeline
could not be imported into a Data Factory at all. These assertions fail loudly the moment the
pipeline and adf/dataset drift apart again (or a parameter is passed that no dataset declares).
"""
import json
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
ADF_DIR = BASE_DIR / "adf"
PIPELINE_PATH = ADF_DIR / "pipeline" / "PL_NYCTAXI_DAILY_FORECAST.json"
DATASET_DIR = ADF_DIR / "dataset"
LINKED_SERVICE_DIR = ADF_DIR / "linked_service"

ALLOWED_DATASET_TYPES = {"Binary", "Json", "Parquet", "DelimitedText", "Orc", "Avro"}

# Location type each linked service family is allowed to back.
LOCATION_FAMILY = {
    "AzureBlobFS": "AzureBlobFSLocation",
    "AzureBlobStorage": "AzureBlobStorageLocation",
    "HttpServer": "HttpServerLocation",
}


def _dataset_refs(node):
    if isinstance(node, dict):
        if node.get("type") == "DatasetReference" and "referenceName" in node:
            yield node
        for value in node.values():
            yield from _dataset_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _dataset_refs(item)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_activities(activities):
    """Yield every Copy activity at any nesting depth (ForEach / IfCondition / Until)."""
    for activity in activities or []:
        if activity.get("type") == "Copy":
            yield activity
        props = activity.get("typeProperties") or {}
        for key in ("activities", "ifTrueActivities", "ifFalseActivities"):
            yield from _copy_activities(props.get(key))


def _synapse_notebook_activities(activities):
    """Yield every SynapseNotebook activity at any nesting depth."""
    for activity in activities or []:
        if activity.get("type") == "SynapseNotebook":
            yield activity
        props = activity.get("typeProperties") or {}
        for key in ("activities", "ifTrueActivities", "ifFalseActivities"):
            yield from _synapse_notebook_activities(props.get(key))


class TestAdfAssetContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = _load(PIPELINE_PATH)
        cls.datasets = {p.stem: _load(p) for p in DATASET_DIR.glob("*.json")}
        cls.linked_services = {
            p.stem: _load(p)["properties"] for p in LINKED_SERVICE_DIR.glob("*.json")
        }
        cls.refs = list(_dataset_refs(cls.pipeline))

    def test_pipeline_respects_adf_120_activity_limit(self):
        def _count_activities(acts):
            total = 0
            for act in acts or []:
                total += 1
                tp = act.get("typeProperties") or {}
                for k in ("activities", "ifTrueActivities", "ifFalseActivities"):
                    total += _count_activities(tp.get(k))
            return total

        total_activities = _count_activities(self.pipeline["properties"]["activities"])
        self.assertLessEqual(
            total_activities,
            120,
            msg=f"ADF hard limit is 120 nested activities per pipeline (found {total_activities})",
        )

    def test_pipeline_references_at_least_one_dataset(self):
        self.assertGreater(len(self.refs), 0)

    def test_every_referenced_dataset_exists(self):
        missing = sorted({r["referenceName"] for r in self.refs} - set(self.datasets))
        self.assertEqual(missing, [], msg=f"Pipeline references missing datasets: {missing}")

    def test_no_orphan_dataset_files(self):
        referenced = {r["referenceName"] for r in self.refs}
        orphans = sorted(set(self.datasets) - referenced)
        self.assertEqual(orphans, [], msg=f"Dataset files never referenced by the pipeline: {orphans}")

    def test_parameters_passed_match_declared(self):
        for ref in self.refs:
            name = ref["referenceName"]
            declared = self.datasets[name]["properties"].get("parameters", {})
            required = {p for p, spec in declared.items() if "defaultValue" not in spec}
            passed = set((ref.get("parameters") or {}).keys())
            self.assertEqual(
                passed, required, msg=f"{name}: passed {sorted(passed)} but required {sorted(required)}"
            )

    def test_linked_services_exist(self):
        for name, ds in self.datasets.items():
            ls = ds["properties"]["linkedServiceName"]["referenceName"]
            self.assertIn(ls, self.linked_services, msg=f"{name} uses unknown linked service {ls}")

    def test_linked_service_family_matches_location(self):
        """An AzureBlobFSLocation under an AzureBlobStorage service (or vice versa) fails at
        publish time, so pin the pairing here instead of in the portal."""
        for name, ds in self.datasets.items():
            ls_name = ds["properties"]["linkedServiceName"]["referenceName"]
            ls_type = self.linked_services[ls_name]["type"]
            location_type = ds["properties"]["typeProperties"]["location"]["type"]
            self.assertEqual(
                LOCATION_FAMILY.get(ls_type),
                location_type,
                msg=f"{name}: {ls_type} cannot back a {location_type}",
            )

    def test_dataset_types_and_locations(self):
        for name, ds in self.datasets.items():
            props = ds["properties"]
            self.assertIn(props["type"], ALLOWED_DATASET_TYPES, msg=f"{name}: unexpected type")
            location = props["typeProperties"].get("location")
            self.assertIsInstance(location, dict, msg=f"{name}: missing location")
            self.assertIn("type", location, msg=f"{name}: location type missing")

    def test_binary_sinks_pin_a_file_name(self):
        """A BinarySink without fileName writes a random part-file into a folder, so every
        dataset a Copy activity writes must name its target file. The single intentional
        exception is the AML-output folder staging copy, which must copy whole folder contents
        into gold/published/runs/<run_id>/."""
        folder_sinks = set()
        for copy in _copy_activities(self.pipeline["properties"]["activities"]):
            sink_type = (copy.get("typeProperties") or {}).get("sink", {}).get("type", "")
            if not sink_type.startswith("Binary"):
                continue
            for out in copy.get("outputs", []) or []:
                name = out.get("referenceName")
                location = self.datasets[name]["properties"]["typeProperties"]["location"]
                if "fileName" in location:
                    continue
                folder_sinks.add(name)
                self.assertEqual(
                    sink_type, "BinarySink", msg=f"{copy['name']} -> {name}: folder copy with {sink_type}"
                )
        self.assertEqual(
            folder_sinks,
            {"DS_ADLS_STAGING_RUN", "DS_ADLS_PUBLISHED_RUN"},
            msg=f"Unexpected folder-level sink targets: {sorted(folder_sinks)}",
        )

    def test_deploy_script_does_not_auto_start_trigger(self):
        deploy_sh = (ADF_DIR / "deploy.sh").read_text(encoding="utf-8")
        self.assertIn('START_TRIGGER="${START_TRIGGER:-0}"', deploy_sh)
        self.assertIn('if [ "$START_TRIGGER" = "1" ]; then', deploy_sh)
        self.assertIn("Deployment blocked: unresolved ADF placeholders found:", deploy_sh)

    def test_deploy_assets_do_not_contain_unresolved_placeholders(self):
        placeholder_names = (
            "<SUBSCRIPTION_ID>",
            "<RESOURCE_GROUP>",
            "<AML_WORKSPACE>",
            "<WORKSPACE_BLOB_CONTAINER_ID>",
        )
        for path in ADF_DIR.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            found = [value for value in placeholder_names if value in text]
            self.assertEqual(found, [], msg=f"{path.relative_to(BASE_DIR)} still has {found}")

        import re
        deploy_yml = (BASE_DIR / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        deploy_sh = (ADF_DIR / "deploy.sh").read_text(encoding="utf-8")
        template_vars = set()
        for path in ADF_DIR.rglob("*.json"):
            template_vars.update(re.findall(r"\{\{([A-Z][A-Z0-9_]*)\}\}", path.read_text(encoding="utf-8")))
        self.assertEqual(
            template_vars,
            {
                "AZURE_SUBSCRIPTION_ID",
                "AZURE_RESOURCE_GROUP",
                "AZURE_ML_WORKSPACE",
                "WORKSPACE_BLOB_CONTAINER_ID",
                "AML_WORKSPACE_STORAGE_ACCOUNT",
            },
        )
        for tvar in sorted(template_vars):
            self.assertIn(tvar, deploy_yml, msg=f"deploy.yml must supply ADF template var {tvar}")
        for resolved_in_sh in (
            "AZURE_RESOURCE_GROUP",
            "AZURE_ML_WORKSPACE",
            "AML_WORKSPACE_STORAGE_ACCOUNT",
            "WORKSPACE_BLOB_CONTAINER_ID",
        ):
            self.assertIn(resolved_in_sh, deploy_sh)

    def test_synapse_notebook_activities_have_linked_service_and_notebook_file(self):
        expected_notebooks = [
            "NB_NYCTAXI_BRONZE_GATE",
            "NB_NYCTAXI_SILVER",
            "NB_NYCTAXI_GOLD",
            "NB_NYCTAXI_COMMIT_CURSOR",
        ]
        notebooks = list(_synapse_notebook_activities(self.pipeline["properties"]["activities"]))
        self.assertEqual(len(notebooks), len(expected_notebooks))
        found_names = []
        for act in notebooks:
            ls_ref = (act.get("linkedServiceName") or {}).get("referenceName")
            self.assertEqual(ls_ref, "LS_SYNAPSE_NYCTAXI", msg=f"{act['name']} must use LS_SYNAPSE_NYCTAXI")
            self.assertIn(ls_ref, self.linked_services, msg=f"{act['name']} missing valid linkedServiceName")
            nb_obj = (act.get("typeProperties") or {}).get("notebook") or {}
            self.assertEqual(nb_obj.get("type"), "NotebookReference")
            raw_ref = nb_obj.get("referenceName")
            # Azure Data Factory SynapseNotebook requires Expression wrapper so ARM
            # does not treat Synapse notebook names as internal ADF resource refs.
            self.assertIsInstance(
                raw_ref,
                dict,
                msg=f"{act['name']} notebook.referenceName must be an Expression object for ADF ARM validation",
            )
            self.assertEqual(raw_ref.get("type"), "Expression")
            nb_ref = raw_ref.get("value")
            self.assertTrue(nb_ref, msg=f"{act['name']} missing notebook referenceName value")
            self.assertEqual(nb_ref, nb_ref.upper(), msg=f"{act['name']} notebook name must be UPPERCASE")
            found_names.append(nb_ref)
            nb_file = BASE_DIR / "synapse" / f"{nb_ref}.ipynb"
            self.assertTrue(nb_file.exists(), msg=f"{act['name']} references missing notebook {nb_file}")
        self.assertEqual(found_names, expected_notebooks)

    def test_no_set_variable_activity_self_references_its_target_variable(self):
        import re

        def _walk_set_variables(acts, prefix=""):
            for act in acts or []:
                full_name = f"{prefix}{act.get('name', '<unnamed>')}"
                if act.get("type") == "SetVariable":
                    yield full_name, act
                tp = act.get("typeProperties") or {}
                for branch_key in ("activities", "ifTrueActivities", "ifFalseActivities"):
                    branch = tp.get(branch_key)
                    if isinstance(branch, list):
                        yield from _walk_set_variables(branch, prefix=f"{full_name}.")
                for case_entry in tp.get("cases") or []:
                    if isinstance(case_entry, dict) and isinstance(case_entry.get("activities"), list):
                        yield from _walk_set_variables(case_entry["activities"], prefix=f"{full_name}.")
                if isinstance(tp.get("defaultActivities"), list):
                    yield from _walk_set_variables(tp["defaultActivities"], prefix=f"{full_name}.")

        pipeline_files = sorted((ADF_DIR / "pipeline").glob("*.json"))
        self.assertTrue(pipeline_files, msg="No ADF pipeline JSON files found")
        total_checked = 0
        for p_file in pipeline_files:
            pl = _load(p_file)
            props = pl.get("properties") or {}
            declared_vars = set((props.get("variables") or {}).keys())
            for full_name, act in _walk_set_variables(props.get("activities")):
                total_checked += 1
                tp = act.get("typeProperties") or {}
                target_var = tp.get("variableName")
                self.assertIn(
                    target_var,
                    declared_vars,
                    msg=f"{p_file.name}:{full_name} updates undeclared variable {target_var!r}",
                )
                raw_val = tp.get("value")
                expr = raw_val.get("value") if isinstance(raw_val, dict) else str(raw_val or "")
                referenced_vars = re.findall(r"variables\('([^']+)'\)", str(expr))
                self.assertNotIn(
                    target_var,
                    referenced_vars,
                    msg=(
                        f"{p_file.name}:{full_name} self-references variable {target_var!r} "
                        f"in SetVariable expression: {expr}"
                    ),
                )
        self.assertGreater(total_checked, 0)

    def test_set_resolved_aml_output_id_uses_initialized_intermediate_variable(self):
        props = self.pipeline["properties"]
        variables = props["variables"]
        self.assertIn("aml_initial_output_id", variables)
        activities = {a["name"]: a for a in props["activities"]}

        snap = activities["SnapshotInitialAMLOutputId"]
        self.assertEqual(snap["type"], "SetVariable")
        self.assertEqual(snap["dependsOn"][0]["activity"], "SetAMLOutputId")
        self.assertEqual(snap["typeProperties"]["variableName"], "aml_initial_output_id")
        self.assertEqual(snap["typeProperties"]["value"]["value"], "@variables('aml_output_id')")

        init_next = activities["InitAMLNextLink"]
        self.assertEqual(init_next["dependsOn"][0]["activity"], "SnapshotInitialAMLOutputId")

        resolved = activities["SetResolvedAMLOutputId"]
        self.assertEqual(resolved["typeProperties"]["variableName"], "aml_output_id")
        resolved_expr = resolved["typeProperties"]["value"]["value"]
        self.assertNotIn("variables('aml_output_id')", resolved_expr)
        self.assertIn("variables('aml_initial_output_id')", resolved_expr)

    def test_adf_expressions_only_use_official_functions_and_no_padleft(self):
        import re

        official_adf_functions = {
            "add", "sub", "mul", "div", "mod", "min", "max", "range",
            "and", "or", "not", "equals", "greater", "greaterOrEquals", "less", "lessOrEquals", "if",
            "concat", "substring", "length", "split", "trim", "toLower", "toUpper", "replace",
            "startsWith", "endsWith", "indexOf", "lastIndexOf", "contains", "empty", "coalesce",
            "first", "last", "skip", "take", "join", "createArray", "intersection", "union",
            "string", "int", "float", "bool", "json", "xml", "base64", "binary",
            "pipeline", "activity", "variables", "item", "dataset", "utcnow", "formatDateTime",
        }

        def _strip_single_quoted_strings(expr: str) -> str:
            out = []
            in_str = False
            i = 0
            while i < len(expr):
                ch = expr[i]
                if ch == "'":
                    in_str = not in_str
                    out.append("'")
                elif not in_str:
                    out.append(ch)
                i += 1
            return "".join(out)

        def _walk_exprs(node, path=""):
            if isinstance(node, dict):
                if node.get("type") == "Expression" and isinstance(node.get("value"), str):
                    yield path, node["value"]
                for key, val in node.items():
                    yield from _walk_exprs(val, f"{path}.{key}")
            elif isinstance(node, list):
                for idx, val in enumerate(node):
                    yield from _walk_exprs(val, f"{path}[{idx}]")
            elif isinstance(node, str) and node.startswith("@"):
                yield path, node

        json_files = sorted(ADF_DIR.rglob("*.json"))
        self.assertTrue(json_files, msg="No ADF JSON files found")
        seen_exprs = 0
        for jf in json_files:
            data = _load(jf)
            for loc, expr in _walk_exprs(data):
                seen_exprs += 1
                self.assertNotIn("padLeft", expr, msg=f"Forbidden Logic Apps function padLeft in {jf.name}:{loc}")
                unquoted = _strip_single_quoted_strings(expr)
                self.assertNotIn(
                    "createArray()",
                    unquoted,
                    msg=f"ADF createArray() requires >=1 arg (use range(0, 0)) in {jf.name}:{loc}",
                )
                for fn in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", unquoted):
                    self.assertIn(
                        fn,
                        official_adf_functions,
                        msg=f"Unsupported ADF expression function '{fn}' in {jf.name}:{loc}: {expr}",
                    )
        self.assertGreater(seen_exprs, 0)

    def test_watermark_and_monthly_tlc_copy_zero_padding_months_1_to_12(self):
        props = self.pipeline["properties"]
        activities = {a["name"]: a for a in props["activities"]}
        wm_act = activities["ResolveEffectiveWatermark"]
        self.assertEqual(wm_act["dependsOn"][0]["activity"], "LookupReplayCursor")
        wm_expr = wm_act["typeProperties"]["value"]["value"]

        # Current Stage 5 cursor -> 2024-02
        self.assertEqual(
            self._eval_adf_expr(
                wm_expr,
                parameters={"data_mode": "historical_replay", "period_end": "2024-12-31"},
                variables={},
                outputs={"LookupReplayCursor": {"firstRow": {
                    "year": 2024, "current_end_month": 2, "last_committed_watermark": "",
                }}},
            ),
            "2024-02",
        )
        # Incremental replay advances +1 month and zero-pads <10 vs >=10 properly
        for cur_m, expected_wm in [(1, "2024-02"), (2, "2024-03"), (9, "2024-10"), (11, "2024-12"), (12, "2024-12")]:
            self.assertEqual(
                self._eval_adf_expr(
                    wm_expr,
                    parameters={"data_mode": "historical_replay", "period_end": "2024-12-31"},
                    variables={},
                    outputs={"LookupReplayCursor": {"firstRow": {
                        "year": 2024, "current_end_month": cur_m, "last_committed_watermark": f"2024-{cur_m:02d}",
                    }}},
                ),
                expected_wm,
            )
        self.assertEqual(
            self._eval_adf_expr(
                wm_expr,
                parameters={"data_mode": "production", "period_end": "2024-12-31"},
                variables={},
                outputs={"LookupReplayCursor": {"firstRow": {
                    "year": 2024, "current_end_month": 2, "last_committed_watermark": "",
                }}},
            ),
            "2024-12",
        )

        # Multi-year rollover & cap assertions: 2025-12 baseline -> 2026-01 .. 2026-10
        multi_cases = [
            (2025, 12, "", "2025-12"),
            (2025, 12, "2025-12", "2026-01"),
            (2026, 1, "2026-01", "2026-02"),
            (2026, 9, "2026-09", "2026-10"),
            (2026, 10, "2026-10", "2026-10"),
        ]
        for y, cur_m, last_wm, expected_wm in multi_cases:
            self.assertEqual(
                self._eval_adf_expr(
                    wm_expr,
                    parameters={"data_mode": "historical_replay", "period_end": "2026-10-31"},
                    variables={},
                    outputs={"LookupReplayCursor": {"firstRow": {
                        "year": y,
                        "current_end_month": cur_m,
                        "last_committed_watermark": last_wm,
                        "max_watermark": "2026-10",
                    }}},
                ),
                expected_wm,
            )

        tlc_loop = activities["BronzeLandingTLCParquet"]
        self.assertEqual(tlc_loop["dependsOn"][0]["activity"], "ResolveEffectiveWatermark")
        loop_acts = tlc_loop["typeProperties"]["activities"]
        self.assertEqual(len(loop_acts), 1)
        copy_tlc = loop_acts[0]
        self.assertEqual(copy_tlc["name"], "CopyMonthlyTLCParquet")
        self.assertEqual(copy_tlc["inputs"][0]["referenceName"], "DS_HTTP_TLC_PARQUET")
        self.assertEqual(copy_tlc["outputs"][0]["referenceName"], "DS_ADLS_BRONZE_TLC")
        in_year_expr = copy_tlc["inputs"][0]["parameters"]["year"]
        out_year_expr = copy_tlc["outputs"][0]["parameters"]["year"]
        in_month_expr = copy_tlc["inputs"][0]["parameters"]["month"]
        out_month_expr = copy_tlc["outputs"][0]["parameters"]["month"]
        in_type_expr = copy_tlc["inputs"][0]["parameters"]["taxi_type"]
        out_type_expr = copy_tlc["outputs"][0]["parameters"]["taxi_type"]
        for test_year in (2022, 2026):
            for m in range(1, 13):
                for type_bit, exp_type in ((0, "yellow"), (1, "green")):
                    code_item = (test_year * 12 + (m - 1)) * 2 + type_bit
                    expected_m = f"{m:02d}"
                    self.assertEqual(
                        self._eval_adf_expr(in_year_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        str(test_year),
                    )
                    self.assertEqual(
                        self._eval_adf_expr(out_year_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        str(test_year),
                    )
                    self.assertEqual(
                        self._eval_adf_expr(in_month_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        expected_m,
                    )
                    self.assertEqual(
                        self._eval_adf_expr(out_month_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        expected_m,
                    )
                    self.assertEqual(
                        self._eval_adf_expr(in_type_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        exp_type,
                    )
                    self.assertEqual(
                        self._eval_adf_expr(out_type_expr, parameters={}, variables={}, outputs={}, item=code_item),
                        exp_type,
                    )

    def test_aml_output_uri_matches_ds_aml_blob_output_and_copy_staging(self):
        activities = {a["name"]: a for a in self.pipeline["properties"]["activities"]}
        submit_inner = {
            a["name"]: a
            for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }
        invoke_aml = submit_inner["Invoke_AML_Batch_Endpoint"]
        aml_body_expr = invoke_aml["typeProperties"]["body"]["value"]
        self.assertIn(
            "azureml://datastores/workspaceblobstore/paths/nyctaxi/batch_outputs/', variables('aml_output_id'), '/",
            aml_body_expr,
        )
        self.assertNotIn("/forecast_output", aml_body_expr.split("batch_outputs/")[-1])

        ds_aml = self.datasets["DS_AML_BLOB_OUTPUT"]["properties"]["typeProperties"]["location"]
        self.assertNotIn("fileName", ds_aml)
        self.assertEqual(ds_aml["folderPath"]["value"], "@concat('nyctaxi/batch_outputs/', dataset().run_id)")
        self.assertNotIn("/forecast_output", ds_aml["folderPath"]["value"])

        copy_act = activities["Copy_AML_Output_To_ADLS_Staging"]
        self.assertEqual(copy_act["inputs"][0]["referenceName"], "DS_AML_BLOB_OUTPUT")
        self.assertEqual(copy_act["inputs"][0]["parameters"]["run_id"], "@variables('aml_output_id')")
        self.assertEqual(copy_act["outputs"][0]["referenceName"], "DS_ADLS_STAGING_RUN")
        self.assertEqual(copy_act["outputs"][0]["parameters"]["run_id"], "@variables('aml_output_id')")

        val_act = activities["Validate_Forecast_Output"]
        self.assertEqual(val_act["typeProperties"]["dataset"]["referenceName"], "DS_ADLS_STAGING_SNAPSHOT")
        self.assertEqual(val_act["typeProperties"]["dataset"]["parameters"]["run_id"], "@variables('aml_output_id')")

        pub_if_acts = {
            a["name"]: a
            for a in activities["Publish_Atomic_Snapshot_Pointer"]["typeProperties"]["ifTrueActivities"]
        }
        pub_copy = pub_if_acts["PublishImmutableRunSnapshot"]
        self.assertEqual(pub_copy["inputs"][0]["referenceName"], "DS_ADLS_STAGING_RUN")
        self.assertEqual(pub_copy["inputs"][0]["parameters"]["run_id"], "@variables('aml_output_id')")
        self.assertEqual(pub_copy["outputs"][0]["referenceName"], "DS_ADLS_PUBLISHED_RUN")
        self.assertEqual(pub_copy["outputs"][0]["parameters"]["run_id"], "@variables('aml_output_id')")

        source_cfg = copy_act["typeProperties"]["source"]
        self.assertEqual(source_cfg["type"], "BinarySource")
        store_settings = source_cfg.get("storeSettings") or {}
        self.assertEqual(store_settings.get("type"), "AzureBlobStorageReadSettings")
        self.assertIs(store_settings.get("recursive"), True)
        self.assertEqual(copy_act["typeProperties"]["sink"]["type"], "BinarySink")

        pub_source_cfg = pub_copy["typeProperties"]["source"]
        self.assertEqual(pub_source_cfg["type"], "BinarySource")
        pub_store = pub_source_cfg.get("storeSettings") or {}
        self.assertEqual(pub_store.get("type"), "AzureBlobFSReadSettings")
        self.assertIs(pub_store.get("recursive"), True)

        fail_expr_acts = {
            "FailAMLJobSearchIncomplete",
            "FailDuplicateAMLJobCorrelation",
            "FailAmbiguousSearchIncomplete",
            "FailAmbiguousSubmission",
            "FailAMLJob",
        }

        def _walk_fails(acts):
            for act in acts or []:
                if act.get("name") in fail_expr_acts:
                    msg = (act.get("typeProperties") or {}).get("message")
                    self.assertIsInstance(msg, dict, msg=f"{act['name']} message must be Expression object")
                    self.assertEqual(msg.get("type"), "Expression")
                tp = act.get("typeProperties") or {}
                for k in ("activities", "ifTrueActivities", "ifFalseActivities"):
                    _walk_fails(tp.get(k))

        _walk_fails(self.pipeline["properties"]["activities"])

    def test_invoke_aml_batch_endpoint_rest_payload_contract(self):
        import yaml

        activities = {a["name"]: a for a in self.pipeline["properties"]["activities"]}
        submit_inner = {
            a["name"]: a
            for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }
        invoke_aml = submit_inner["Invoke_AML_Batch_Endpoint"]
        body_expr = invoke_aml["typeProperties"]["body"]["value"]

        rendered = self._eval_adf_expr(
            body_expr,
            parameters={"data_mode": "historical_replay", "horizon_days": 14},
            variables={
                "run_id": "stage5-e2e-2024-02",
                "gold_run_id": "stage5-e2e-2024-02",
                "actual_pipeline_run_id": "adf-run-001",
                "aml_output_id": "stage5-e2e-2024-02/adf-run-001",
                "effective_watermark": "2024-02",
            },
            outputs={},
        )
        self.assertIsInstance(rendered, dict)
        props = rendered["properties"]
        self.assertIn("InputData", props)
        self.assertIn("OutputData", props)
        self.assertNotIn("inputs", props)
        self.assertNotIn("outputs", props)

        comp = yaml.safe_load((BASE_DIR / "azureml" / "pipeline_component.yml").read_text(encoding="utf-8"))
        comp_inputs = set(comp["inputs"].keys())
        comp_outputs = set(comp["outputs"].keys())

        in_data = props["InputData"]
        self.assertTrue(set(in_data.keys()).issubset(comp_inputs))
        self.assertEqual(
            in_data["gold_timeseries_input"],
            {
                "JobInputType": "UriFolder",
                "Uri": "azureml://datastores/adls_nyctaxi/paths/gold/ml_timeseries_input/run_id=stage5-e2e-2024-02/",
            },
        )
        for lit_name, expected_val in (
            ("run_id", "stage5-e2e-2024-02"),
            ("actual_pipeline_run_id", "adf-run-001"),
            ("output_run_path", "stage5-e2e-2024-02/adf-run-001"),
            ("data_watermark", "2024-02"),
            ("data_mode", "historical_replay"),
        ):
            self.assertEqual(in_data[lit_name], {"JobInputType": "Literal", "Value": expected_val})

        self.assertEqual(in_data["horizon_days"]["JobInputType"], "Literal")
        self.assertIs(type(in_data["horizon_days"]["Value"]), int)
        self.assertEqual(in_data["horizon_days"]["Value"], 14)

        out_data = props["OutputData"]
        self.assertEqual(set(out_data.keys()), comp_outputs)
        expected_out_uri = (
            "azureml://datastores/workspaceblobstore/paths/"
            "nyctaxi/batch_outputs/stage5-e2e-2024-02/adf-run-001/"
        )
        self.assertEqual(
            out_data["forecast_output"],
            {
                "JobOutputType": "UriFolder",
                "Uri": expected_out_uri,
            },
        )

        # Output URI differs when attempt or actual run ID changes (unique per attempt)
        rendered_2 = self._eval_adf_expr(
            body_expr,
            parameters={"data_mode": "historical_replay", "horizon_days": 14},
            variables={
                "run_id": "stage5-e2e-2024-02",
                "gold_run_id": "stage5-e2e-2024-02",
                "actual_pipeline_run_id": "adf-run-002",
                "aml_output_id": "stage5-e2e-2024-02/adf-run-002",
                "effective_watermark": "2024-02",
            },
            outputs={},
        )
        self.assertNotEqual(
            rendered["properties"]["OutputData"]["forecast_output"]["Uri"],
            rendered_2["properties"]["OutputData"]["forecast_output"]["Uri"],
        )

        deploy_cfg = yaml.safe_load((BASE_DIR / "azureml" / "deployment.yml").read_text(encoding="utf-8"))
        self.assertEqual(deploy_cfg["type"], "pipeline")
        self.assertEqual(deploy_cfg["component"], "pipeline_component.yml")

    @staticmethod
    def _eval_adf_expr(
        expr: str | dict,
        *,
        variables: dict,
        outputs: dict,
        parameters: dict,
        item=None,
        pipeline_run_id: str = "adf-run-0",
        pipeline_group_id: str = "",
    ):
        """Minimal ADF expression evaluator for testing actual pipeline JSON expressions."""
        if isinstance(expr, dict):
            expr = expr.get("value", "")
        if not isinstance(expr, str) or not expr.startswith("@"):
            return expr
        src = expr[1:].strip()

        def _parse_args(inner: str) -> list[str]:
            args, cur, depth, in_str = [], [], 0, False
            i = 0
            while i < len(inner):
                ch = inner[i]
                if ch == "'" and (i == 0 or inner[i - 1] != "\\"):
                    in_str = not in_str
                    cur.append(ch)
                elif not in_str:
                    if ch == "(":
                        depth += 1
                        cur.append(ch)
                    elif ch == ")":
                        depth -= 1
                        cur.append(ch)
                    elif ch == "," and depth == 0:
                        args.append("".join(cur).strip())
                        cur = []
                        i += 1
                        continue
                    else:
                        cur.append(ch)
                else:
                    cur.append(ch)
                i += 1
            if cur:
                args.append("".join(cur).strip())
            return args

        def _lookup_path(base, suffix: str):
            val = base
            if suffix.startswith("[") and "]" in suffix:
                idx_end = suffix.find("]")
                idx = int(suffix[1:idx_end])
                val = val[idx] if isinstance(val, (list, tuple)) and 0 <= idx < len(val) else None
                suffix = suffix[idx_end + 1:]
            for part in [p for p in suffix.lstrip("?.").split(".") if p and p != "?"]:
                optional = part.endswith("?")
                key = part[:-1] if optional else part
                if isinstance(val, dict) and key in val:
                    val = val[key]
                elif optional or (val is None):
                    return None
                else:
                    return None
            return val

        def _ev(tok: str):
            tok = tok.strip()
            if tok.startswith("'") and tok.endswith("'"):
                return tok[1:-1]
            if tok.lstrip("-").isdigit():
                return int(tok)
            if tok in ("true", "false"):
                return tok == "true"
            if tok == "pipeline().RunId":
                return pipeline_run_id
            if tok == "pipeline().GroupId":
                return pipeline_group_id
            if tok == "item()" or tok.startswith("item().") or tok.startswith("item()?."):
                return _lookup_path(item, tok[len("item()"):])
            if tok.startswith("activity("):
                idx = tok.find(")")
                act_name = _ev(tok[len("activity("):idx])
                return _lookup_path({"output": outputs.get(act_name)}, tok[idx + 1:])
            if tok.startswith("variables("):
                idx = tok.find(")")
                var_name = _ev(tok[len("variables("):idx])
                return variables.get(var_name)
            if tok.startswith("pipeline().parameters."):
                return parameters[tok.split("pipeline().parameters.", 1)[1]]

            lp = tok.find("(")
            if lp == -1:
                raise ValueError(f"Unsupported ADF token: {tok}")
            depth = 0
            in_str = False
            rp = -1
            for i in range(lp, len(tok)):
                ch = tok[i]
                if ch == "'":
                    in_str = not in_str
                elif not in_str:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            rp = i
                            break
            if rp == -1:
                raise ValueError(f"Unsupported ADF token: {tok}")
            fn = tok[:lp].strip()
            args = [_ev(a) for a in _parse_args(tok[lp + 1:rp])]
            tail = tok[rp + 1:]

            def _apply_fn():
                if fn == "coalesce":
                    return next((a for a in args if a is not None), None)
                if fn == "if":
                    return args[1] if args[0] else args[2]
                if fn == "empty":
                    return args[0] is None or args[0] == "" or args[0] == []
                if fn == "trim":
                    return "" if args[0] is None else str(args[0]).strip()
                if fn == "string":
                    return "" if args[0] is None else str(args[0])
                if fn == "int":
                    return int(args[0])
                if fn == "add":
                    return args[0] + args[1]
                if fn == "sub":
                    return args[0] - args[1]
                if fn == "mul":
                    return args[0] * args[1]
                if fn == "div":
                    return int(args[0]) // int(args[1])
                if fn == "mod":
                    return int(args[0]) % int(args[1])
                if fn == "split":
                    return str(args[0]).split(args[1])
                if fn == "skip":
                    return args[0][args[1]:] if args[0] else []
                if fn == "substring":
                    return str(args[0])[args[1]:args[1] + args[2]]
                if fn == "first":
                    return args[0][0] if args[0] else None
                if fn == "last":
                    return args[0][-1] if args[0] else ""
                if fn == "length":
                    return len(args[0])
                if fn == "endsWith":
                    return str(args[0]).endswith(str(args[1]))
                if fn == "not":
                    return not bool(args[0])
                if fn == "and":
                    return all(bool(a) for a in args)
                if fn == "or":
                    return any(bool(a) for a in args)
                if fn == "contains":
                    return args[1] in args[0]
                if fn == "equals":
                    return args[0] == args[1]
                if fn == "greater":
                    return args[0] > args[1]
                if fn == "greaterOrEquals":
                    return args[0] >= args[1]
                if fn == "lessOrEquals":
                    return args[0] <= args[1]
                if fn == "min":
                    return min(args)
                if fn == "max":
                    return max(args)
                if fn == "json":
                    return json.loads(args[0])
                if fn == "createArray":
                    return list(args)
                if fn == "range":
                    return list(range(int(args[0]), int(args[0]) + int(args[1])))
                if fn == "concat":
                    return "".join("" if a is None else str(a) for a in args)
                raise ValueError(f"Unsupported ADF function: {fn}")

            res = _apply_fn()
            return _lookup_path(res, tail) if tail else res

        return _ev(src)

    def _run_aml_polling_simulation(self, invoke_output: dict, poll_outputs: list[dict]):
        activities = {a["name"]: a for a in self.pipeline["properties"]["activities"]}
        submit_inner = {
            a["name"]: a
            for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }
        params = {
            "aml_resource_uri": (
                "https://management.azure.com/subscriptions/sub-1/resourceGroups/rg-1"
                "/providers/Microsoft.MachineLearningServices/workspaces/ml-nyctaxi-ea/jobs"
            )
        }
        outputs = {"Invoke_AML_Batch_Endpoint": invoke_output}
        variables = {
            "aml_active_count": "0",
            "aml_completed_count": "0",
            "aml_same_output_count": "0",
            "aml_active_job_record": "",
            "aml_completed_job_record": "",
            "aml_same_output_job_record": "",
            "aml_output_id": "run-0/adf-run-0",
        }

        variables["aml_existing_job_id"] = self._eval_adf_expr(
            submit_inner["SetSubmittedAMLJobId"]["typeProperties"]["value"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        variables["aml_existing_job_status"] = self._eval_adf_expr(
            submit_inner["SetSubmittedAMLJobStatus"]["typeProperties"]["value"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        variables["aml_job_id"] = self._eval_adf_expr(
            activities["SetAMLJobId"]["typeProperties"]["value"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        id_valid = self._eval_adf_expr(
            activities["ValidateAMLJobId"]["typeProperties"]["expression"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        if not id_valid:
            return {"stage": "FailMissingAMLJobId", "variables": variables, "poll_urls": []}

        variables["aml_job_status"] = self._eval_adf_expr(
            activities["InitAMLJobStatus"]["typeProperties"]["value"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        variables["aml_not_responding_count"] = activities["InitAMLNotRespondingCount"]["typeProperties"]["value"]
        variables["aml_job_error"] = activities["InitAMLJobError"]["typeProperties"]["value"]

        until_act = activities["Wait_For_AML_Job"]
        until_expr = until_act["typeProperties"]["expression"]["value"]
        inner = {a["name"]: a for a in until_act["typeProperties"]["activities"]}
        poll_urls = []
        for poll_out in poll_outputs:
            outputs["PollAMLJobStatus"] = poll_out
            poll_url = self._eval_adf_expr(
                inner["PollAMLJobStatus"]["typeProperties"]["url"]["value"],
                variables=variables, outputs=outputs, parameters=params,
            )
            poll_urls.append(poll_url)
            variables["aml_job_status"] = self._eval_adf_expr(
                inner["UpdateAMLJobStatus"]["typeProperties"]["value"]["value"],
                variables=variables, outputs=outputs, parameters=params,
            )
            variables["aml_job_error"] = self._eval_adf_expr(
                inner["UpdateAMLJobError"]["typeProperties"]["value"]["value"],
                variables=variables, outputs=outputs, parameters=params,
            )
            variables["aml_not_responding_next"] = self._eval_adf_expr(
                inner["ComputeNotRespondingNext"]["typeProperties"]["value"]["value"],
                variables=variables, outputs=outputs, parameters=params,
            )
            variables["aml_not_responding_count"] = self._eval_adf_expr(
                inner["CommitNotRespondingCount"]["typeProperties"]["value"]["value"],
                variables=variables, outputs=outputs, parameters=params,
            )
            should_exit = self._eval_adf_expr(
                until_expr, variables=variables, outputs=outputs, parameters=params
            )
            if should_exit:
                break

        verified = self._eval_adf_expr(
            activities["VerifyAMLJobCompleted"]["typeProperties"]["expression"]["value"],
            variables=variables, outputs=outputs, parameters=params,
        )
        fail_msg = None
        if not verified:
            fail_act = activities["VerifyAMLJobCompleted"]["typeProperties"]["ifFalseActivities"][0]
            fail_msg = self._eval_adf_expr(
                fail_act["typeProperties"]["message"],
                variables=variables, outputs=outputs, parameters=params,
            )
        return {
            "stage": "Completed" if verified else "FailAMLJob",
            "verified": verified,
            "fail_message": fail_msg,
            "variables": variables,
            "poll_urls": poll_urls,
        }

    def test_aml_job_id_extraction_and_polling_contracts(self):
        activities = {a["name"]: a for a in self.pipeline["properties"]["activities"]}
        submit_inner = {
            a["name"]: a
            for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }

        # 10) Web Activity asynchronous behavior matches manual Wait_For_AML_Job polling
        invoke_tp = submit_inner["Invoke_AML_Batch_Endpoint"]["typeProperties"]
        self.assertTrue(invoke_tp.get("turnOffAsync"))
        self.assertEqual(activities["ValidateAMLJobId"]["dependsOn"][0]["activity"], "SetAMLJobId")
        self.assertEqual(activities["Wait_For_AML_Job"]["dependsOn"][0]["activity"], "InitAMLJobError")

        # 1) Job ID extracted from output.name & 9) no double ARM resource ID in polling URL
        res_name = self._run_aml_polling_simulation(
            {"name": "batchjob-abc", "id": "/subscriptions/sub-1/resourceGroups/rg-1/jobs/batchjob-abc"},
            [{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_name["variables"]["aml_job_id"], "batchjob-abc")
        self.assertEqual(res_name["stage"], "Completed")
        self.assertEqual(res_name["poll_urls"][0].count("/subscriptions/"), 1)
        self.assertTrue(res_name["poll_urls"][0].endswith("/jobs/batchjob-abc?api-version=2024-04-01"))

        # 2) Fallback extracts final segment from ARM resource ID when name is empty/missing
        res_fallback = self._run_aml_polling_simulation(
            {"name": "", "id": "/subscriptions/sub-1/resourceGroups/rg-1/jobs/batchjob-xyz"},
            [{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_fallback["variables"]["aml_job_id"], "batchjob-xyz")
        self.assertEqual(res_fallback["poll_urls"][0].count("/subscriptions/"), 1)
        self.assertTrue(res_fallback["poll_urls"][0].endswith("/jobs/batchjob-xyz?api-version=2024-04-01"))

        # 3) Missing both name and id fails before polling
        res_empty = self._run_aml_polling_simulation({}, [{"properties": {"status": "Completed"}}])
        self.assertEqual(res_empty["stage"], "FailMissingAMLJobId")
        self.assertEqual(res_empty["poll_urls"], [])

        # 4) All active nonterminal statuses keep polling until Completed
        active_statuses = [
            "NotStarted", "Starting", "Provisioning", "Preparing",
            "Queued", "Running", "Finalizing", "CancelRequested",
        ]
        res_active = self._run_aml_polling_simulation(
            {"name": "job-active"},
            [{"properties": {"status": st}} for st in active_statuses] + [{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(len(res_active["poll_urls"]), len(active_statuses) + 1)
        self.assertEqual(res_active["stage"], "Completed")

        # 5) NotResponding has bounded tolerance (4 consecutive) and resets when recovered
        res_recover = self._run_aml_polling_simulation(
            {"name": "job-recover"},
            [
                {"properties": {"status": "NotResponding"}},
                {"properties": {"status": "NotResponding"}},
                {"properties": {"status": "Running"}},
                {"properties": {"status": "NotResponding"}},
                {"properties": {"status": "NotResponding"}},
                {"properties": {"status": "NotResponding"}},
                {"properties": {"status": "Completed"}},
            ],
        )
        self.assertEqual(res_recover["stage"], "Completed")
        self.assertEqual(res_recover["variables"]["aml_not_responding_count"], "0")
        self.assertEqual(len(res_recover["poll_urls"]), 7)

        res_stuck_nr = self._run_aml_polling_simulation(
            {"name": "job-nr-fail"},
            [{"properties": {"status": "NotResponding"}} for _ in range(6)],
        )
        self.assertEqual(len(res_stuck_nr["poll_urls"]), 5)
        self.assertEqual(res_stuck_nr["stage"], "FailAMLJob")
        self.assertIn("job-nr-fail", res_stuck_nr["fail_message"])
        self.assertIn("NotResponding", res_stuck_nr["fail_message"])

        # 6) Paused and Unknown stop immediately without 4-hour loop & 8) include Job ID and status
        res_paused = self._run_aml_polling_simulation(
            {"name": "job-paused"}, [{"properties": {"status": "Paused"}}, {"properties": {"status": "Running"}}]
        )
        self.assertEqual(len(res_paused["poll_urls"]), 1)
        self.assertEqual(res_paused["stage"], "FailAMLJob")
        self.assertIn("job-paused", res_paused["fail_message"])
        self.assertIn("Paused", res_paused["fail_message"])
        self.assertIn("manual intervention", res_paused["fail_message"])

        res_unknown = self._run_aml_polling_simulation(
            {"name": "job-unknown"}, [{"properties": {}}, {"properties": {"status": "Running"}}]
        )
        self.assertEqual(len(res_unknown["poll_urls"]), 1)
        self.assertEqual(res_unknown["stage"], "FailAMLJob")
        self.assertIn("job-unknown", res_unknown["fail_message"])
        self.assertIn("Unknown", res_unknown["fail_message"])

        # 7) Only Completed passes VerifyAMLJobCompleted; Failed & Canceled fail with cause
        res_failed = self._run_aml_polling_simulation(
            {"name": "job-failed"},
            [{"properties": {"status": "Failed", "error": {"message": "OOM on compute"}}}],
        )
        self.assertEqual(res_failed["stage"], "FailAMLJob")
        self.assertIn("job-failed", res_failed["fail_message"])
        self.assertIn("Failed", res_failed["fail_message"])
        self.assertIn("OOM on compute", res_failed["fail_message"])

        res_canceled = self._run_aml_polling_simulation(
            {"name": "job-canceled"}, [{"properties": {"status": "Canceled"}}]
        )
        self.assertEqual(res_canceled["stage"], "FailAMLJob")
        self.assertIn("job-canceled", res_canceled["fail_message"])
        self.assertIn("Canceled", res_canceled["fail_message"])

    def _run_aml_idempotency_simulation(
        self,
        *,
        pipeline_run_id="adf-run-001",
        pipeline_group_id="",
        logical_execution_id="",
        aml_output_attempt="",
        initial_job_pages=None,
        post_behavior="succeed",
        post_response=None,
        recovery_job_pages=None,
        poll_statuses=None,
        validation_output=None,
    ):
        pipeline = _load(PIPELINE_PATH)
        props = pipeline["properties"]
        root_activities = {a["name"]: a for a in props["activities"]}
        params = {
            name: spec.get("defaultValue", "")
            for name, spec in props.get("parameters", {}).items()
        }
        params["logical_execution_id"] = logical_execution_id
        params["aml_output_attempt"] = aml_output_attempt
        params["aml_resource_uri"] = (
            "https://management.azure.com/subscriptions/sub/resourceGroups/rg/"
            "providers/Microsoft.MachineLearningServices/workspaces/ws/jobs"
        )
        params["aml_batch_scoring_uri"] = (
            "https://ml-endpoint.example.com/subscriptions/sub/resourceGroups/rg/"
            "providers/Microsoft.MachineLearningServices/workspaces/ws/"
            "batchEndpoints/ep/jobs"
        )

        variables = {
            name: spec.get("defaultValue", "")
            for name, spec in props.get("variables", {}).items()
        }
        acts = {}
        search_urls = {}

        def ev(expr, item=None):
            raw_expr = expr["value"] if isinstance(expr, dict) else expr
            return self._eval_adf_expr(
                raw_expr,
                parameters=params,
                variables=variables,
                outputs=acts,
                item=item,
                pipeline_run_id=pipeline_run_id,
                pipeline_group_id=pipeline_group_id,
            )

        def run_set_var(act):
            tp = act["typeProperties"]
            variables[tp["variableName"]] = ev(tp["value"])

        def run_filter(act):
            tp = act["typeProperties"]
            items = ev(tp["items"]) or []
            matched = [it for it in items if bool(ev(tp["condition"], item=it))]
            acts[act["name"]] = {"Value": matched, "value": matched}

        def run_job_search_loop(loop_act, pages):
            tp = loop_act["typeProperties"]
            inner = tp["activities"]
            page_idx = 0
            while True:
                for sub in inner:
                    sname = sub["name"]
                    if sub["type"] == "WebActivity":
                        url = ev(sub["typeProperties"]["url"])
                        search_urls[sname] = url
                        page = pages[page_idx] if page_idx < len(pages) else {"value": []}
                        acts[sname] = {
                            "value": page.get("value", []),
                            "nextLink": page.get("nextLink"),
                        }
                        page_idx += 1
                    elif sub["type"] == "Filter":
                        run_filter(sub)
                    elif sub["type"] == "SetVariable":
                        run_set_var(sub)
                    else:
                        raise AssertionError(f"Unexpected activity type in search loop: {sub['type']}")
                if bool(ev(tp["expression"])):
                    break

        post_calls = 0
        poll_calls = 0
        copied_staging = False
        validated = False
        published_immutable = False
        published_latest = False
        published_registry = False
        post_body_expr = ""

        # 1. Actual run tracking, Logical RunId & initial AML output ID
        run_set_var(root_activities["SetActualPipelineRunId"])
        run_set_var(root_activities["SetRunId"])
        run_set_var(root_activities["SetGoldRunId"])
        run_set_var(root_activities["SetAMLOutputId"])
        run_set_var(root_activities["SnapshotInitialAMLOutputId"])
        for name in (
            "InitAMLNextLink",
            "InitAMLActiveCount",
            "InitAMLCompletedCount",
            "InitAMLSameOutputCount",
            "InitAMLActiveJobRecord",
            "InitAMLCompletedJobRecord",
            "InitAMLSameOutputJobRecord",
            "InitExistingAMLJobId",
            "InitExistingAMLJobStatus",
            "InitAMLSearchPages",
        ):
            run_set_var(root_activities[name])

        # 2. Pre-submit ARM Jobs List correlation lookup (R1 + R2)
        initial_pages = list(initial_job_pages or [{"value": []}])
        run_job_search_loop(root_activities["FindExistingAMLJobLoop"], initial_pages)

        complete_if = root_activities["CheckAMLJobSearchComplete"]
        if not bool(ev(complete_if["typeProperties"]["expression"])):
            fail_act = complete_if["typeProperties"]["ifFalseActivities"][0]
            return {
                "stage": fail_act["name"],
                "error_code": fail_act["typeProperties"]["errorCode"],
                "fail_message": ev(fail_act["typeProperties"]["message"]),
                "post_calls": post_calls,
                "poll_calls": poll_calls,
                "variables": dict(variables),
                "copied_staging": copied_staging,
                "published_immutable": published_immutable,
                "published_latest": published_latest,
                "published_registry": published_registry,
            }

        # 3. Duplicate / cross-attempt conflict guard
        dup_if = root_activities["CheckDuplicateAMLCorrelation"]
        if not bool(ev(dup_if["typeProperties"]["expression"])):
            fail_act = dup_if["typeProperties"]["ifFalseActivities"][0]
            return {
                "stage": fail_act["name"],
                "error_code": fail_act["typeProperties"]["errorCode"],
                "fail_message": ev(fail_act["typeProperties"]["message"]),
                "post_calls": post_calls,
                "poll_calls": poll_calls,
                "variables": dict(variables),
                "copied_staging": copied_staging,
                "published_immutable": published_immutable,
                "published_latest": published_latest,
                "published_registry": published_registry,
            }

        # 4. Submit POST only if 0 active, 0 completed, 0 same-output jobs
        submit_if = root_activities["CheckShouldSubmitAMLJob"]
        submit_failed = False
        if bool(ev(submit_if["typeProperties"]["expression"])):
            for sub in submit_if["typeProperties"]["ifTrueActivities"]:
                if sub["name"] == "Invoke_AML_Batch_Endpoint":
                    self.assertEqual(sub["policy"]["retry"], 0)
                    self.assertTrue(sub["typeProperties"].get("turnOffAsync"))
                    post_body_expr = sub["typeProperties"]["body"]["value"]
                    post_calls += 1
                    if post_behavior == "fail":
                        submit_failed = True
                        break
                    acts[sub["name"]] = post_response or {"name": "submitted-job-1"}
                elif sub["type"] == "SetVariable":
                    run_set_var(sub)

        # 5. Ambiguous POST recovery branch (runs only when CheckShouldSubmitAMLJob failed)
        waited_seconds = 0
        if submit_failed:
            wait_act = root_activities["WaitBeforeAmbiguousLookup"]
            waited_seconds = wait_act["typeProperties"]["waitTimeInSeconds"]
            run_set_var(root_activities["ResetAMLNextLinkAmbiguous"])
            run_set_var(root_activities["ResetAMLSearchPagesAmbiguous"])
            rec_pages = list(recovery_job_pages or [{"value": []}])
            run_job_search_loop(root_activities["RecoverAmbiguousAMLJobLoop"], rec_pages)

            ambig_complete = root_activities["CheckAmbiguousSearchComplete"]
            if not bool(ev(ambig_complete["typeProperties"]["expression"])):
                fail_act = ambig_complete["typeProperties"]["ifFalseActivities"][0]
                return {
                    "stage": fail_act["name"],
                    "error_code": fail_act["typeProperties"]["errorCode"],
                    "fail_message": ev(fail_act["typeProperties"]["message"]),
                    "post_calls": post_calls,
                    "poll_calls": poll_calls,
                    "waited_seconds": waited_seconds,
                    "variables": dict(variables),
                    "copied_staging": copied_staging,
                    "published_immutable": published_immutable,
                    "published_latest": published_latest,
                    "published_registry": published_registry,
                }

            verify_rec = root_activities["VerifyAmbiguousRecoveryResult"]
            if not bool(ev(verify_rec["typeProperties"]["expression"])):
                fail_act = verify_rec["typeProperties"]["ifFalseActivities"][0]
                return {
                    "stage": fail_act["name"],
                    "error_code": fail_act["typeProperties"]["errorCode"],
                    "fail_message": ev(fail_act["typeProperties"]["message"]),
                    "post_calls": post_calls,
                    "poll_calls": poll_calls,
                    "waited_seconds": waited_seconds,
                    "variables": dict(variables),
                    "copied_staging": copied_staging,
                    "published_immutable": published_immutable,
                    "published_latest": published_latest,
                    "published_registry": published_registry,
                }

        # 6. Join + Job ID validation + Resolved Output ID + Polling
        run_set_var(root_activities["SetAMLJobId"])
        val_id_if = root_activities["ValidateAMLJobId"]
        if not bool(ev(val_id_if["typeProperties"]["expression"])):
            fail_act = val_id_if["typeProperties"]["ifFalseActivities"][0]
            return {
                "stage": fail_act["name"],
                "fail_message": ev(fail_act["typeProperties"]["message"]),
                "post_calls": post_calls,
                "poll_calls": poll_calls,
                "variables": dict(variables),
            }
        run_set_var(root_activities["SetResolvedAMLOutputId"])

        for name in ("InitAMLJobStatus", "InitAMLNotRespondingCount", "InitAMLJobError"):
            run_set_var(root_activities[name])

        wait_loop = root_activities["Wait_For_AML_Job"]
        statuses = list(poll_statuses or [{"properties": {"status": "Completed"}}])
        idx = 0
        while True:
            for sub in wait_loop["typeProperties"]["activities"]:
                if sub["name"] == "PollAMLJobStatus":
                    resp = statuses[min(idx, len(statuses) - 1)]
                    acts["PollAMLJobStatus"] = resp
                    poll_calls += 1
                    idx += 1
                elif sub["type"] == "SetVariable":
                    run_set_var(sub)
            if bool(ev(wait_loop["typeProperties"]["expression"])):
                break

        verify_if = root_activities["VerifyAMLJobCompleted"]
        if not bool(ev(verify_if["typeProperties"]["expression"])):
            fail_act = verify_if["typeProperties"]["ifFalseActivities"][0]
            return {
                "stage": fail_act["name"],
                "error_code": fail_act["typeProperties"]["errorCode"],
                "fail_message": ev(fail_act["typeProperties"]["message"]),
                "post_calls": post_calls,
                "poll_calls": poll_calls,
                "waited_seconds": waited_seconds,
                "variables": dict(variables),
                "copied_staging": copied_staging,
                "published_immutable": published_immutable,
                "published_latest": published_latest,
                "published_registry": published_registry,
            }

        # 7. Isolated ADLS staging -> Validation -> Immutable Publish -> Pointer -> Registry -> Cursor
        copy_act = root_activities["Copy_AML_Output_To_ADLS_Staging"]
        staging_in_param = ev(copy_act["inputs"][0]["parameters"]["run_id"])
        staging_out_param = ev(copy_act["outputs"][0]["parameters"]["run_id"])
        copied_staging = True

        val_act = root_activities["Validate_Forecast_Output"]
        val_param = ev(val_act["typeProperties"]["dataset"]["parameters"]["run_id"])
        acts["Validate_Forecast_Output"] = validation_output or {
            "firstRow": {
                "run_id": variables["run_id"],
                "snapshot_blob": f"gold/published/runs/{variables['aml_output_id']}/analytics_snapshot.json",
                "forecasts": [{"zone": 1, "yhat": 10.0}],
            }
        }
        validated = True

        pub_if = root_activities["Publish_Atomic_Snapshot_Pointer"]
        self.assertIn(
            "Validate_Forecast_Output",
            {d["activity"] for d in pub_if.get("dependsOn", [])},
        )
        immutable_in_param = ""
        immutable_out_param = ""
        pointer_src_param = ""
        registry_src_param = ""
        if bool(ev(pub_if["typeProperties"]["expression"])):
            for sub in pub_if["typeProperties"]["ifTrueActivities"]:
                if sub["name"] == "PublishImmutableRunSnapshot":
                    immutable_in_param = ev(sub["inputs"][0]["parameters"]["run_id"])
                    immutable_out_param = ev(sub["outputs"][0]["parameters"]["run_id"])
                    published_immutable = True
                elif sub["name"] == "CommitLatestPointer":
                    deps = {d["activity"] for d in sub.get("dependsOn", [])}
                    self.assertIn("VerifyImmutableRunSnapshot", deps)
                    pointer_src_param = ev(sub["inputs"][0]["parameters"]["run_id"])
                    published_latest = True
                elif sub["name"] == "CommitRegistryState":
                    deps = {d["activity"] for d in sub.get("dependsOn", [])}
                    self.assertIn("CommitLatestPointer", deps)
                    registry_src_param = ev(sub["inputs"][0]["parameters"]["run_id"])
                    published_registry = True
        else:
            fail_act = pub_if["typeProperties"]["ifFalseActivities"][0]
            return {
                "stage": fail_act["name"],
                "fail_message": ev(fail_act["typeProperties"]["message"]),
                "post_calls": post_calls,
                "poll_calls": poll_calls,
                "copied_staging": copied_staging,
                "validated": validated,
                "published_immutable": published_immutable,
                "published_latest": published_latest,
                "published_registry": published_registry,
                "variables": dict(variables),
            }

        cursor_act = root_activities["Commit_Replay_Cursor"]["typeProperties"]["ifTrueActivities"][0]
        cursor_run_id = ev(cursor_act["typeProperties"]["parameters"]["run_id"]["value"])
        cursor_actual_id = ev(
            cursor_act["typeProperties"]["parameters"]["actual_pipeline_run_id"]["value"]
        )

        return {
            "stage": "Completed",
            "post_calls": post_calls,
            "poll_calls": poll_calls,
            "waited_seconds": waited_seconds,
            "post_body_expr": post_body_expr,
            "staging_in_param": staging_in_param,
            "staging_out_param": staging_out_param,
            "val_param": val_param,
            "immutable_in_param": immutable_in_param,
            "immutable_out_param": immutable_out_param,
            "pointer_src_param": pointer_src_param,
            "registry_src_param": registry_src_param,
            "copied_staging": copied_staging,
            "validated": validated,
            "published_immutable": published_immutable,
            "published_latest": published_latest,
            "published_registry": published_registry,
            "cursor_run_id": cursor_run_id,
            "cursor_actual_id": cursor_actual_id,
            "variables": dict(variables),
            "search_url": search_urls.get("ListAMLJobsPage", ""),
        }

    def test_aml_idempotency_reattachment_and_recovery_contracts(self):
        def _make_job(
            name,
            run_id,
            output_id=None,
            status="Running",
            job_type="Pipeline",
        ):
            out_val = output_id or run_id
            return {
                "name": name,
                "id": f"/subscriptions/sub/jobs/{name}",
                "properties": {
                    "status": status,
                    "jobType": job_type,
                    "inputs": {"run_id": {"value": run_id}},
                    "outputs": {
                        "forecast_output": {
                            "uri": (
                                "azureml://datastores/workspaceblobstore/paths/"
                                f"nyctaxi/batch_outputs/{out_val}/"
                            )
                        }
                    },
                },
            }

        # 1. Fresh run: retry=0, turnOffAsync=True, POST once, isolated staging -> immutable runs/<logical>/<actual>/
        res_fresh = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-fresh-01",
            pipeline_group_id="grp-fresh-01",
            initial_job_pages=[{"value": []}],
            post_response={"name": "aml-job-fresh-01"},
            poll_statuses=[
                {"properties": {"status": "Running"}},
                {"properties": {"status": "Completed"}},
            ],
        )
        self.assertEqual(res_fresh["stage"], "Completed")
        self.assertEqual(res_fresh["post_calls"], 1)
        self.assertEqual(res_fresh["poll_calls"], 2)
        self.assertEqual(res_fresh["variables"]["actual_pipeline_run_id"], "adf-fresh-01")
        self.assertEqual(res_fresh["variables"]["run_id"], "grp-fresh-01")
        self.assertEqual(res_fresh["variables"]["aml_output_id"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["staging_in_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["staging_out_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["val_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["immutable_in_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["immutable_out_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["pointer_src_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["registry_src_param"], "grp-fresh-01/adf-fresh-01")
        self.assertEqual(res_fresh["cursor_run_id"], "grp-fresh-01")
        self.assertEqual(res_fresh["cursor_actual_id"], "adf-fresh-01")
        self.assertIn("actual_pipeline_run_id", res_fresh["post_body_expr"])
        self.assertIn("output_run_path", res_fresh["post_body_expr"])
        self.assertIn("jobType=Pipeline", res_fresh["search_url"])
        self.assertTrue(res_fresh["copied_staging"])
        self.assertTrue(res_fresh["published_immutable"])
        self.assertTrue(res_fresh["published_latest"])
        self.assertTrue(res_fresh["published_registry"])

        # 2. Cross-attempt reattachment (active job from earlier attempt even if new attempt/RunId differs)
        res_cross_active = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-rerun-02",
            pipeline_group_id="grp-active-02",
            aml_output_attempt="attempt-2",
            initial_job_pages=[
                {
                    "value": [
                        _make_job(
                            "existing-running-job",
                            "grp-active-02",
                            output_id="grp-active-02/adf-initial-01",
                            status="Running",
                        )
                    ]
                }
            ],
            poll_statuses=[
                {"properties": {"status": "Running"}},
                {"properties": {"status": "Completed"}},
            ],
        )
        self.assertEqual(res_cross_active["stage"], "Completed")
        self.assertEqual(res_cross_active["post_calls"], 0)
        self.assertEqual(res_cross_active["variables"]["aml_job_id"], "existing-running-job")
        self.assertEqual(res_cross_active["variables"]["aml_output_id"], "grp-active-02/adf-initial-01")
        self.assertEqual(res_cross_active["immutable_out_param"], "grp-active-02/adf-initial-01")
        self.assertEqual(res_cross_active["cursor_actual_id"], "adf-rerun-02")

        # 3. Cross-attempt reattachment (existing Completed job on earlier attempt) -> no second training
        res_cross_completed = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-rerun-03",
            logical_execution_id="exec-done-03",
            aml_output_attempt="attempt-3",
            initial_job_pages=[
                {
                    "value": [
                        _make_job(
                            "existing-done-job",
                            "exec-done-03",
                            output_id="exec-done-03/adf-orig-03",
                            status="Completed",
                        )
                    ]
                }
            ],
            poll_statuses=[{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_cross_completed["stage"], "Completed")
        self.assertEqual(res_cross_completed["post_calls"], 0)
        self.assertEqual(res_cross_completed["variables"]["aml_job_id"], "existing-done-job")
        self.assertEqual(res_cross_completed["immutable_out_param"], "exec-done-03/adf-orig-03")
        self.assertTrue(res_cross_completed["published_latest"])
        self.assertTrue(res_cross_completed["published_registry"])

        # 4. Duplicate active OR duplicate Completed OR active+Completed conflict -> DUPLICATE_AML_JOB_CORRELATION
        res_dup_active = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-dup-active",
            logical_execution_id="exec-dup-active",
            initial_job_pages=[
                {
                    "value": [
                        _make_job("act-1", "exec-dup-active", output_id="exec-dup-active/a1", status="Running"),
                        _make_job("act-2", "exec-dup-active", output_id="exec-dup-active/a2", status="Queued"),
                    ]
                }
            ],
        )
        self.assertEqual(res_dup_active["stage"], "FailDuplicateAMLJobCorrelation")
        self.assertEqual(res_dup_active["error_code"], "DUPLICATE_AML_JOB_CORRELATION")
        self.assertEqual(res_dup_active["post_calls"], 0)

        res_dup_completed = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-dup-done",
            logical_execution_id="exec-dup-done",
            initial_job_pages=[
                {
                    "value": [
                        _make_job("done-1", "exec-dup-done", output_id="exec-dup-done/a1", status="Completed"),
                        _make_job("done-2", "exec-dup-done", output_id="exec-dup-done/a2", status="Completed"),
                    ]
                }
            ],
        )
        self.assertEqual(res_dup_completed["stage"], "FailDuplicateAMLJobCorrelation")
        self.assertEqual(res_dup_completed["error_code"], "DUPLICATE_AML_JOB_CORRELATION")
        self.assertEqual(res_dup_completed["post_calls"], 0)

        res_conflict = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-conflict",
            logical_execution_id="exec-conflict",
            initial_job_pages=[
                {
                    "value": [
                        _make_job("done-1", "exec-conflict", output_id="exec-conflict/a1", status="Completed"),
                        _make_job("act-2", "exec-conflict", output_id="exec-conflict/a2", status="Running"),
                    ]
                }
            ],
        )
        self.assertEqual(res_conflict["stage"], "FailDuplicateAMLJobCorrelation")
        self.assertEqual(res_conflict["error_code"], "DUPLICATE_AML_JOB_CORRELATION")
        self.assertEqual(res_conflict["post_calls"], 0)

        # 5. Pagination truncation at 20 pages with nextLink remaining -> fail closed AML_JOB_SEARCH_INCOMPLETE, no POST
        truncated_pages = [
            {"value": [], "nextLink": f"https://management.azure.com/page-{i + 2}"}
            for i in range(20)
        ]
        res_truncated = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-trunc-05",
            logical_execution_id="exec-trunc-05",
            initial_job_pages=truncated_pages,
        )
        self.assertEqual(res_truncated["stage"], "FailAMLJobSearchIncomplete")
        self.assertEqual(res_truncated["error_code"], "AML_JOB_SEARCH_INCOMPLETE")
        self.assertEqual(res_truncated["post_calls"], 0)
        self.assertEqual(res_truncated["variables"]["aml_search_pages"], "20")

        # Ambiguous POST recovery also fails closed with AML_JOB_SEARCH_INCOMPLETE if >20 pages
        res_ambig_truncated = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-ambig-trunc",
            logical_execution_id="exec-ambig-trunc",
            initial_job_pages=[{"value": []}],
            post_behavior="fail",
            recovery_job_pages=truncated_pages,
        )
        self.assertEqual(res_ambig_truncated["stage"], "FailAmbiguousSearchIncomplete")
        self.assertEqual(res_ambig_truncated["error_code"], "AML_JOB_SEARCH_INCOMPLETE")
        self.assertEqual(res_ambig_truncated["post_calls"], 1)

        # 6. Ambiguous POST timeout/failure -> wait, multi-page ARM lookup, reattach without 2nd POST
        res_ambig_found = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-ambig-06",
            logical_execution_id="exec-ambig-06",
            initial_job_pages=[{"value": []}],
            post_behavior="fail",
            recovery_job_pages=[
                {
                    "value": [_make_job("child-cmd", "exec-ambig-06", status="Completed", job_type="Command")],
                    "nextLink": "https://management.azure.com/ambig-p2",
                },
                {
                    "value": [
                        _make_job(
                            "ambig-created-job",
                            "exec-ambig-06",
                            output_id="exec-ambig-06/adf-ambig-06",
                            status="Running",
                        )
                    ]
                },
            ],
            poll_statuses=[{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_ambig_found["stage"], "Completed")
        self.assertEqual(res_ambig_found["post_calls"], 1)
        self.assertEqual(res_ambig_found["waited_seconds"], 15)
        self.assertEqual(res_ambig_found["variables"]["aml_job_id"], "ambig-created-job")

        res_ambig_missing = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-ambig-miss",
            logical_execution_id="exec-ambig-miss",
            initial_job_pages=[{"value": []}],
            post_behavior="fail",
            recovery_job_pages=[{"value": []}],
        )
        self.assertEqual(res_ambig_missing["stage"], "FailAmbiguousSubmission")
        self.assertEqual(res_ambig_missing["error_code"], "AMBIGUOUS_SUBMISSION")
        self.assertEqual(res_ambig_missing["post_calls"], 1)
        self.assertFalse(res_ambig_missing["published_immutable"])

        # 7. Failed attempt isolates new attempt automatically via actual_pipeline_run_id; same-output collision blocks
        res_failed_retry_auto = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-retry-07b",
            pipeline_group_id="grp-fail-07",
            initial_job_pages=[
                {
                    "value": [
                        _make_job(
                            "failed-job-07a",
                            "grp-fail-07",
                            output_id="grp-fail-07/adf-fail-07a",
                            status="Failed",
                        )
                    ]
                }
            ],
            post_response={"name": "retry-job-07b"},
            poll_statuses=[{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_failed_retry_auto["stage"], "Completed")
        self.assertEqual(res_failed_retry_auto["post_calls"], 1)
        self.assertEqual(res_failed_retry_auto["variables"]["aml_output_id"], "grp-fail-07/adf-retry-07b")
        self.assertEqual(res_failed_retry_auto["immutable_out_param"], "grp-fail-07/adf-retry-07b")

        res_same_output_failed = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-same-out-07",
            logical_execution_id="exec-same-07",
            aml_output_attempt="attempt-1",
            initial_job_pages=[
                {
                    "value": [
                        _make_job(
                            "failed-job-07-same",
                            "exec-same-07",
                            output_id="exec-same-07/attempt-1",
                            status="Canceled",
                        )
                    ]
                }
            ],
            poll_statuses=[{"properties": {"status": "Canceled"}}],
        )
        self.assertEqual(res_same_output_failed["stage"], "FailAMLJob")
        self.assertEqual(res_same_output_failed["post_calls"], 0)
        self.assertFalse(res_same_output_failed["copied_staging"])
        self.assertFalse(res_same_output_failed["published_immutable"])
        self.assertFalse(res_same_output_failed["published_latest"])

        # 8. GroupId recovery without explicit logical_execution_id preserves run_id while tracking actual RunId
        res_groupid_recovery = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-recovery-new-999",
            pipeline_group_id="grp-original-08",
            logical_execution_id="",
            initial_job_pages=[
                {
                    "value": [
                        _make_job(
                            "orig-job-08",
                            "grp-original-08",
                            output_id="grp-original-08/adf-orig-001",
                            status="Completed",
                        )
                    ]
                }
            ],
            poll_statuses=[{"properties": {"status": "Completed"}}],
        )
        self.assertEqual(res_groupid_recovery["stage"], "Completed")
        self.assertEqual(res_groupid_recovery["post_calls"], 0)
        self.assertEqual(res_groupid_recovery["variables"]["run_id"], "grp-original-08")
        self.assertEqual(res_groupid_recovery["variables"]["actual_pipeline_run_id"], "adf-recovery-new-999")
        self.assertEqual(res_groupid_recovery["immutable_out_param"], "grp-original-08/adf-orig-001")
        self.assertEqual(res_groupid_recovery["cursor_run_id"], "grp-original-08")
        self.assertEqual(res_groupid_recovery["cursor_actual_id"], "adf-recovery-new-999")

        # 9. Staging validation mismatch blocks immutable publish, latest pointer & registry commit
        res_bad_val = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-badval-09",
            logical_execution_id="exec-badval-09",
            initial_job_pages=[{"value": []}],
            post_response={"name": "job-badval-09"},
            poll_statuses=[{"properties": {"status": "Completed"}}],
            validation_output={
                "firstRow": {
                    "run_id": "wrong-run-id",
                    "snapshot_blob": "gold/published/runs/exec-badval-09/adf-badval-09/analytics_snapshot.json",
                    "forecasts": [],
                }
            },
        )
        self.assertEqual(res_bad_val["stage"], "FailSnapshotValidation")
        self.assertTrue(res_bad_val["copied_staging"])
        self.assertFalse(res_bad_val["published_immutable"])
        self.assertFalse(res_bad_val["published_latest"])
        self.assertFalse(res_bad_val["published_registry"])

        # 10. snapshot_blob mismatch against resolved immutable run path blocks publish
        res_bad_blob = self._run_aml_idempotency_simulation(
            pipeline_run_id="adf-badblob-10",
            logical_execution_id="exec-badblob-10",
            initial_job_pages=[{"value": []}],
            post_response={"name": "job-badblob-10"},
            poll_statuses=[{"properties": {"status": "Completed"}}],
            validation_output={
                "firstRow": {
                    "run_id": "exec-badblob-10",
                    "snapshot_blob": "gold/published/runs/exec-badblob-10/wrong-attempt/analytics_snapshot.json",
                    "forecasts": [{"zone": 1, "yhat": 10.0}],
                }
            },
        )
        self.assertEqual(res_bad_blob["stage"], "FailSnapshotValidation")
        self.assertFalse(res_bad_blob["published_immutable"])
        self.assertFalse(res_bad_blob["published_latest"])

    def test_resume_from_gold_contracts(self):
        props = self.pipeline["properties"]
        params_decl = props["parameters"]
        self.assertEqual(params_decl["resume_from_gold"]["type"], "bool")
        self.assertFalse(params_decl["resume_from_gold"]["defaultValue"])
        self.assertEqual(params_decl["gold_input_run_id"]["type"], "string")
        self.assertEqual(params_decl["gold_input_run_id"]["defaultValue"], "")

        activities = {a["name"]: a for a in props["activities"]}
        set_gold = activities["SetGoldRunId"]
        set_gold_expr = set_gold["typeProperties"]["value"]["value"]
        self.assertEqual(
            self._eval_adf_expr(
                set_gold_expr,
                parameters={"gold_input_run_id": ""},
                variables={"run_id": "stage5-e2e-2024-02"},
                outputs={},
            ),
            "stage5-e2e-2024-02",
        )
        self.assertEqual(
            self._eval_adf_expr(
                set_gold_expr,
                parameters={"gold_input_run_id": "stage6-retrain-2024-04"},
                variables={"run_id": "stage6-skip-2024-04"},
                outputs={},
            ),
            "stage6-retrain-2024-04",
        )

        tlc_items_expr = activities["BronzeLandingTLCParquet"]["typeProperties"]["items"]["value"]
        self.assertEqual(
            self._eval_adf_expr(
                tlc_items_expr,
                parameters={
                    "resume_from_gold": True,
                    "period_start": "2022-01-01",
                    "incremental_bronze_only": True,
                    "data_mode": "historical_replay",
                },
                variables={"effective_watermark": "2025-12"},
                outputs={},
            ),
            [],
        )
        # Initial backfill 2022-01 .. 2025-12 -> 48 months * 2 taxi types (yellow + green) = 96 copy items
        backfill_items = self._eval_adf_expr(
            tlc_items_expr,
            parameters={
                "resume_from_gold": False,
                "period_start": "2022-01-01",
                "incremental_bronze_only": True,
                "data_mode": "historical_replay",
            },
            variables={"effective_watermark": "2025-12"},
            outputs={"LookupReplayCursor": {"firstRow": {"last_committed_watermark": ""}}},
        )
        self.assertEqual(len(backfill_items), 96)
        self.assertEqual(backfill_items[0], (2022 * 12) * 2)
        self.assertEqual(backfill_items[-1], (2025 * 12 + 11) * 2 + 1)
        # Incremental replay after 2025-12 committed -> [2026-01 yellow, 2026-01 green] (2 items)
        self.assertEqual(
            self._eval_adf_expr(
                tlc_items_expr,
                parameters={
                    "resume_from_gold": False,
                    "period_start": "2022-01-01",
                    "incremental_bronze_only": True,
                    "data_mode": "historical_replay",
                },
                variables={"effective_watermark": "2026-01"},
                outputs={"LookupReplayCursor": {"firstRow": {"last_committed_watermark": "2025-12"}}},
            ),
            [(2026 * 12) * 2, (2026 * 12) * 2 + 1],
        )
        # Production span 2024-01 .. 2024-03 -> 3 months * 2 taxi types = 6 copy items
        self.assertEqual(
            self._eval_adf_expr(
                tlc_items_expr,
                parameters={
                    "resume_from_gold": False,
                    "period_start": "2024-01-01",
                    "incremental_bronze_only": True,
                    "data_mode": "production",
                },
                variables={"effective_watermark": "2024-03"},
                outputs={},
            ),
            list(range((2024 * 12) * 2, (2024 * 12 + 3) * 2)),
        )

        for gate_name in (
            "ExecuteBronzeWebCopies",
            "ExecuteBronzeGate",
            "ExecuteSilverStage",
            "ExecuteGoldStage",
        ):
            expr = activities[gate_name]["typeProperties"]["expression"]["value"]
            self.assertFalse(
                self._eval_adf_expr(expr, parameters={"resume_from_gold": True}, variables={}, outputs={})
            )
            self.assertTrue(
                self._eval_adf_expr(expr, parameters={"resume_from_gold": False}, variables={}, outputs={})
            )

        # GoldQualityGate validates against gold_run_id while Invoke_AML_Batch_Endpoint separates run_id vs gold_run_id
        gold_gate_expr = activities["GoldQualityGate"]["typeProperties"]["expression"]["value"]
        self.assertTrue(
            self._eval_adf_expr(
                gold_gate_expr,
                parameters={},
                variables={"gold_run_id": "stage6-retrain-2024-04", "run_id": "stage6-skip-2024-04"},
                outputs={
                    "LookupGoldManifest": {
                        "firstRow": {"gold_status": "Succeeded", "run_id": "stage6-retrain-2024-04"}
                    }
                },
            )
        )
        self.assertFalse(
            self._eval_adf_expr(
                gold_gate_expr,
                parameters={},
                variables={"gold_run_id": "stage6-retrain-2024-04", "run_id": "stage6-skip-2024-04"},
                outputs={"LookupGoldManifest": {"firstRow": {"gold_status": "Succeeded", "run_id": "wrong-run"}}},
            )
        )

        submit_inner = {
            a["name"]: a for a in activities["CheckShouldSubmitAMLJob"]["typeProperties"]["ifTrueActivities"]
        }
        body_rendered = self._eval_adf_expr(
            submit_inner["Invoke_AML_Batch_Endpoint"]["typeProperties"]["body"]["value"],
            parameters={"data_mode": "production", "horizon_days": 14},
            variables={
                "run_id": "stage6-skip-2024-04",
                "gold_run_id": "stage6-retrain-2024-04",
                "actual_pipeline_run_id": "adf-skip-1",
                "aml_output_id": "stage6-skip-2024-04/adf-skip-1",
                "effective_watermark": "2024-04",
            },
            outputs={},
        )
        self.assertEqual(
            body_rendered["properties"]["InputData"]["gold_timeseries_input"]["Uri"],
            "azureml://datastores/adls_nyctaxi/paths/gold/ml_timeseries_input/run_id=stage6-retrain-2024-04/",
        )
        self.assertEqual(body_rendered["properties"]["InputData"]["run_id"]["Value"], "stage6-skip-2024-04")


if __name__ == "__main__":
    unittest.main()
