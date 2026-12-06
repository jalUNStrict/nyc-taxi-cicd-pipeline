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
    "AzureBlobStorage": "AzureBlobLocation",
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


class TestAdfAssetContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = _load(PIPELINE_PATH)
        cls.datasets = {p.stem: _load(p) for p in DATASET_DIR.glob("*.json")}
        cls.linked_services = {
            p.stem: _load(p)["properties"] for p in LINKED_SERVICE_DIR.glob("*.json")
        }
        cls.refs = list(_dataset_refs(cls.pipeline))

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
            {"DS_ADLS_PUBLISHED_RUN"},
            msg=f"Unexpected folder-level sink targets: {sorted(folder_sinks)}",
        )


if __name__ == "__main__":
    unittest.main()
