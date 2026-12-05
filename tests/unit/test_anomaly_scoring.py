import io
import json
import pickle
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from azure_function.scoring_core import FEATURE_COLUMNS, classify_anomaly, score_dataframe, score_single_trip
from src.config import ML_FEATURE_COLUMNS


class _DummyModel:
    def predict(self, X):
        # Simple deterministic fare prediction ~ $15 for unit test
        return [15.0 for _ in range(len(X))]


class _DummyPreprocessor:
    def transform(self, df):
        return df.to_numpy()


def _sample_zones() -> dict[int, dict]:
    return {
        230: {
            "locationid": 230,
            "zone": "Times Sq/Theatre District",
            "borough": "Manhattan",
            "centroid_lat": 40.7589,
            "centroid_lon": -73.9851,
        },
        234: {
            "locationid": 234,
            "zone": "Union Sq",
            "borough": "Manhattan",
            "centroid_lat": 40.7359,
            "centroid_lon": -73.9911,
        },
        132: {
            "locationid": 132,
            "zone": "JFK Airport",
            "borough": "Queens",
            "centroid_lat": 40.6413,
            "centroid_lon": -73.7781,
        },
    }


def _sample_metadata() -> dict:
    return {
        "cycle_version": "v1.4",
        "model_type": "XGBoost",
        "mu_res": 0.0,
        "sigma_res": 2.0,
        "segment_residuals": {
            "non_airport": {"mu_res": 0.0, "sigma_res": 2.0},
            "airport": {"mu_res": 0.0, "sigma_res": 5.0},
            "long_trip": {"mu_res": 0.0, "sigma_res": 4.5},
        },
        "anomaly_thresholds": {
            "overcharge_z_score": 2.5,
            "overcharge_pct": 25.0,
            "overcharge_min_diff_usd": 5.0,
            "detour_ratio": 2.0,
            "min_haversine_for_detour": 0.5,
        },
    }


class TestAnomalyScoring(unittest.TestCase):
    def test_feature_columns_synced_with_src_config(self):
        self.assertEqual(FEATURE_COLUMNS, ML_FEATURE_COLUMNS)

    def test_segmented_zscore_avoids_false_airport_alarm(self):
        # Delta $12 on airport ($70 predicted): with global sigma=2.0 -> z=6.0,
        # but with airport sigma=5.0 -> z=2.4 (<2.5) and r_tarif=17.1% (<25%) -> Normal
        res = classify_anomaly(
            actual_fare=82.0,
            predicted_fare=70.0,
            trip_distance=17.0,
            haversine_dist=13.5,
            pulocationid=132,
            dolocationid=230,
            is_airport_trip=1,
            metadata=_sample_metadata(),
        )
        self.assertEqual(res["segment"], "airport")
        self.assertEqual(res["segment_sigma_res"], 5.0)
        self.assertEqual(res["anomaly_status"], "Normal")

    def test_single_trip_detects_all_four_statuses(self):
        model = _DummyModel()
        prep = _DummyPreprocessor()
        meta = _sample_metadata()
        zones = _sample_zones()

        # 1. Normal
        normal = score_single_trip(
            {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": 1.8,
                "trip_duration_minutes": 12.0,
                "actual_fare": 16.0,
                "tpep_pickup_datetime": "2023-01-02T14:00:00Z",
            },
            model,
            prep,
            meta,
            zones,
        )
        self.assertEqual(normal["fare_evaluation"]["anomaly_status"], "Normal")

        # 2. Indikasi Overcharge (pred=15, actual=30 -> diff=15, pct=100%, z=7.5)
        over = score_single_trip(
            {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": 1.8,
                "trip_duration_minutes": 12.0,
                "actual_fare": 30.0,
            },
            model,
            prep,
            meta,
            zones,
        )
        self.assertEqual(over["fare_evaluation"]["anomaly_status"], "Indikasi Overcharge")

        # 3. Indikasi Detour (Haversine ~1.62 mi, trip_distance=6.0 -> rho > 2.0, normal fare)
        detour = score_single_trip(
            {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": 6.0,
                "trip_duration_minutes": 20.0,
                "actual_fare": 16.0,
            },
            model,
            prep,
            meta,
            zones,
        )
        self.assertEqual(detour["fare_evaluation"]["anomaly_status"], "Indikasi Detour")

        # 4. Anomali Kritis (Overcharge + Detour)
        crit = score_single_trip(
            {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": 6.0,
                "trip_duration_minutes": 25.0,
                "actual_fare": 45.0,
            },
            model,
            prep,
            meta,
            zones,
        )
        self.assertEqual(crit["fare_evaluation"]["anomaly_status"], "Anomali Kritis")

    def test_batch_score_dataframe(self):
        df = pd.DataFrame(
            [
                {
                    **{c: 1.0 for c in FEATURE_COLUMNS},
                    "trip_record_key": "k1",
                    "batch_wave": 1,
                    "data_split": "test",
                    "tpep_pickup_datetime": "2023-01-02T10:00:00Z",
                    "pulocationid": 230,
                    "dolocationid": 234,
                    "pu_zone": "Times Sq",
                    "pu_borough": "Manhattan",
                    "do_zone": "Union Sq",
                    "do_borough": "Manhattan",
                    "trip_distance": 6.0,
                    "haversine_distance_miles": 1.6,
                    "trip_duration_minutes": 20.0,
                    "pickup_hour": 10,
                    "is_airport_trip": 0,
                    "fare_amount": 40.0,
                }
            ]
        )
        out = score_dataframe(df, _DummyModel(), _DummyPreprocessor(), _sample_metadata())
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["anomaly_status"], "Anomali Kritis")
        self.assertIn("event_time", out.columns)
        self.assertIn("processing_time", out.columns)

    def test_function_app_http_handlers(self):
        # Preserve PEP 420 namespace package `azure` before stubbing missing `azure.functions`
        try:
            import azure as azure_pkg
        except ImportError:
            azure_pkg = types.ModuleType("azure")
            azure_pkg.__path__ = []
            sys.modules["azure"] = azure_pkg

        try:
            import azure.functions as _af  # noqa: F401
        except ImportError:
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

        try:
            import azure.identity  # noqa: F401
        except ImportError:
            id_mod = types.ModuleType("azure.identity")
            id_mod.DefaultAzureCredential = MagicMock
            azure_pkg.identity = id_mod
            sys.modules["azure.identity"] = id_mod

        try:
            import azure.storage.blob  # noqa: F401
        except ImportError:
            st_mod = sys.modules.setdefault("azure.storage", types.ModuleType("azure.storage"))
            st_mod.__path__ = getattr(st_mod, "__path__", [])
            blob_mod = types.ModuleType("azure.storage.blob")
            blob_mod.BlobServiceClient = MagicMock
            st_mod.blob = blob_mod
            sys.modules["azure.storage.blob"] = blob_mod

        import azure_function.function_app as fa

        fa._RUNTIME_CACHE.update(
            {
                "loaded": True,
                "model": _DummyModel(),
                "preprocessor": _DummyPreprocessor(),
                "metadata": _sample_metadata(),
                "zones_lookup": _sample_zones(),
                "zones_list": list(_sample_zones().values()),
            }
        )

        old_flag = fa.os.environ.get("DISABLE_AZURE_LOG_WRITE")
        fa.os.environ["DISABLE_AZURE_LOG_WRITE"] = "true"
        try:
            # Valid POST /api/predict
            req_ok = MagicMock()
            req_ok.method = "POST"
            req_ok.get_json.return_value = {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": 1.8,
                "trip_duration_minutes": 10.0,
                "actual_fare": 16.0,
            }
            resp_ok = fa.predict_anomaly(req_ok)
            self.assertEqual(resp_ok.status_code, 200)
            body = json.loads(resp_ok.get_body().decode("utf-8"))
            self.assertEqual(body["mode"], "anomaly_audit")
            self.assertEqual(body["fare_evaluation"]["anomaly_status"], "Normal")
            self.assertEqual(len(body["fare_evaluation"]["fair_range_usd"]), 2)

            # Valid POST /api/predict without actual_fare -> pure fare prediction mode
            for extra_payload in ({}, {"actual_fare": ""}):
                req_pred = MagicMock()
                req_pred.method = "POST"
                req_pred.get_json.return_value = {
                    "pulocationid": 230,
                    "dolocationid": 234,
                    "trip_distance": 1.8,
                    "trip_duration_minutes": 10.0,
                    **extra_payload,
                }
                resp_pred = fa.predict_anomaly(req_pred)
                self.assertEqual(resp_pred.status_code, 200)
                pred_body = json.loads(resp_pred.get_body().decode("utf-8"))
                self.assertEqual(pred_body["mode"], "fare_prediction")
                self.assertIsNone(pred_body["fare_evaluation"]["actual_fare_usd"])
                self.assertEqual(pred_body["fare_evaluation"]["anomaly_status"], "Estimasi Tarif")
                self.assertEqual(len(pred_body["fare_evaluation"]["fair_range_usd"]), 2)
                self.assertIsNone(pred_body["fare_evaluation"]["z_tarif"])
                self.assertIsNone(pred_body["fare_evaluation"]["is_overcharge"])
                self.assertIsNone(pred_body["fare_evaluation"]["is_detour"])
                self.assertGreater(pred_body["trip_metrics"]["avg_speed_mph"], 0)
                self.assertIsNotNone(pred_body["fare_evaluation"]["rho_detour"])

            # Invalid distance -> 400
            req_bad = MagicMock()
            req_bad.method = "POST"
            req_bad.get_json.return_value = {
                "pulocationid": 230,
                "dolocationid": 234,
                "trip_distance": -2.0,
                "trip_duration_minutes": 10.0,
                "actual_fare": 16.0,
            }
            resp_bad = fa.predict_anomaly(req_bad)
            self.assertEqual(resp_bad.status_code, 400)

            # Health endpoint & automatic ETag model hot-reload test
            req_health = MagicMock()
            req_health.method = "GET"
            resp_h = fa.health_check(req_health)
            self.assertEqual(resp_h.status_code, 200)
            health_body = json.loads(resp_h.get_body().decode("utf-8"))
            self.assertEqual(health_body["status"], "healthy")
            self.assertIn("reload_count", health_body)

            # Simulasikan model baru terunggah ke ADLS Gen2 (ETag berubah v1 -> v2)
            state = {"etag": '"etag-v1"', "trigger": "push"}
            zones_df = pd.DataFrame(list(_sample_zones().values()))
            zones_buf = io.BytesIO()
            zones_df.to_parquet(zones_buf, index=False)

            def _get_blob(blob_name: str):
                bc = MagicMock()
                bc.get_blob_properties.side_effect = lambda: types.SimpleNamespace(etag=state["etag"])
                if blob_name.endswith("model.pkl"):
                    data = pickle.dumps(_DummyModel())
                elif blob_name.endswith("preprocessing.pkl"):
                    data = pickle.dumps(_DummyPreprocessor())
                elif blob_name.endswith("model_metadata.json"):
                    meta = {**_sample_metadata(), "trigger_event": state["trigger"]}
                    data = json.dumps(meta).encode("utf-8")
                else:
                    data = zones_buf.getvalue()
                bc.download_blob.side_effect = lambda d=data: MagicMock(readall=lambda: d)
                return bc

            fake_container = MagicMock()
            fake_container.get_blob_client.side_effect = _get_blob
            fake_client = MagicMock()
            fake_client.get_container_client.return_value = fake_container

            fa._RUNTIME_CACHE.update({"loaded": False, "model_etag": None, "reload_count": 0})
            with patch.dict(fa.os.environ, {"MODEL_REFRESH_TTL_SECONDS": "0"}, clear=False), patch.object(
                fa, "_get_blob_client", return_value=fake_client
            ):
                fa.os.environ.pop("LOCAL_MODEL_DIR", None)
                c1 = fa._load_runtime_artifacts()
                self.assertEqual(c1["model_etag"], "etag-v1")
                self.assertEqual(c1["reload_count"], 1)
                self.assertEqual(c1["metadata"]["trigger_event"], "push")
                self.assertTrue(
                    all("centroid_lat" in z and "centroid_lon" in z for z in c1["zones_list"])
                )

                # ETag berubah ke v2 setelah event retrain schedule -> wajib hot-reload otomatis
                state["etag"] = '"etag-v2"'
                state["trigger"] = "schedule"
                c2 = fa._load_runtime_artifacts()
                self.assertEqual(c2["model_etag"], "etag-v2")
                self.assertEqual(c2["reload_count"], 2)
                self.assertEqual(c2["metadata"]["trigger_event"], "schedule")

            # Bulk access governance: registrasi token maks 12 jam, tolak jika lewat 12 jam, izinkan bulk export
            from azure_function.auth_token import MAX_ACCESS_TTL_SECONDS, issue_access_token, verify_access_token

            tok, claims = issue_access_token(
                name="Jalu",
                email="jalu@uns.ac.id",
                ttl_seconds=999999,
                now_epoch=1000,
                secret="unit-test-secret",
            )
            self.assertEqual(claims["exp"] - claims["iat"], MAX_ACCESS_TTL_SECONDS)
            ok_claims = verify_access_token(f"Bearer {tok}", now_epoch=1000 + 3600, secret="unit-test-secret")
            self.assertEqual(ok_claims["email"], "jalu@uns.ac.id")
            with self.assertRaises(PermissionError):
                verify_access_token(tok, now_epoch=1000 + MAX_ACCESS_TTL_SECONDS + 1, secret="unit-test-secret")

            # Cloud environment tanpa BULK_AUTH_SECRET & runtime key wajib fail-closed
            with patch.dict(
                fa.os.environ,
                {"WEBSITE_SITE_NAME": "func-nyctaxi-predict"},
                clear=True,
            ):
                with self.assertRaises(RuntimeError):
                    issue_access_token(name="Test", email="test@uns.ac.id")

            fa._RUNTIME_CACHE["analytics_snapshot"] = {
                "vendor_summary": [{"vendorid": 1}, {"vendorid": 2}],
                "forecast_next_14d": [],
            }
            req_fc = MagicMock(method="GET")
            resp_fc = fa.get_corporate_forecast(req_fc)
            self.assertEqual(resp_fc.status_code, 200)

            req_reg = MagicMock(method="POST")
            req_reg.get_json.return_value = {"name": "Dosen Penguji", "email": "dosen@uns.ac.id"}
            resp_reg = fa.register_bulk_access(req_reg)
            self.assertEqual(resp_reg.status_code, 201)
            reg_body = json.loads(resp_reg.get_body().decode("utf-8"))
            self.assertEqual(reg_body["max_access_hours"], 12)
            bearer = reg_body["access_token"]

            req_unauth = MagicMock(method="GET", headers={}, params={})
            resp_unauth = fa.bulk_data_export(req_unauth)
            self.assertEqual(resp_unauth.status_code, 401)

            sample_bulk_df = pd.DataFrame([{"pickup_date": "2024-01-01", "vendorid": 1, "total_revenue_usd": 100.0}])
            req_auth = MagicMock(
                method="GET",
                headers={"Authorization": f"Bearer {bearer}"},
                params={"dataset": "daily_corporate_argo", "limit": "10"},
            )
            with patch.object(fa, "_read_bulk_parquet", return_value=sample_bulk_df):
                resp_bulk = fa.bulk_data_export(req_auth)
            self.assertEqual(resp_bulk.status_code, 200)
            bulk_body = json.loads(resp_bulk.get_body().decode("utf-8"))
            self.assertEqual(bulk_body["returned_rows"], 1)
        finally:
            fa._RUNTIME_CACHE.update({"loaded": False, "model_etag": None, "reload_count": 0})
            if old_flag is None:
                fa.os.environ.pop("DISABLE_AZURE_LOG_WRITE", None)
            else:
                fa.os.environ["DISABLE_AZURE_LOG_WRITE"] = old_flag


if __name__ == "__main__":
    unittest.main()
