"""
Core inference & dual-signal anomaly detection engine (Overcharge + Detour).

Didesain mandiri (tanpa import `src`/`ml`) agar dapat di-deploy langsung di dalam
direktori `azure_function/` ke Azure Functions (`func-nyctaxi-predict`), sekaligus
dapat di-import oleh `ml/batch_score.py` dan unit tests untuk menjamin konsistensi 100%.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Sinkron dengan src.config.ML_FEATURE_COLUMNS (Set C - 21 fitur murni rute/spasial/waktu)
FEATURE_COLUMNS = [
    "vendorid",
    "passenger_count",
    "trip_distance",
    "pulocationid",
    "dolocationid",
    "trip_duration_minutes",
    "pu_centroid_lat",
    "pu_centroid_lon",
    "do_centroid_lat",
    "do_centroid_lon",
    "pickup_hour",
    "day_of_week",
    "is_rush_hour",
    "is_weekend",
    "is_airport_trip",
    "is_jfk_trip",
    "is_lga_trip",
    "is_ewr_trip",
    "avg_speed_mph",
    "haversine_distance_miles",
    "distance_ratio",
]

EARTH_RADIUS_MILES = 3958.8
JFK_LOCATION_ID = 132
LGA_LOCATION_ID = 138
EWR_LOCATION_ID = 1

DEFAULT_THRESHOLDS = {
    "overcharge_z_score": 2.5,
    "overcharge_pct": 25.0,
    "overcharge_min_diff_usd": 5.0,
    "detour_ratio": 2.0,
    "min_haversine_for_detour": 0.5,
}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Hitung jarak Haversine dalam mil antara dua koordinat centroid zona."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return round(EARTH_RADIUS_MILES * (2.0 * math.asin(math.sqrt(a))), 4)


def zones_df_to_lookup(zones_df: pd.DataFrame) -> dict[int, dict]:
    """Konversi DataFrame zones_lookup ke dictionary keyed by locationid."""
    lookup: dict[int, dict] = {}
    for _, row in zones_df.iterrows():
        try:
            loc_id = int(row["locationid"])
        except (TypeError, ValueError):
            continue
        lat = row.get("centroid_lat")
        lon = row.get("centroid_lon")
        lookup[loc_id] = {
            "locationid": loc_id,
            "zone": str(row.get("zone") or f"Zone {loc_id}"),
            "borough": str(row.get("borough") or "Unknown"),
            "centroid_lat": None if pd.isna(lat) else float(lat),
            "centroid_lon": None if pd.isna(lon) else float(lon),
        }
    return lookup


def _parse_utc_datetime(raw_dt: object, field_name: str) -> datetime:
    dt = pd.to_datetime(raw_dt, errors="coerce")
    if pd.isna(dt):
        raise ValueError(f"Format {field_name} tidak valid: {raw_dt}")
    py_dt = dt.to_pydatetime()
    if py_dt.tzinfo is None:
        return py_dt.replace(tzinfo=timezone.utc)
    return py_dt.astimezone(timezone.utc)


def _parse_pickup_datetime(payload: dict) -> datetime:
    raw_dt = payload.get("tpep_pickup_datetime") or payload.get("pickup_datetime")
    if not raw_dt:
        return datetime.now(timezone.utc)
    return _parse_utc_datetime(raw_dt, "tpep_pickup_datetime")


def _resolve_duration_minutes(payload: dict, pickup_dt: datetime) -> float:
    if payload.get("trip_duration_minutes") is not None:
        dur = float(payload["trip_duration_minutes"])
    elif payload.get("tpep_dropoff_datetime") or payload.get("dropoff_datetime"):
        raw_do = payload.get("tpep_dropoff_datetime") or payload.get("dropoff_datetime")
        do_py = _parse_utc_datetime(raw_do, "tpep_dropoff_datetime")
        dur = (do_py - pickup_dt).total_seconds() / 60.0
    else:
        raise ValueError("Field wajib: `trip_duration_minutes` atau `tpep_dropoff_datetime`.")

    if not math.isfinite(dur) or dur <= 0.0 or dur > 1440.0:
        raise ValueError("`trip_duration_minutes` harus berada di rentang (0, 1440].")
    return dur


def _resolve_segment(is_airport_trip: int, trip_distance: float) -> str:
    if is_airport_trip == 1:
        return "airport"
    if trip_distance > 15.0:
        return "long_trip"
    return "non_airport"


def _get_segment_stats(segment: str, metadata: dict) -> tuple[float, float]:
    seg_map = metadata.get("segment_residuals") or {}
    if segment in seg_map:
        mu = float(seg_map[segment].get("mu_res", 0.0))
        sigma = max(float(seg_map[segment].get("sigma_res", 1.0)), 0.01)
        return mu, sigma
    mu = float(metadata.get("mu_res", 0.0))
    sigma = max(float(metadata.get("sigma_res", 1.0)), 0.01)
    return mu, sigma


def _evaluate_anomaly_signals(
    actual_fares: np.ndarray,
    predicted_fares: np.ndarray,
    mu_arr: np.ndarray,
    sig_arr: np.ndarray,
    distances: np.ndarray,
    haversines: np.ndarray,
    pu_ids: np.ndarray,
    do_ids: np.ndarray,
    thresholds: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluasi formula sinyal ganda Overcharge & Detour secara terpadu (vektor & skalar)."""
    delta_tarif = actual_fares - predicted_fares
    r_tarif_pct = (delta_tarif / np.maximum(predicted_fares, 1.0)) * 100.0
    z_tarif = (delta_tarif - mu_arr) / sig_arr

    is_overcharge = (
        (z_tarif > thresholds["overcharge_z_score"])
        & (r_tarif_pct > thresholds["overcharge_pct"])
        & (delta_tarif > thresholds["overcharge_min_diff_usd"])
    )

    rho_detour = distances / np.maximum(haversines, thresholds["min_haversine_for_detour"])
    is_detour = (
        (rho_detour > thresholds["detour_ratio"])
        & (pu_ids != do_ids)
        & (haversines >= thresholds["min_haversine_for_detour"])
    )

    status = np.where(
        is_overcharge & is_detour,
        "Anomali Kritis",
        np.where(is_overcharge, "Indikasi Overcharge", np.where(is_detour, "Indikasi Detour", "Normal")),
    )
    return delta_tarif, r_tarif_pct, z_tarif, is_overcharge, rho_detour, is_detour, status


def classify_anomaly(
    actual_fare: float,
    predicted_fare: float,
    trip_distance: float,
    haversine_dist: float,
    pulocationid: int,
    dolocationid: int,
    is_airport_trip: int,
    metadata: dict,
) -> dict:
    """Evaluasi sinyal ganda Overcharge (Segmented Z-Score) dan Detour untuk 1 trip."""
    thresholds = {**DEFAULT_THRESHOLDS, **(metadata.get("anomaly_thresholds") or {})}
    segment = _resolve_segment(is_airport_trip, trip_distance)
    mu_seg, sigma_seg = _get_segment_stats(segment, metadata)

    delta_arr, r_arr, z_arr, oc_arr, rho_arr, det_arr, st_arr = _evaluate_anomaly_signals(
        actual_fares=np.array([actual_fare], dtype=float),
        predicted_fares=np.array([predicted_fare], dtype=float),
        mu_arr=np.array([mu_seg], dtype=float),
        sig_arr=np.array([sigma_seg], dtype=float),
        distances=np.array([trip_distance], dtype=float),
        haversines=np.array([haversine_dist], dtype=float),
        pu_ids=np.array([pulocationid], dtype=int),
        do_ids=np.array([dolocationid], dtype=int),
        thresholds=thresholds,
    )

    return {
        "segment": segment,
        "segment_mu_res": round(mu_seg, 4),
        "segment_sigma_res": round(sigma_seg, 4),
        "delta_tarif_usd": round(float(delta_arr[0]), 4),
        "r_tarif_pct": round(float(r_arr[0]), 2),
        "z_tarif": round(float(z_arr[0]), 4),
        "rho_detour": round(float(rho_arr[0]), 4),
        "is_overcharge": bool(oc_arr[0]),
        "is_detour": bool(det_arr[0]),
        "anomaly_status": str(st_arr[0]),
    }


def build_feature_row(payload: dict, zones_lookup: dict[int, dict]) -> tuple[pd.DataFrame, dict]:
    """Validasi payload JSON & bentuk baris DataFrame 21 fitur Set C identik dengan training."""
    if not isinstance(payload, dict):
        raise ValueError("Payload harus berupa objek JSON.")

    for req in ("pulocationid", "dolocationid", "trip_distance"):
        if payload.get(req) is None:
            raise ValueError(f"Field wajib tidak ditemukan: `{req}`.")

    pu_id = int(payload["pulocationid"])
    do_id = int(payload["dolocationid"])
    if not (1 <= pu_id <= 265) or not (1 <= do_id <= 265):
        raise ValueError("`pulocationid` dan `dolocationid` harus bernilai antara 1 s.d. 265.")

    trip_distance = float(payload["trip_distance"])
    if not math.isfinite(trip_distance) or trip_distance <= 0.0 or trip_distance > 500.0:
        raise ValueError("`trip_distance` harus berada di rentang (0, 500].")

    raw_fare = payload.get("actual_fare", payload.get("fare_amount"))
    if raw_fare is None or raw_fare == "":
        actual_fare = None
    else:
        actual_fare = float(raw_fare)
        if not math.isfinite(actual_fare) or actual_fare < 0.0:
            raise ValueError("`actual_fare` harus >= 0.")

    pickup_dt = _parse_pickup_datetime(payload)
    dur_min = _resolve_duration_minutes(payload, pickup_dt)

    vendorid = int(payload.get("vendorid", 2))
    passenger_count = float(payload.get("passenger_count", 1.0))

    pu_info = zones_lookup.get(pu_id, {})
    do_info = zones_lookup.get(do_id, {})
    pu_lat = pu_info.get("centroid_lat")
    pu_lon = pu_info.get("centroid_lon")
    do_lat = do_info.get("centroid_lat")
    do_lon = do_info.get("centroid_lon")

    # Fallback jika salah satu zona Unknown (264/265) tanpa poligon centroid
    pu_lat_val = 40.7549 if pu_lat is None else float(pu_lat)
    pu_lon_val = -73.9840 if pu_lon is None else float(pu_lon)
    do_lat_val = 40.7549 if do_lat is None else float(do_lat)
    do_lon_val = -73.9840 if do_lon is None else float(do_lon)

    if None not in (pu_lat, pu_lon, do_lat, do_lon):
        hav_dist = haversine_miles(pu_lat_val, pu_lon_val, do_lat_val, do_lon_val)
    else:
        hav_dist = 0.0

    pickup_hour = pickup_dt.hour
    day_of_week = pickup_dt.weekday()
    is_weekday = day_of_week < 5
    is_rush_hour = int(is_weekday and ((7 <= pickup_hour < 10) or (16 <= pickup_hour < 20)))
    is_weekend = int(day_of_week >= 5)

    is_jfk = int(pu_id == JFK_LOCATION_ID or do_id == JFK_LOCATION_ID)
    is_lga = int(pu_id == LGA_LOCATION_ID or do_id == LGA_LOCATION_ID)
    is_ewr = int(pu_id == EWR_LOCATION_ID or do_id == EWR_LOCATION_ID)
    is_airport = int(is_jfk or is_lga or is_ewr)

    clipped_dur = min(max(dur_min, 0.1), 1440.0)
    avg_speed = min(max((trip_distance / clipped_dur) * 60.0, 0.0), 120.0)
    distance_ratio = round(trip_distance / max(hav_dist, 0.5), 2)

    row_dict = {
        "vendorid": vendorid,
        "passenger_count": passenger_count,
        "trip_distance": trip_distance,
        "pulocationid": pu_id,
        "dolocationid": do_id,
        "trip_duration_minutes": clipped_dur,
        "pu_centroid_lat": pu_lat_val,
        "pu_centroid_lon": pu_lon_val,
        "do_centroid_lat": do_lat_val,
        "do_centroid_lon": do_lon_val,
        "pickup_hour": pickup_hour,
        "day_of_week": day_of_week,
        "is_rush_hour": is_rush_hour,
        "is_weekend": is_weekend,
        "is_airport_trip": is_airport,
        "is_jfk_trip": is_jfk,
        "is_lga_trip": is_lga,
        "is_ewr_trip": is_ewr,
        "avg_speed_mph": avg_speed,
        "haversine_distance_miles": hav_dist,
        "distance_ratio": distance_ratio,
    }
    context = {
        "event_time": pickup_dt.isoformat(),
        "actual_fare": None if actual_fare is None else round(actual_fare, 2),
        "pu_zone": pu_info.get("zone", f"Zone {pu_id}"),
        "pu_borough": pu_info.get("borough", "Unknown"),
        "do_zone": do_info.get("zone", f"Zone {do_id}"),
        "do_borough": do_info.get("borough", "Unknown"),
        "pulocationid": pu_id,
        "dolocationid": do_id,
        "trip_distance": trip_distance,
        "trip_duration_minutes": round(clipped_dur, 2),
        "avg_speed_mph": round(avg_speed, 2),
        "haversine_distance_miles": hav_dist,
        "is_airport_trip": is_airport,
    }
    return pd.DataFrame([row_dict], columns=FEATURE_COLUMNS), context


def score_single_trip(
    payload: dict,
    model: object,
    preprocessor: object,
    metadata: dict,
    zones_lookup: dict[int, dict],
) -> dict:
    """Jalankan inferensi 1 trip real-time (prediksi tarif murni atau audit anomali)."""
    X_df, ctx = build_feature_row(payload, zones_lookup)
    X_scaled = preprocessor.transform(X_df[FEATURE_COLUMNS])
    predicted_fare = max(round(float(model.predict(X_scaled)[0]), 2), 0.0)

    segment = _resolve_segment(ctx["is_airport_trip"], ctx["trip_distance"])
    mu_seg, sigma_seg = _get_segment_stats(segment, metadata)
    fair_range = [
        round(max(predicted_fare - sigma_seg, 0.0), 2),
        round(predicted_fare + sigma_seg, 2),
    ]

    if ctx["actual_fare"] is not None:
        mode = "anomaly_audit"
        anomaly = classify_anomaly(
            actual_fare=ctx["actual_fare"],
            predicted_fare=predicted_fare,
            trip_distance=ctx["trip_distance"],
            haversine_dist=ctx["haversine_distance_miles"],
            pulocationid=ctx["pulocationid"],
            dolocationid=ctx["dolocationid"],
            is_airport_trip=ctx["is_airport_trip"],
            metadata=metadata,
        )
    else:
        mode = "fare_prediction"
        min_hav = float((metadata.get("anomaly_thresholds") or {}).get(
            "min_haversine_for_detour", DEFAULT_THRESHOLDS["min_haversine_for_detour"]
        ))
        rho_detour = ctx["trip_distance"] / max(ctx["haversine_distance_miles"], min_hav)
        anomaly = {
            "segment": segment,
            "segment_mu_res": round(mu_seg, 4),
            "segment_sigma_res": round(sigma_seg, 4),
            "delta_tarif_usd": None,
            "r_tarif_pct": None,
            "z_tarif": None,
            "rho_detour": round(float(rho_detour), 4),
            "is_overcharge": None,
            "is_detour": None,
            "anomaly_status": "Estimasi Tarif",
        }

    processing_time = datetime.now(timezone.utc).isoformat()
    return {
        "mode": mode,
        "model_version": metadata.get("cycle_version", "v1.4"),
        "model_type": metadata.get("model_type", "XGBoost"),
        "event_time": ctx["event_time"],
        "processing_time": processing_time,
        "route": {
            "pulocationid": ctx["pulocationid"],
            "pu_zone": ctx["pu_zone"],
            "pu_borough": ctx["pu_borough"],
            "dolocationid": ctx["dolocationid"],
            "do_zone": ctx["do_zone"],
            "do_borough": ctx["do_borough"],
        },
        "trip_metrics": {
            "trip_distance_miles": ctx["trip_distance"],
            "haversine_distance_miles": ctx["haversine_distance_miles"],
            "trip_duration_minutes": ctx["trip_duration_minutes"],
            "avg_speed_mph": ctx["avg_speed_mph"],
            "is_airport_trip": bool(ctx["is_airport_trip"]),
        },
        "fare_evaluation": {
            "actual_fare_usd": ctx["actual_fare"],
            "predicted_fare_usd": predicted_fare,
            "fair_range_usd": fair_range,
            **anomaly,
        },
    }


def score_dataframe(
    df_trips: pd.DataFrame,
    model: object,
    preprocessor: object,
    metadata: dict,
    source_mode: str = "batch_scoring",
) -> pd.DataFrame:
    """Batch scoring vektorisasi untuk mengisi gold/anomaly_logs/ (Power BI & RQ3)."""
    df = df_trips.copy()
    thresholds = {**DEFAULT_THRESHOLDS, **(metadata.get("anomaly_thresholds") or {})}

    X_scaled = preprocessor.transform(df[FEATURE_COLUMNS])
    pred_fares = np.maximum(np.round(model.predict(X_scaled), 2), 0.0)
    actual_fares = df["fare_amount"].to_numpy(dtype=float)

    is_air = df["is_airport_trip"].to_numpy(dtype=int)
    dist = df["trip_distance"].to_numpy(dtype=float)
    hav = df["haversine_distance_miles"].to_numpy(dtype=float)
    pu_id = df["pulocationid"].to_numpy(dtype=int)
    do_id = df["dolocationid"].to_numpy(dtype=int)

    segments = np.where(is_air == 1, "airport", np.where(dist > 15.0, "long_trip", "non_airport"))
    seg_map = metadata.get("segment_residuals") or {}
    g_mu = float(metadata.get("mu_res", 0.0))
    g_sig = max(float(metadata.get("sigma_res", 1.0)), 0.01)

    mu_arr = np.full(len(df), g_mu, dtype=float)
    sig_arr = np.full(len(df), g_sig, dtype=float)
    for seg_name in ("non_airport", "airport", "long_trip"):
        if seg_name in seg_map:
            mask = segments == seg_name
            mu_arr[mask] = float(seg_map[seg_name].get("mu_res", g_mu))
            sig_arr[mask] = max(float(seg_map[seg_name].get("sigma_res", g_sig)), 0.01)

    delta_tarif, r_tarif_pct, z_tarif, is_overcharge, rho_detour, is_detour, status = _evaluate_anomaly_signals(
        actual_fares=actual_fares,
        predicted_fares=pred_fares,
        mu_arr=mu_arr,
        sig_arr=sig_arr,
        distances=dist,
        haversines=hav,
        pu_ids=pu_id,
        do_ids=do_id,
        thresholds=thresholds,
    )

    processing_time = datetime.now(timezone.utc).isoformat()
    event_times = pd.to_datetime(df["tpep_pickup_datetime"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    out = pd.DataFrame(
        {
            "trip_record_key": df["trip_record_key"].astype(str) if "trip_record_key" in df.columns else "",
            "batch_wave": df["batch_wave"].astype(int) if "batch_wave" in df.columns else 1,
            "data_split": df["data_split"].astype(str) if "data_split" in df.columns else "all",
            "event_time": event_times,
            "processing_time": processing_time,
            "pulocationid": pu_id,
            "dolocationid": do_id,
            "pu_zone": df["pu_zone"].astype(str) if "pu_zone" in df.columns else "",
            "pu_borough": df["pu_borough"].astype(str) if "pu_borough" in df.columns else "",
            "do_zone": df["do_zone"].astype(str) if "do_zone" in df.columns else "",
            "do_borough": df["do_borough"].astype(str) if "do_borough" in df.columns else "",
            "trip_distance": np.round(dist, 3),
            "haversine_distance_miles": np.round(hav, 4),
            "trip_duration_minutes": np.round(df["trip_duration_minutes"].to_numpy(dtype=float), 2),
            "pickup_hour": df["pickup_hour"].astype(int),
            "is_airport_trip": is_air,
            "segment": segments,
            "actual_fare_usd": np.round(actual_fares, 2),
            "predicted_fare_usd": pred_fares,
            "residual_error_usd": np.round(delta_tarif, 4),
            "r_tarif_pct": np.round(r_tarif_pct, 2),
            "z_tarif": np.round(z_tarif, 4),
            "rho_detour": np.round(rho_detour, 4),
            "is_overcharge": is_overcharge,
            "is_detour": is_detour,
            "anomaly_status": status,
            "source_mode": source_mode,
        }
    )
    return out
