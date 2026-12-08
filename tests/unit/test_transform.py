import unittest

import numpy as np
import pandas as pd

from src.transform import (
    compute_geojson_centroid,
    enrich_trips,
    generate_daily_corporate_argo,
    generate_hourly_demand,
    generate_od_route_summary,
    generate_route_daily_demand,
    haversine_np,
    process_zones_lookup,
)
from src.validate import prepare_silver_trips


class TestTransform(unittest.TestCase):
    def test_haversine_distance(self):
        dist = haversine_np(np.array([40.7589]), np.array([-73.9851]), np.array([40.6413]), np.array([-73.7781]))[0]
        self.assertTrue(12.0 < dist < 16.0)

    def test_shoelace_centroid_polygon_holes_and_multipolygon(self):
        # 4x4 square [0,4]x[0,4] with 1x1 off-center hole [2,3]x[2,3]
        # Exact centroid = ((16*2 - 1*2.5)/15, (16*2 - 1*2.5)/15) = (1.966667, 1.966667)
        poly_with_hole = {
            "type": "Polygon",
            "coordinates": [
                [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
                [[2, 2], [3, 2], [3, 3], [2, 3], [2, 2]],
            ],
        }
        lat, lon = compute_geojson_centroid(poly_with_hole)
        self.assertAlmostEqual(lon, 1.966667, places=5)
        self.assertAlmostEqual(lat, 1.966667, places=5)

        # MultiPolygon: square of area 4 centered at (1, 1) and square of area 1 centered at (10, 10)
        # Area-weighted centroid = (4*1 + 1*10)/5 = 2.8
        multipoly = {
            "type": "MultiPolygon",
            "coordinates": [
                [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
                [[[9.5, 9.5], [10.5, 9.5], [10.5, 10.5], [9.5, 10.5], [9.5, 9.5]]],
            ],
        }
        m_lat, m_lon = compute_geojson_centroid(multipoly)
        self.assertAlmostEqual(m_lon, 2.8, places=5)
        self.assertAlmostEqual(m_lat, 2.8, places=5)

        self.assertEqual(compute_geojson_centroid(None), (None, None))

    def test_process_zones_lookup_dedup_and_null_coords(self):
        raw_zones = pd.DataFrame(
            [
                {
                    "locationid": "1",
                    "zone": "Zone A",
                    "borough": "Manhattan",
                    "shape_area": "0.005",
                    "the_geom": {
                        "type": "MultiPolygon",
                        "coordinates": [
                            [[[-73.99, 40.75], [-73.98, 40.75], [-73.98, 40.76], [-73.99, 40.76], [-73.99, 40.75]]]
                        ],
                    },
                },
                {
                    "locationid": "1",
                    "zone": "Zone A dup",
                    "borough": "Manhattan",
                    "shape_area": "0.001",
                    "the_geom": None,
                },
                {"locationid": "264", "zone": "Unknown", "borough": "Unknown", "shape_area": "0.0", "the_geom": None},
            ]
        )
        result = process_zones_lookup(raw_zones)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["zone"], "Zone A")
        self.assertAlmostEqual(result.iloc[0]["centroid_lon"], -73.985, places=4)
        self.assertTrue(pd.isna(result.iloc[1]["centroid_lat"]))

    def test_enrich_trips_preserves_null_haversine_and_unknown_zone(self):
        raw_trip = {
            "vendorid": 1,
            "tpep_pickup_datetime": "2024-06-15T10:00:00",
            "tpep_dropoff_datetime": "2024-06-15T10:20:00",
            "passenger_count": None,
            "trip_distance": 4.0,
            "ratecodeid": 1,
            "store_and_fwd_flag": "N",
            "pulocationid": 999,
            "dolocationid": 1,
            "payment_type": 1,
            "fare_amount": 18.0,
            "extra": 0.0,
            "mta_tax": 0.5,
            "tip_amount": 0.0,
            "tolls_amount": 0.0,
            "improvement_surcharge": 1.0,
            "total_amount": 19.5,
            "congestion_surcharge": 0.0,
            "airport_fee": 0.0,
        }
        dropped_trip = {**raw_trip, "vendorid": None}
        zones = pd.DataFrame(
            [{"locationid": 1, "zone": "Newark", "borough": "EWR", "centroid_lat": 40.6895, "centroid_lon": -74.1745}]
        )
        cleaned, report = prepare_silver_trips(pd.DataFrame([raw_trip, dropped_trip]), run_id="t1")
        self.assertEqual(report["quarantined_unsupported_vendor"], 1)
        enriched = enrich_trips(cleaned, zones)

        self.assertEqual(enriched.iloc[0]["pu_zone"], "Unknown")
        self.assertTrue(pd.isna(enriched.iloc[0]["haversine_distance_miles"]))
        self.assertNotIn("tip_percentage", enriched.columns)
        self.assertNotIn("distance_ratio", enriched.columns)

        daily = generate_daily_corporate_argo(enriched)
        self.assertEqual(daily.iloc[0]["vendor_name"], "Yellow Taxi")
        self.assertEqual(int(daily.iloc[0]["trip_orders"]), 1)
        self.assertEqual(int(daily.iloc[0]["orders_with_known_passengers"]), 0)

        od = generate_od_route_summary(enriched)
        self.assertTrue(pd.isna(od.iloc[0]["avg_haversine_miles"]))
        route_daily = generate_route_daily_demand(enriched)
        self.assertEqual(route_daily.iloc[0]["pickup_date"], "2024-06-15")
        hourly = generate_hourly_demand(enriched)
        self.assertEqual(hourly.iloc[0]["pickup_date"], "2024-06-15")


if __name__ == "__main__":
    unittest.main()
