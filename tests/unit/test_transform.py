import unittest
import numpy as np
import pandas as pd
from src.transform import haversine_np, process_zones_lookup


class TestTransform(unittest.TestCase):
    def test_haversine_distance(self):
        lat1 = np.array([40.7589])
        lon1 = np.array([-73.9851])
        lat2 = np.array([40.6413])
        lon2 = np.array([-73.7781])

        dist = haversine_np(lat1, lon1, lat2, lon2)[0]
        self.assertTrue(12.0 < dist < 16.0)

    def test_process_zones_lookup(self):
        raw_zones = pd.DataFrame(
            [
                {
                    "locationid": "1",
                    "zone": "Zone A",
                    "borough": "Manhattan",
                    "shape_area": "0.005",
                    "the_geom": {
                        "type": "MultiPolygon",
                        "coordinates": [[[[ -73.99, 40.75 ], [ -73.98, 40.76 ], [ -73.97, 40.75 ]]]]
                    }
                },
                {
                    "locationid": "1",
                    "zone": "Zone A duplicate",
                    "borough": "Manhattan",
                    "shape_area": "0.001",
                    "the_geom": None
                }
            ]
        )
        result = process_zones_lookup(raw_zones)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["zone"], "Zone A")
        self.assertIsNotNone(result.iloc[0]["centroid_lat"])


if __name__ == "__main__":
    unittest.main()
