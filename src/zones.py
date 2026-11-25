"""
Centralized reference locations for NYC Taxi analysis.
Analogous to `src/locations.py` in the course architecture guidelines.
Single source of truth for key monitored zones and reference coordinates.
"""

REFERENCE_ZONES = [
    {
        "location_id": 230,
        "name": "Times Sq/Theatre District",
        "borough": "Manhattan",
        "latitude": 40.7589,
        "longitude": -73.9851,
        "zone_type": "commercial_hub",
    },
    {
        "location_id": 161,
        "name": "Midtown Center",
        "borough": "Manhattan",
        "latitude": 40.7570,
        "longitude": -73.9770,
        "zone_type": "business_district",
    },
    {
        "location_id": 132,
        "name": "JFK Airport",
        "borough": "Queens",
        "latitude": 40.6413,
        "longitude": -73.7781,
        "zone_type": "international_airport",
    },
    {
        "location_id": 138,
        "name": "LaGuardia Airport",
        "borough": "Queens",
        "latitude": 40.7769,
        "longitude": -73.8740,
        "zone_type": "domestic_airport",
    },
    {
        "location_id": 234,
        "name": "Union Sq",
        "borough": "Manhattan",
        "latitude": 40.7359,
        "longitude": -73.9911,
        "zone_type": "transit_hub",
    },
    {
        "location_id": 87,
        "name": "Financial District North",
        "borough": "Manhattan",
        "latitude": 40.7090,
        "longitude": -74.0090,
        "zone_type": "financial_center",
    },
]

# Quick lookup by Location ID
ZONE_LOOKUP_MAP = {z["location_id"]: z for z in REFERENCE_ZONES}
