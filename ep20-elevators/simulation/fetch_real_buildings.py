#!/usr/bin/env python3
"""Fetch real building elevator specs (juyv-2jek) and office vs residential
MTA hourly ridership waves (wujg-7c2s) for Episode 20.
"""

from __future__ import annotations

import json
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fetch_json(url: str, params: dict) -> list[dict]:
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def main() -> None:
    print("=== 1. REAL ELEVATOR SPECS FROM NYC DOB (juyv-2jek) ===")
    juyv_url = "https://data.cityofnewyork.us/resource/juyv-2jek.json"

    # Find high-rise passenger elevators with explicit floor & capacity data
    highrise = fetch_json(
        juyv_url,
        {
            "$select": "physical_address, count(*) as cars, max(elevator_capacity_lbs) as max_cap_lbs, min(elevator_capacity_lbs) as min_cap_lbs, max(travel_to_floor) as max_floor",
            "$where": "device_status='Active' AND elevator_type='Passenger' AND elevator_capacity_lbs IS NOT NULL AND travel_to_floor IS NOT NULL",
            "$group": "physical_address",
            "$order": "cars DESC",
            "$limit": 40,
        },
    )
    print("Top buildings in juyv-2jek by Passenger Elevator filings:")
    for b in highrise[:15]:
        print(
            f"  {b.get('physical_address'):30s} | cars={b.get('cars'):>3s} | cap_lbs={b.get('min_cap_lbs')}..{b.get('max_cap_lbs')} | max_floor={b.get('max_floor')}"
        )

    # Also inspect distribution of passenger elevator capacity_lbs across NYC
    cap_dist = fetch_json(
        juyv_url,
        {
            "$select": "elevator_capacity_lbs, count(*) as cnt",
            "$where": "device_status='Active' AND elevator_type='Passenger' AND elevator_capacity_lbs IS NOT NULL",
            "$group": "elevator_capacity_lbs",
            "$order": "cnt DESC",
            "$limit": 15,
        },
    )
    print("\nMost common NYC Passenger Elevator capacities (lbs):")
    for c in cap_dist[:10]:
        lbs = c.get("elevator_capacity_lbs")
        # Standard ASME A17.1 ~150 lbs per person
        try:
            pax = round(int(float(lbs)) / 150)
        except Exception:
            pax = "?"
        print(f"  {lbs:>6s} lbs (~{pax} pax) : {int(c['cnt']):,} elevators")

    print("\n=== 2. OFFICE vs RESIDENTIAL MTA SUBWAY WAVES (wujg-7c2s, Oct 2024) ===")
    mta_url = "https://data.ny.gov/resource/wujg-7c2s.json"

    # Grand Central-42 St (Office hub) vs Jackson Hts-Roosevelt Av / Bedford Av (Residential hubs)
    # First get exact station_complex names for Grand Central and Bedford Av
    stations = {}
    for label, query_name in [
        ("office_grand_central", "Grand Central"),
        ("office_fulton_st", "Fulton St"),
        ("res_bedford_av", "Bedford Av"),
        ("res_roosevelt_av", "Jackson Hts-Roosevelt"),
    ]:
        rows = fetch_json(
            mta_url,
            {
                "$select": "date_extract_hh(transit_timestamp) as hour, sum(ridership) as rides",
                "$where": f"transit_timestamp >= '2024-10-01T00:00:00' AND transit_timestamp < '2024-11-01T00:00:00' AND station_complex LIKE '%{query_name}%' AND date_extract_dow(transit_timestamp) BETWEEN 1 AND 5",
                "$group": "hour",
                "$order": "hour ASC",
                "$limit": 24,
            },
        )
        hourly = {int(float(r["hour"])): float(r["rides"]) for r in rows}
        tot = sum(hourly.values())
        pcts = [round(100.0 * hourly.get(h, 0.0) / tot, 2) if tot else 0.0 for h in range(24)]
        stations[label] = {
            "station_complex": query_name,
            "oct_weekday_total_entries": int(tot),
            "hourly_pct": pcts,
        }
        print(f"\n{query_name} (Oct 2024 weekday entries = {int(tot):,}):")
        print(f"  08:00={pcts[8]:5.2f}% | 12:00={pcts[12]:5.2f}% | 17:00={pcts[17]:5.2f}% | 18:00={pcts[18]:5.2f}%")

    out = {
        "juyv_top_buildings": highrise,
        "juyv_capacity_distribution": cap_dist,
        "mta_office_vs_residential": stations,
    }
    out_path = DATA_DIR / "real_buildings_and_waves.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
