#!/usr/bin/env python3
"""Download and explore real NYC datasets for Episode 20 (Elevators):
1. NYC DOB Elevators (e5aq-a4j2) — active passenger elevators & building concentrations.
2. NYC MTA Subway Hourly Ridership (wujg-7c2s) — real weekday morning/evening arrival waves.
3. NYC PLUTO (64uk-42ks) — building floor counts for tallest Manhattan office towers.
"""

from __future__ import annotations

import json
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str, params: dict | None = None) -> list[dict]:
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def main() -> None:
    print("=== 1. NYC DOB ELEVATORS (e5aq-a4j2) ===")
    dob_url = "https://data.cityofnewyork.us/resource/e5aq-a4j2.json"

    # Total devices by type & status
    summary = fetch_json(
        dob_url,
        {
            "$select": "device_type, device_status, count(*) as cnt",
            "$group": "device_type, device_status",
            "$order": "cnt DESC",
            "$limit": 20,
        },
    )
    print("Top device_type / status:")
    for row in summary[:10]:
        print(f"  {row.get('device_type')} | {row.get('device_status')} : {int(row['cnt']):,}")

    # Top buildings (BIN) by active elevators
    top_bins = fetch_json(
        dob_url,
        {
            "$select": "bin, house_number, street_name, borough, count(*) as elev_count",
            "$where": "device_status='Active' AND device_type='Elevator'",
            "$group": "bin, house_number, street_name, borough",
            "$order": "elev_count DESC",
            "$limit": 30,
        },
    )
    print("\nTop 15 NYC buildings by Active Elevators:")
    for row in top_bins[:15]:
        print(
            f"  BIN {row.get('bin')} | {row.get('house_number')} {row.get('street_name')} ({row.get('borough')}): {row['elev_count']} elevators"
        )

    # Distribution of elevator counts per building in Manhattan
    mn_dist = fetch_json(
        dob_url,
        {
            "$select": "bin, count(*) as elev_count",
            "$where": "device_status='Active' AND device_type='Elevator' AND borough='Manhattan'",
            "$group": "bin",
            "$order": "elev_count DESC",
            "$limit": 50000,
        },
    )
    counts = [int(r["elev_count"]) for r in mn_dist]
    print(f"\nManhattan buildings with active elevators: {len(counts):,}, total elevators: {sum(counts):,}")
    print(
        f"  1-2 elev: {sum(1 for c in counts if c <= 2):,} | 3-5: {sum(1 for c in counts if 3 <= c <= 5):,} | "
        f"6-15: {sum(1 for c in counts if 6 <= c <= 15):,} | 16+: {sum(1 for c in counts if c >= 16):,}"
    )

    # Save DOB summary + top buildings
    (DATA_DIR / "nyc_dob_elevators_summary.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "top_buildings": top_bins,
                "manhattan_building_count": len(counts),
                "manhattan_total_elevators": sum(counts),
                "manhattan_distribution": {
                    "1_to_2": sum(1 for c in counts if c <= 2),
                    "3_to_5": sum(1 for c in counts if 3 <= c <= 5),
                    "6_to_15": sum(1 for c in counts if 6 <= c <= 15),
                    "16_plus": sum(1 for c in counts if c >= 16),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== 2. MTA SUBWAY HOURLY RIDERSHIP (wujg-7c2s) ===")
    mta_url = "https://data.ny.gov/resource/wujg-7c2s.json"

    # Latest timestamp (fast indexed order)
    latest = fetch_json(mta_url, {"$select": "transit_timestamp", "$order": "transit_timestamp DESC", "$limit": 1})
    print("Latest MTA timestamp:", latest)

    # Oct 2024 Manhattan hourly profile + total rides in Oct 2024
    hourly_midtown = fetch_json(
        mta_url,
        {
            "$select": "date_extract_hh(transit_timestamp) as hour, date_extract_dow(transit_timestamp) as dow, sum(ridership) as rides",
            "$where": "transit_timestamp >= '2024-10-01T00:00:00' AND transit_timestamp < '2024-11-01T00:00:00' AND borough = 'Manhattan'",
            "$group": "hour, dow",
            "$order": "dow ASC, hour ASC",
            "$limit": 500,
        },
    )
    print(f"Fetched {len(hourly_midtown)} (dow, hour) buckets for Manhattan Oct 2024.")

    # Compute weekday average hourly profile (dow 1..5 in Socrata: 0=Sun, 1=Mon..5=Fri, 6=Sat)
    weekday_hours = {h: 0.0 for h in range(24)}
    weekend_hours = {h: 0.0 for h in range(24)}
    for r in hourly_midtown:
        h = int(float(r["hour"]))
        dow = int(float(r["dow"]))
        rides = float(r["rides"])
        if 1 <= dow <= 5:
            weekday_hours[h] += rides
        else:
            weekend_hours[h] += rides

    total_wd = sum(weekday_hours.values())
    print("\nManhattan Weekday Hourly Ridership Share (% of daily arrivals):")
    for h in range(24):
        pct = 100.0 * weekday_hours[h] / total_wd if total_wd else 0.0
        bar = "#" * int(pct * 2)
        print(f"  {h:02d}:00 | {pct:5.2f}% | {bar}")

    (DATA_DIR / "mta_manhattan_hourly_oct2024.json").write_text(
        json.dumps(
            {
                "latest_timestamp": latest[0] if latest else {},
                "raw_buckets": hourly_midtown,
                "weekday_hourly_totals": weekday_hours,
                "weekend_hourly_totals": weekend_hours,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved datasets to {DATA_DIR}")


if __name__ == "__main__":
    main()
