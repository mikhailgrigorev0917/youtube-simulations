"""Comprehensive Exploratory Data Analysis on official BTS 2024 & historical flight data."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EP_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = EP_DIR / "data" / "raw"
OUT_PATH = EP_DIR / "data" / "eda_summary.json"

COLS_2024 = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "Distance",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "DepDel15",
    "TaxiOut",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "ArrDel15",
    "TaxiIn",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

DTYPES_2024: dict[str, str] = {
    "Year": "float32",
    "Month": "float32",
    "DayofMonth": "float32",
    "DayOfWeek": "float32",
    "FlightDate": "string",
    "Reporting_Airline": "string",
    "Tail_Number": "string",
    "Flight_Number_Reporting_Airline": "float32",
    "Origin": "string",
    "Dest": "string",
    "Distance": "float32",
    "CRSDepTime": "float32",
    "DepTime": "float32",
    "DepDelay": "float32",
    "DepDel15": "float32",
    "TaxiOut": "float32",
    "CRSArrTime": "float32",
    "ArrTime": "float32",
    "ArrDelay": "float32",
    "ArrDel15": "float32",
    "TaxiIn": "float32",
    "Cancelled": "float32",
    "CancellationCode": "string",
    "Diverted": "float32",
    "CRSElapsedTime": "float32",
    "ActualElapsedTime": "float32",
    "AirTime": "float32",
    "CarrierDelay": "float32",
    "WeatherDelay": "float32",
    "NASDelay": "float32",
    "SecurityDelay": "float32",
    "LateAircraftDelay": "float32",
}

TOP_PAIRS = [
    ("JFK", "LAX"),
    ("LAX", "JFK"),
    ("ORD", "LGA"),
    ("LGA", "ORD"),
    ("ATL", "LGA"),
    ("SFO", "JFK"),
    ("BOS", "DCA"),
    ("DEN", "ORD"),
    ("DFW", "ORD"),
    ("LAX", "SFO"),
]

TOP_AIRLINES = ["DL", "UA", "AA", "WN", "B6", "NK", "AS", "F9"]


def read_bts_zip(zip_path: Path, desired_cols: list[str], dtypes: dict[str, str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as f:
            header_line = f.readline().decode("utf-8", errors="replace").strip()
        avail = [c.strip().strip('"') for c in header_line.split(",")]
        col_map = {c.lower(): c for c in avail}

        usecols = []
        rename_map = {}
        for c in desired_cols:
            if c in avail:
                usecols.append(c)
            elif c.lower() in col_map:
                actual = col_map[c.lower()]
                usecols.append(actual)
                rename_map[actual] = c

        use_dtypes = {k: v for k, v in (dtypes or {}).items() if k in usecols}
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, usecols=usecols, dtype=use_dtypes, low_memory=False)
        if rename_map:
            df = df.rename(columns=rename_map)
        return df


def load_2024() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("bts_2024_*.zip"))
    if not files:
        raise FileNotFoundError(f"No 2024 BTS zips found in {RAW_DIR}")
    frames = []
    for p in files:
        print(f"  reading {p.name}...", flush=True)
        df_m = read_bts_zip(p, COLS_2024, DTYPES_2024)
        frames.append(df_m)
    df = pd.concat(frames, ignore_index=True)
    for int_col in ["Year", "Month", "DayofMonth", "DayOfWeek"]:
        df[int_col] = df[int_col].fillna(-1).astype("int16")
    for cat_col in ["Reporting_Airline", "Origin", "Dest"]:
        df[cat_col] = df[cat_col].astype("category")
    return df


def safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, 4)


def compute_overview(df: pd.DataFrame) -> dict[str, Any]:
    total = int(len(df))
    cancelled = int((df["Cancelled"] == 1).sum())
    diverted = int((df["Diverted"] == 1).sum())
    operated = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]

    dep = operated["DepDelay"].dropna()
    arr = operated["ArrDelay"].dropna()

    return {
        "total_flights": total,
        "operated_flights": int(len(operated)),
        "cancelled_flights": cancelled,
        "cancelled_pct": safe_float(100.0 * cancelled / total),
        "diverted_flights": diverted,
        "diverted_pct": safe_float(100.0 * diverted / total),
        "dep_delay": {
            "count": int(len(dep)),
            "pct_ge_15": safe_float(100.0 * (dep >= 15).mean()),
            "pct_ge_60": safe_float(100.0 * (dep >= 60).mean()),
            "pct_ge_120": safe_float(100.0 * (dep >= 120).mean()),
            "mean": safe_float(dep.mean()),
            "median": safe_float(dep.median()),
            "p90": safe_float(np.percentile(dep, 90)),
            "p95": safe_float(np.percentile(dep, 95)),
            "p99": safe_float(np.percentile(dep, 99)),
        },
        "arr_delay": {
            "count": int(len(arr)),
            "pct_ge_15": safe_float(100.0 * (arr >= 15).mean()),
            "pct_ge_60": safe_float(100.0 * (arr >= 60).mean()),
            "pct_ge_120": safe_float(100.0 * (arr >= 120).mean()),
            "mean": safe_float(arr.mean()),
            "median": safe_float(arr.median()),
            "p90": safe_float(np.percentile(arr, 90)),
            "p95": safe_float(np.percentile(arr, 95)),
            "p99": safe_float(np.percentile(arr, 99)),
        },
    }


def compute_delay_causes(operated: pd.DataFrame) -> dict[str, Any]:
    causes = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    delayed = operated[operated["ArrDelay"] >= 15]
    n_delayed = int(len(delayed))

    totals = {c: float(delayed[c].fillna(0).sum()) for c in causes}
    grand_total_min = sum(totals.values())
    shares = {c: safe_float(100.0 * totals[c] / grand_total_min) for c in causes}
    pct_nonzero = {c: safe_float(100.0 * (delayed[c].fillna(0) > 0).mean()) for c in causes}
    mean_when_nonzero = {
        c: safe_float(delayed.loc[delayed[c].fillna(0) > 0, c].mean()) for c in causes
    }

    return {
        "delayed_flights_count": n_delayed,
        "total_attributed_delay_minutes": round(grand_total_min, 1),
        "minutes_by_cause": {c: round(v, 1) for c, v in totals.items()},
        "share_of_delay_minutes_pct": shares,
        "pct_of_delayed_flights_with_cause": pct_nonzero,
        "mean_minutes_when_present": mean_when_nonzero,
    }


def compute_time_of_day(df: pd.DataFrame) -> dict[str, Any]:
    tmp = df[["CRSDepTime", "Cancelled", "Diverted", "DepDelay", "ArrDelay"]].copy()
    crs = tmp["CRSDepTime"].fillna(-1).astype("int32")
    hour = (crs // 100) % 24
    tmp["dep_hour"] = np.where((crs >= 0) & (hour >= 0) & (hour <= 23), hour, -1)
    tmp = tmp[tmp["dep_hour"] >= 0]

    rows = []
    for h in range(5, 24):
        sub = tmp[tmp["dep_hour"] == h]
        if len(sub) == 0:
            continue
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        arr = op["ArrDelay"].dropna()
        dep = op["DepDelay"].dropna()
        rows.append(
            {
                "hour": int(h),
                "total_flights": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "mean_dep_delay": safe_float(dep.mean()),
                "mean_arr_delay": safe_float(arr.mean()),
                "p90_arr_delay": safe_float(np.percentile(arr, 90)) if len(arr) else None,
                "p95_arr_delay": safe_float(np.percentile(arr, 95)) if len(arr) else None,
                "pct_arr_ge_15": safe_float(100.0 * (arr >= 15).mean()) if len(arr) else None,
                "pct_arr_ge_60": safe_float(100.0 * (arr >= 60).mean()) if len(arr) else None,
            }
        )
    return {"by_hour_05_23": rows}


def compute_tail_cascade(df: pd.DataFrame) -> dict[str, Any]:
    cols = [
        "FlightDate",
        "Tail_Number",
        "CRSDepTime",
        "DepDelay",
        "ArrDelay",
        "ArrDel15",
        "LateAircraftDelay",
        "Cancelled",
        "Diverted",
    ]
    sub = df[cols].copy()
    sub = sub[sub["Tail_Number"].notna() & (sub["Tail_Number"].str.strip() != "")]
    sub = sub.sort_values(["FlightDate", "Tail_Number", "CRSDepTime"], kind="mergesort")
    sub["leg_num"] = sub.groupby(["FlightDate", "Tail_Number"], sort=False).cumcount() + 1

    op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)].copy()
    op["leg_bucket"] = np.where(op["leg_num"] >= 7, 7, op["leg_num"])

    by_leg = []
    for leg in range(1, 8):
        g = op[op["leg_bucket"] == leg]
        arr = g["ArrDelay"].dropna()
        dep = g["DepDelay"].dropna()
        by_leg.append(
            {
                "leg": "7+" if leg == 7 else str(leg),
                "count": int(len(g)),
                "mean_dep_delay": safe_float(dep.mean()),
                "mean_arr_delay": safe_float(arr.mean()),
                "pct_arr_ge_15": safe_float(100.0 * (arr >= 15).mean()),
                "pct_late_aircraft_gt_0": safe_float(100.0 * (g["LateAircraftDelay"].fillna(0) > 0).mean()),
            }
        )

    # Conditional cascade keyed on Leg 1 DepDelay (on days with operated Leg 1)
    leg1 = op[op["leg_num"] == 1][["FlightDate", "Tail_Number", "DepDelay"]].rename(
        columns={"DepDelay": "leg1_dep_delay"}
    )
    op_with_l1 = op.merge(leg1, on=["FlightDate", "Tail_Number"], how="inner")

    buckets = [
        ("on_time_or_early_le_0", lambda s: s <= 0),
        ("15_to_30", lambda s: (s >= 15) & (s < 30)),
        ("30_to_60", lambda s: (s >= 30) & (s < 60)),
        ("60_to_120", lambda s: (s >= 60) & (s < 120)),
    ]

    conditional = {}
    for label, cond_fn in buckets:
        b_df = op_with_l1[cond_fn(op_with_l1["leg1_dep_delay"])]
        legs_out = []
        for leg in [1, 2, 3, 4, 5]:
            lg = b_df[b_df["leg_num"] == leg]
            if len(lg) == 0:
                continue
            legs_out.append(
                {
                    "leg": leg,
                    "count": int(len(lg)),
                    "mean_dep_delay": safe_float(lg["DepDelay"].mean()),
                    "mean_arr_delay": safe_float(lg["ArrDelay"].mean()),
                    "pct_arr_ge_15": safe_float(100.0 * (lg["ArrDelay"] >= 15).mean()),
                }
            )

        # Average total positive downstream delay minutes across legs >= 2 per tail-day
        downstream = b_df[b_df["leg_num"] >= 2].copy()
        downstream["pos_arr_delay"] = downstream["ArrDelay"].clip(lower=0)
        # Include tail-days that had a Leg 2+ so denominator is aircraft that continued flying
        per_tail_day = downstream.groupby(["FlightDate", "Tail_Number"], sort=False)["pos_arr_delay"].agg(
            total_downstream_min="sum", downstream_legs="count"
        )
        conditional[label] = {
            "tail_days_with_leg1": int(b_df[b_df["leg_num"] == 1].shape[0]),
            "tail_days_with_downstream": int(len(per_tail_day)),
            "avg_downstream_legs": safe_float(per_tail_day["downstream_legs"].mean()),
            "avg_total_downstream_delay_min": safe_float(per_tail_day["total_downstream_min"].mean()),
            "by_leg": legs_out,
        }

    return {"by_leg_num": by_leg, "conditional_on_leg1": conditional}


def compute_schedule_padding_2024(operated: pd.DataFrame) -> dict[str, Any]:
    valid = operated.dropna(subset=["DepDelay", "ArrDelay", "CRSElapsedTime", "ActualElapsedTime"]).copy()
    valid["padding"] = valid["CRSElapsedTime"] - valid["ActualElapsedTime"]

    dep_gt_0 = valid[valid["DepDelay"] > 0]
    dep_ge_15 = valid[valid["DepDelay"] >= 15]

    by_airline = []
    for al in TOP_AIRLINES:
        sub = valid[valid["Reporting_Airline"] == al]
        if len(sub) == 0:
            continue
        sub_dep15 = sub[sub["DepDelay"] >= 15]
        by_airline.append(
            {
                "airline": al,
                "operated_flights": int(len(sub)),
                "pct_arr_early_lt_0": safe_float(100.0 * (sub["ArrDelay"] < 0).mean()),
                "median_padding_min": safe_float(sub["padding"].median()),
                "mean_padding_min": safe_float(sub["padding"].mean()),
                "pct_dep_ge15_arr_lt15": safe_float(100.0 * (sub_dep15["ArrDelay"] < 15).mean())
                if len(sub_dep15)
                else None,
            }
        )

    return {
        "pct_arr_early_lt_0": safe_float(100.0 * (valid["ArrDelay"] < 0).mean()),
        "pct_dep_gt0_arr_le0": safe_float(100.0 * (dep_gt_0["ArrDelay"] <= 0).mean()),
        "pct_dep_ge15_arr_lt15": safe_float(100.0 * (dep_ge_15["ArrDelay"] < 15).mean()),
        "pct_dep_ge15_arr_le0": safe_float(100.0 * (dep_ge_15["ArrDelay"] <= 0).mean()),
        "median_padding_min": safe_float(valid["padding"].median()),
        "mean_padding_min": safe_float(valid["padding"].mean()),
        "by_airline": by_airline,
    }


def compute_historical_padding() -> dict[str, Any]:
    hist_files = sorted(RAW_DIR.glob("bts_*_07.zip"))
    desired = [
        "Year",
        "Origin",
        "Dest",
        "Cancelled",
        "Diverted",
        "CRSElapsedTime",
        "ActualElapsedTime",
        "AirTime",
        "TaxiOut",
        "DepDelay",
        "ArrDelay",
    ]
    pair_set = set(TOP_PAIRS)
    year_results: dict[str, Any] = {}

    for p in hist_files:
        df = read_bts_zip(p, desired)
        year = str(int(df["Year"].dropna().iloc[0]))
        op = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].copy()
        op["padding"] = op["CRSElapsedTime"] - op["ActualElapsedTime"]

        # Filter to top 10 pairs
        op["pair"] = list(zip(op["Origin"].astype(str), op["Dest"].astype(str)))
        sub_pairs = op[op["pair"].isin(pair_set)]

        pair_stats = {}
        for o, d in TOP_PAIRS:
            g = sub_pairs[(sub_pairs["Origin"] == o) & (sub_pairs["Dest"] == d)]
            if len(g) < 10:
                continue
            pair_stats[f"{o}-{d}"] = {
                "count": int(len(g)),
                "median_crs_elapsed": safe_float(g["CRSElapsedTime"].median()),
                "median_actual_elapsed": safe_float(g["ActualElapsedTime"].median()),
                "median_air_time": safe_float(g["AirTime"].median()) if "AirTime" in g and g["AirTime"].notna().any() else None,
                "median_taxi_out": safe_float(g["TaxiOut"].median()) if "TaxiOut" in g and g["TaxiOut"].notna().any() else None,
                "median_padding": safe_float(g["padding"].median()),
                "mean_padding": safe_float(g["padding"].mean()),
            }

        year_results[year] = {
            "total_july_flights": int(len(df)),
            "overall_july_median_padding": safe_float(op["padding"].median()),
            "overall_july_pct_arr_early": safe_float(100.0 * (op["ArrDelay"] < 0).mean()),
            "top_pairs": pair_stats,
        }

    return year_results


def compute_14_min_cliff(operated: pd.DataFrame) -> dict[str, Any]:
    arr = operated["ArrDelay"].dropna().astype("int32")
    window = arr[(arr >= -10) & (arr <= 25)]
    counts = window.value_counts().sort_index()
    hist = {str(int(k)): int(counts.get(k, 0)) for k in range(-10, 26)}

    dep = operated["DepDelay"].dropna().astype("int32")
    dep_window = dep[(dep >= -10) & (dep <= 25)]
    dep_counts = dep_window.value_counts().sort_index()
    dep_hist = {str(int(k)): int(dep_counts.get(k, 0)) for k in range(-10, 26)}

    c13, c14, c15, c16 = hist["13"], hist["14"], hist["15"], hist["16"]
    return {
        "arr_delay_counts_-10_to_25": hist,
        "dep_delay_counts_-10_to_25": dep_hist,
        "arr_14_vs_15_ratio": safe_float(c14 / c15) if c15 else None,
        "arr_drop_14_to_15_pct": safe_float(100.0 * (c14 - c15) / c14) if c14 else None,
        "arr_key_minutes": {"12": hist["12"], "13": c13, "14": c14, "15": c15, "16": c16, "17": hist["17"]},
    }


def compute_hazard_trap(operated: pd.DataFrame) -> dict[str, Any]:
    dep = operated["DepDelay"].dropna().to_numpy(dtype=np.float64)
    thresholds = [0, 15, 30, 45, 60, 90, 120, 150, 180]
    rows = []
    for t in thresholds:
        cond = dep[dep >= t]
        rem = cond - t
        rows.append(
            {
                "waited_min_t": t,
                "flights_still_waiting": int(len(cond)),
                "mean_remaining_wait_min": safe_float(rem.mean()),
                "median_remaining_wait_min": safe_float(np.median(rem)),
                "p90_remaining_wait_min": safe_float(np.percentile(rem, 90)),
                "prob_wait_another_60m_pct": safe_float(100.0 * (rem >= 60).mean()),
            }
        )
    return {"gate_hazard_curve": rows}


def compute_structural_anomalies(df: pd.DataFrame, operated: pd.DataFrame) -> dict[str, Any]:
    # Day of week (1=Mon .. 7=Sun)
    dow_rows = []
    for d in range(1, 8):
        sub = df[df["DayOfWeek"] == d]
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        dow_rows.append(
            {
                "day_of_week": d,
                "total_flights": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "mean_arr_delay": safe_float(op["ArrDelay"].mean()),
                "pct_arr_ge_15": safe_float(100.0 * (op["ArrDelay"] >= 15).mean()),
            }
        )

    # Month (1..12)
    month_rows = []
    for m in range(1, 13):
        sub = df[df["Month"] == m]
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        month_rows.append(
            {
                "month": m,
                "total_flights": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "mean_arr_delay": safe_float(op["ArrDelay"].mean()),
                "pct_arr_ge_15": safe_float(100.0 * (op["ArrDelay"] >= 15).mean()),
            }
        )

    # Worst single days of 2024
    daily = df.groupby("FlightDate", sort=False).agg(
        total_flights=("Cancelled", "count"),
        cancelled_count=("Cancelled", lambda s: int((s == 1).sum())),
        mean_arr_delay=("ArrDelay", "mean"),
        pct_arr_ge_15=("ArrDelay", lambda s: 100.0 * (s.dropna() >= 15).mean()),
    )
    daily["cancelled_pct"] = 100.0 * daily["cancelled_count"] / daily["total_flights"]

    worst_cancel = daily.sort_values("cancelled_count", ascending=False).head(7)
    worst_delay = daily.sort_values("mean_arr_delay", ascending=False).head(7)

    # Distance buckets
    bins = [0, 300, 600, 1000, 1500, 2000, 10000]
    labels = ["<300", "300-600", "600-1000", "1000-1500", "1500-2000", ">2000"]
    df_dist = pd.cut(df["Distance"], bins=bins, labels=labels, right=False)
    dist_rows = []
    for lbl in labels:
        sub = df[df_dist == lbl]
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        pad = op["CRSElapsedTime"] - op["ActualElapsedTime"]
        dist_rows.append(
            {
                "distance_bucket": lbl,
                "total_flights": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "pct_arr_ge_15": safe_float(100.0 * (op["ArrDelay"] >= 15).mean()),
                "mean_arr_delay": safe_float(op["ArrDelay"].mean()),
                "median_padding_min": safe_float(pad.median()),
            }
        )

    # Top 15 busiest origin airports
    top_airports = df["Origin"].value_counts().head(15).index.tolist()
    airport_rows = []
    for ap in top_airports:
        sub = df[df["Origin"] == ap]
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        airport_rows.append(
            {
                "airport": str(ap),
                "total_departures": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "mean_dep_delay": safe_float(op["DepDelay"].mean()),
                "mean_arr_delay": safe_float(op["ArrDelay"].mean()),
                "mean_taxi_out": safe_float(op["TaxiOut"].mean()),
                "pct_dep_ge_15": safe_float(100.0 * (op["DepDelay"] >= 15).mean()),
            }
        )

    # Airlines overall comparison
    airlines = df["Reporting_Airline"].value_counts().index.tolist()
    airline_rows = []
    for al in airlines:
        sub = df[df["Reporting_Airline"] == al]
        op = sub[(sub["Cancelled"] == 0) & (sub["Diverted"] == 0)]
        pad = op["CRSElapsedTime"] - op["ActualElapsedTime"]
        airline_rows.append(
            {
                "airline": str(al),
                "total_flights": int(len(sub)),
                "cancelled_pct": safe_float(100.0 * (sub["Cancelled"] == 1).mean()),
                "mean_arr_delay": safe_float(op["ArrDelay"].mean()),
                "pct_arr_ge_15": safe_float(100.0 * (op["ArrDelay"] >= 15).mean()),
                "median_padding_min": safe_float(pad.median()),
            }
        )

    return {
        "by_day_of_week": dow_rows,
        "by_month": month_rows,
        "worst_days_by_cancellations": [
            {
                "date": str(idx),
                "total_flights": int(r["total_flights"]),
                "cancelled_count": int(r["cancelled_count"]),
                "cancelled_pct": safe_float(r["cancelled_pct"]),
                "mean_arr_delay": safe_float(r["mean_arr_delay"]),
            }
            for idx, r in worst_cancel.iterrows()
        ],
        "worst_days_by_mean_delay": [
            {
                "date": str(idx),
                "total_flights": int(r["total_flights"]),
                "cancelled_count": int(r["cancelled_count"]),
                "cancelled_pct": safe_float(r["cancelled_pct"]),
                "mean_arr_delay": safe_float(r["mean_arr_delay"]),
            }
            for idx, r in worst_delay.iterrows()
        ],
        "by_distance_bucket": dist_rows,
        "top_15_airports": airport_rows,
        "by_airline": airline_rows,
    }


def main() -> None:
    print("Loading 2024 BTS data...")
    df = load_2024()
    print(f"Loaded {len(df):,} rows from 2024.")
    operated = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]

    summary = {
        "overview_2024": compute_overview(df),
        "delay_causes_2024": compute_delay_causes(operated),
        "time_of_day_cliff_2024": compute_time_of_day(df),
        "tail_number_cascade_2024": compute_tail_cascade(df),
        "schedule_padding_2024": compute_schedule_padding_2024(operated),
        "historical_july_padding": compute_historical_padding(),
        "fourteen_minute_cliff_2024": compute_14_min_cliff(operated),
        "gate_hazard_trap_2024": compute_hazard_trap(operated),
        "structural_anomalies_2024": compute_structural_anomalies(df, operated),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved EDA summary to {OUT_PATH}")


if __name__ == "__main__":
    main()
