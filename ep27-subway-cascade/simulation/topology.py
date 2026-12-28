"""Real-world calibrated topology for NYC Subway DeKalb Avenue Interlocking (B Division).

Grounded in published MTA infrastructure facts:
  - 5 B-Division lines passing through or converging at DeKalb / Downtown Brooklyn: B, D, N, Q, R
  - 18 interlocking switches handling ~1,600+ trains/day (1915 flat at-grade diamond layout)
  - Cross-river corridors: Manhattan Bridge (4 tracks: B/D north, N/Q south) and Montague St Tunnel (2 tracks: R)
  - 36 key stations across 3 boroughs (Brooklyn, Manhattan, Queens) + Bronx-bound northern trunk anchors
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    borough: str  # "Brooklyn" | "Manhattan" | "Queens"
    x: float      # Normalized 0..1000 SVG map space
    y: float      # Normalized 0..1000 SVG map space
    lines: Tuple[str, ...]
    rider_weight: float  # Relative AM rush-hour demand weight
    is_interlocking: bool = False
    is_terminal: bool = False


@dataclass(frozen=True)
class LineSpec:
    code: str
    color: str
    corridor: str         # "brighton" (B/Q) or "fourth_ave" (D/N/R)
    crossing: str         # "bridge" or "tunnel"
    base_headway_min: float
    trains_per_hour_peak: float
    avg_load_factor: float
    one_seat_displaced_share: float  # Share of riders needing cross-platform transfer if de-interlined
    route_stations: Tuple[str, ...]  # Ordered southbound -> northbound (into Manhattan/Queens)


# Real MTA line colors (official)
LINE_COLORS: Dict[str, str] = {
    "B": "#FF6319",
    "D": "#FF6319",
    "N": "#FCCC0A",
    "Q": "#FCCC0A",
    "R": "#FCCC0A",
}

# Published MTA infrastructure anchor constants
MTA_REAL_FACTS: Dict[str, object] = {
    "interlocking_name": "DeKalb Avenue Interlocking",
    "borough": "Downtown Brooklyn",
    "built_year": 1915,
    "switches_count": 18,
    "daily_trains": 1600,
    "system_daily_riders_m": 4.5,
    "train_capacity_riders": 1100,
    "lines": ["B", "D", "N", "Q", "R"],
    "cbtc_target_corridor": "6th Ave / DeKalb Interlocking",
    "source_notes": (
        "MTA Eliminating Bottlenecks & Capital Plan reports (DeKalb interlocking, 18 switches, "
        "1,600+ trains/day, ~4.5M daily subway riders systemwide, R160/R211 10-car capacity ~1,100)."
    ),
}

# 36 key stations across Brooklyn, Manhattan, and Queens (normalized 1000x1000 map coords)
STATIONS: Tuple[Station, ...] = (
    # --- Brooklyn: South / Coney Island / Bay Ridge ---
    Station("coney_island", "Coney Island", "Brooklyn", 585, 920, ("D", "N", "Q"), 1.0, is_terminal=True),
    Station("brighton_beach", "Brighton Beach", "Brooklyn", 650, 905, ("B", "Q"), 0.85, is_terminal=True),
    Station("sheepshead_bay", "Sheepshead Bay", "Brooklyn", 645, 845, ("B", "Q"), 0.80),
    Station("kings_hwy_b", "Kings Hwy (B/Q)", "Brooklyn", 635, 790, ("B", "Q"), 0.90),
    Station("newkirk_plaza", "Newkirk Plaza", "Brooklyn", 622, 740, ("B", "Q"), 0.80),
    Station("church_ave_bq", "Church Ave (B/Q)", "Brooklyn", 605, 695, ("B", "Q"), 0.95),
    Station("prospect_park", "Prospect Park", "Brooklyn", 580, 645, ("B", "Q"), 1.05),
    Station("bay_ridge_95", "Bay Ridge-95 St", "Brooklyn", 390, 880, ("R",), 0.70, is_terminal=True),
    Station("59th_st_bk", "59 St (N/R)", "Brooklyn", 425, 795, ("N", "R"), 1.00),
    Station("36th_st_bk", "36 St (D/N/R)", "Brooklyn", 450, 725, ("D", "N", "R"), 1.15),
    Station("atlantic_barclays", "Atlantic Av-Barclays", "Brooklyn", 505, 625, ("B", "D", "N", "Q", "R"), 1.85),
    Station("dekalb_av", "DeKalb Av", "Brooklyn", 475, 570, ("B", "D", "N", "Q", "R"), 2.10, is_interlocking=True),
    Station("jay_st_court", "Court St / Borough Hall", "Brooklyn", 420, 560, ("R",), 1.15),
    Station("bridge_bk", "Manhattan Bridge (BK)", "Brooklyn", 455, 520, ("B", "D", "N", "Q"), 1.40),
    Station("montague_tun", "Montague St Tunnel", "Brooklyn", 385, 535, ("R",), 0.95),
    # --- Manhattan: Lower / Midtown / Uptown ---
    Station("canal_st_nqr", "Canal St (N/Q/R)", "Manhattan", 365, 465, ("N", "Q", "R"), 1.40),
    Station("grand_st_bd", "Grand St (B/D)", "Manhattan", 405, 455, ("B", "D"), 1.25),
    Station("whitehall", "Whitehall St", "Manhattan", 320, 515, ("R",), 1.00),
    Station("cortlandt", "Cortlandt / City Hall", "Manhattan", 330, 480, ("R",), 0.95),
    Station("bway_lafayette", "W 4 St / Bway-Laf", "Manhattan", 365, 415, ("B", "D"), 1.45),
    Station("union_sq", "14 St-Union Sq", "Manhattan", 395, 385, ("N", "Q", "R"), 1.80),
    Station("herald_sq", "34 St-Herald Sq", "Manhattan", 370, 330, ("B", "D", "N", "Q", "R"), 2.00),
    Station("times_sq", "Times Sq-42 St", "Manhattan", 345, 295, ("N", "Q", "R"), 1.95),
    Station("bryant_park", "42 St-Bryant Pk", "Manhattan", 385, 295, ("B", "D"), 1.65),
    Station("rockefeller", "47-50 Sts-Rockefeller", "Manhattan", 390, 260, ("B", "D"), 1.55),
    Station("57th_7th", "57 St-7 Av", "Manhattan", 360, 240, ("N", "Q", "R"), 1.30),
    Station("59th_columbus", "59 St-Columbus Cir", "Manhattan", 330, 225, ("B", "D"), 1.50),
    Station("lex_59", "Lexington Av/59 St", "Manhattan", 435, 235, ("N", "R"), 1.35),
    Station("lex_63", "Lexington Av/63 St", "Manhattan", 455, 210, ("Q",), 1.10),
    Station("72nd_2av", "72 St (2nd Ave)", "Manhattan", 495, 175, ("Q",), 1.00),
    Station("96th_2av", "96 St (2nd Ave)", "Manhattan", 535, 120, ("Q",), 1.05, is_terminal=True),
    Station("125th_bd", "125 St (B/D)", "Manhattan", 355, 125, ("B", "D"), 1.15),
    Station("145th_bd", "145 St / 205 St", "Manhattan", 380, 65, ("B", "D"), 0.90, is_terminal=True),
    # --- Queens: Astoria & Forest Hills corridor ---
    Station("queensboro_plaza", "Queensboro Plaza", "Queens", 585, 260, ("N",), 1.30),
    Station("steinway_forest", "Steinway / Forest Hills", "Queens", 705, 295, ("R",), 1.15, is_terminal=True),
    Station("astoria_ditmars", "Astoria-Ditmars Blvd", "Queens", 645, 165, ("N",), 1.05, is_terminal=True),
)

STATION_BY_ID: Dict[str, Station] = {s.id: s for s in STATIONS}

LINES: Tuple[LineSpec, ...] = (
    LineSpec(
        code="B",
        color="#FF6319",
        corridor="brighton",
        crossing="bridge",
        base_headway_min=8.0,
        trains_per_hour_peak=7.5,
        avg_load_factor=0.88,
        one_seat_displaced_share=0.22,
        route_stations=(
            "brighton_beach", "sheepshead_bay", "kings_hwy_b", "newkirk_plaza",
            "church_ave_bq", "prospect_park", "atlantic_barclays", "dekalb_av",
            "bridge_bk", "grand_st_bd", "bway_lafayette", "herald_sq",
            "bryant_park", "rockefeller", "59th_columbus", "125th_bd", "145th_bd",
        ),
    ),
    LineSpec(
        code="Q",
        color="#FCCC0A",
        corridor="brighton",
        crossing="bridge",
        base_headway_min=6.5,
        trains_per_hour_peak=9.2,
        avg_load_factor=0.92,
        one_seat_displaced_share=0.14,
        route_stations=(
            "coney_island", "brighton_beach", "sheepshead_bay", "kings_hwy_b",
            "newkirk_plaza", "church_ave_bq", "prospect_park", "atlantic_barclays",
            "dekalb_av", "bridge_bk", "canal_st_nqr", "union_sq",
            "herald_sq", "times_sq", "57th_7th", "lex_63", "72nd_2av", "96th_2av",
        ),
    ),
    LineSpec(
        code="D",
        color="#FF6319",
        corridor="fourth_ave",
        crossing="bridge",
        base_headway_min=8.5,
        trains_per_hour_peak=7.0,
        avg_load_factor=0.86,
        one_seat_displaced_share=0.20,
        route_stations=(
            "coney_island", "36th_st_bk", "atlantic_barclays", "dekalb_av",
            "bridge_bk", "grand_st_bd", "bway_lafayette", "herald_sq",
            "bryant_park", "rockefeller", "59th_columbus", "125th_bd", "145th_bd",
        ),
    ),
    LineSpec(
        code="N",
        color="#FCCC0A",
        corridor="fourth_ave",
        crossing="bridge",
        base_headway_min=8.5,
        trains_per_hour_peak=7.0,
        avg_load_factor=0.89,
        one_seat_displaced_share=0.16,
        route_stations=(
            "coney_island", "59th_st_bk", "36th_st_bk", "atlantic_barclays",
            "dekalb_av", "bridge_bk", "canal_st_nqr", "union_sq",
            "herald_sq", "times_sq", "57th_7th", "lex_59",
            "queensboro_plaza", "astoria_ditmars",
        ),
    ),
    LineSpec(
        code="R",
        color="#FCCC0A",
        corridor="fourth_ave",
        crossing="tunnel",
        base_headway_min=9.5,
        trains_per_hour_peak=6.3,
        avg_load_factor=0.82,
        one_seat_displaced_share=0.05,
        route_stations=(
            "bay_ridge_95", "59th_st_bk", "36th_st_bk", "atlantic_barclays",
            "dekalb_av", "jay_st_court", "montague_tun", "whitehall",
            "cortlandt", "canal_st_nqr", "union_sq", "herald_sq",
            "times_sq", "57th_7th", "lex_59", "steinway_forest",
        ),
    ),
)

LINE_BY_CODE: Dict[str, LineSpec] = {ln.code: ln for ln in LINES}

# Stylized simplified SVG polygon outlines (0..1000 map space) for crisp dark tactical geography
BOROUGH_POLYGONS: Dict[str, List[Tuple[float, float]]] = {
    "Manhattan": [
        (305, 525), (345, 515), (395, 480), (430, 420), (445, 340),
        (465, 250), (520, 175), (560, 105), (535, 65), (410, 45),
        (345, 70), (315, 165), (300, 290), (292, 425),
    ],
    "Brooklyn": [
        (375, 550), (445, 515), (535, 505), (645, 540), (740, 620),
        (765, 760), (720, 915), (560, 945), (400, 910), (355, 815),
        (365, 685),
    ],
    "Queens": [
        (540, 315), (575, 215), (650, 130), (775, 145), (825, 260),
        (805, 405), (710, 495), (615, 480), (550, 400),
    ],
}

# Which lines physically conflict at-grade in the 1915 DeKalb interlocking diamond
# Key = line entering DeKalb, Value = share of throat delay bled to other lines when interlined
CROSS_LINE_BLEED_MATRIX: Dict[str, Dict[str, float]] = {
    "B": {"Q": 0.90, "D": 0.78, "N": 0.74, "R": 0.38},
    "Q": {"B": 0.90, "D": 0.68, "N": 0.72, "R": 0.35},
    "D": {"N": 0.88, "B": 0.76, "Q": 0.65, "R": 0.44},
    "N": {"D": 0.88, "B": 0.72, "Q": 0.70, "R": 0.42},
    "R": {"D": 0.42, "N": 0.40, "B": 0.30, "Q": 0.28},
}


def total_peak_tph() -> float:
    return sum(ln.trains_per_hour_peak for ln in LINES)


def borough_station_ids(borough: str) -> List[str]:
    return [s.id for s in STATIONS if s.borough == borough]
