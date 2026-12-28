"""Discrete-event / fluid-queue cascade simulator for NYC DeKalb Avenue Interlocking.

Models the physical feedback loop behind a 15-minute switch jam at 08:00 AM:
  1. At-grade interlocking bottleneck (shared throat capacity, legacy fixed-block vs CBTC).
  2. Cross-line merge contagion (interlined 1915 flat switches vs de-interlined welded switch).
  3. Dwell-time amplification (longer headway -> larger platform crowd -> slower boarding -> later train).
  4. Terminal turnaround echo waves (delayed trains miss return slots 45-65 min later).
  5. Honest cross-platform transfer penalty for displaced one-seat riders under de-interlining.

Every run is fully deterministic given `seed`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from topology import (
    CROSS_LINE_BLEED_MATRIX,
    LINE_BY_CODE,
    LINES,
    MTA_REAL_FACTS,
    STATIONS,
)

# Line order index for vectorized ops
LINE_CODES: Tuple[str, ...] = tuple(ln.code for ln in LINES)
NUM_LINES = len(LINE_CODES)
RUSH_WINDOW_MIN = 240  # 08:00 -> 12:00 (241 points including t=0)
TRAIN_CAP = float(MTA_REAL_FACTS["train_capacity_riders"])


@dataclass(frozen=True)
class RegimeConfig:
    name: str
    label: str
    cbtc: bool
    deinterlined: bool
    express_bypass: bool = False
    # Throat capacity multiplier relative to scheduled peak arrival rate
    throat_capacity_tph: float = 41.2   # Legacy fixed-block at-grade diamond (rho ~ 0.90)
    # Cross-line spillover coupling multiplier (0.0 when welded/de-interlined)
    bleed_scale: float = 1.0
    # Dwell-time feedback amplification coefficient (higher = heavier boarding slowdown)
    dwell_feedback: float = 0.017
    # Honest cross-platform transfer penalty (minutes) per displaced one-seat rider
    transfer_penalty_min: float = 0.0
    # Turnaround buffer minutes at terminals before echo bleeds into return wave
    terminal_recovery_buffer_min: float = 4.5
    # Signal clearing efficiency multiplier during recovery
    recovery_boost: float = 1.0


REGIMES: Dict[str, RegimeConfig] = {
    "baseline_interlined": RegimeConfig(
        name="baseline_interlined",
        label="1915 Flat Switches + Legacy Signals",
        cbtc=False,
        deinterlined=False,
        throat_capacity_tph=41.2,   # rho = 37.0 / 41.2 = 0.898
        bleed_scale=0.19,
        dwell_feedback=0.0058,
        transfer_penalty_min=0.0,
        terminal_recovery_buffer_min=4.5,
        recovery_boost=1.0,
    ),
    "cbtc_only": RegimeConfig(
        name="cbtc_only",
        label="Digital CBTC Signals (Switches Kept)",
        cbtc=True,
        deinterlined=False,
        throat_capacity_tph=48.0,   # ~16.5% more throat capacity, still crosses at-grade
        bleed_scale=0.16,           # Crossing conflict remains physical!
        dwell_feedback=0.0050,
        transfer_penalty_min=0.0,
        terminal_recovery_buffer_min=5.5,
        recovery_boost=1.12,
    ),
    "deinterlined_weld_switch": RegimeConfig(
        name="deinterlined_weld_switch",
        label="De-Interlined (Switch Welded Shut)",
        cbtc=False,
        deinterlined=True,
        throat_capacity_tph=51.5,   # Eliminates conflicting flat diamond stops (~25% boost)
        bleed_scale=0.0,            # Zero cross-corridor switch bleed!
        dwell_feedback=0.0048,
        transfer_penalty_min=2.2,   # Honest cross-platform transfer penalty for displaced riders
        terminal_recovery_buffer_min=6.0,
        recovery_boost=1.18,
    ),
    "cbtc_plus_deinterlined": RegimeConfig(
        name="cbtc_plus_deinterlined",
        label="CBTC + De-Interlined Together",
        cbtc=True,
        deinterlined=True,
        throat_capacity_tph=59.5,
        bleed_scale=0.0,
        dwell_feedback=0.0042,
        transfer_penalty_min=2.2,
        terminal_recovery_buffer_min=7.5,
        recovery_boost=1.35,
    ),
}

# Travel-time delay propagation lag (minutes) from DeKalb interlocking to each station
STATION_TRAVEL_MIN: Dict[str, float] = {
    "dekalb_av": 0.0,
    "bridge_bk": 3.0,
    "atlantic_barclays": 3.5,
    "jay_st_court": 4.0,
    "montague_tun": 6.5,
    "whitehall": 9.5,
    "grand_st_bd": 7.5,
    "canal_st_nqr": 9.5,
    "cortlandt": 11.5,
    "prospect_park": 9.0,
    "36th_st_bk": 11.0,
    "bway_lafayette": 12.0,
    "church_ave_bq": 13.5,
    "union_sq": 14.5,
    "newkirk_plaza": 17.5,
    "59th_st_bk": 17.0,
    "herald_sq": 19.0,
    "kings_hwy_b": 21.5,
    "bryant_park": 22.0,
    "times_sq": 22.5,
    "rockefeller": 24.5,
    "sheepshead_bay": 25.5,
    "57th_7th": 26.5,
    "59th_columbus": 27.5,
    "bay_ridge_95": 28.0,
    "brighton_beach": 29.0,
    "lex_59": 30.5,
    "lex_63": 31.0,
    "coney_island": 34.0,
    "72nd_2av": 35.0,
    "queensboro_plaza": 37.5,
    "125th_bd": 38.5,
    "96th_2av": 41.0,
    "145th_bd": 43.0,
    "astoria_ditmars": 46.5,
    "steinway_forest": 48.0,
}


def simulate_cascade(
    regime: RegimeConfig,
    jam_minutes: float = 15.0,
    jam_start_min: float = 0.0,
    utilization_override: Optional[float] = None,
    seed: int = 42,
    stochastic: bool = False,
    jam_corridor: str = "brighton",
    horizon_min: int = RUSH_WINDOW_MIN,
    return_station_snapshots: bool = False,
) -> Dict[str, object]:
    """Run a 10-second-resolution cascade simulation of the DeKalb network.

    Returns minute-by-minute arrays (length = horizon_min + 1, so 241 points for 4 hours).
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 6.0  # 10-second ticks
    total_steps = int(round(horizon_min / dt)) + 1

    # Baseline arrival rate per line (trains/min)
    base_tph = np.array([ln.trains_per_hour_peak for ln in LINES], dtype=np.float64)
    total_base_tph = float(base_tph.sum())

    if utilization_override is not None:
        # Scale arrival rate so rho = total_arrivals / throat_capacity matches requested value
        target_total_tph = utilization_override * regime.throat_capacity_tph
        arr_rate_base = (base_tph / total_base_tph) * (target_total_tph / 60.0)
        rho = float(utilization_override)
    else:
        arr_rate_base = base_tph / 60.0
        rho = total_base_tph / regime.throat_capacity_tph

    # Total throat service rate (trains/min) across the 5 lines
    cap_per_min = regime.throat_capacity_tph / 60.0
    # Split share of capacity per line proportional to scheduled volume
    line_cap = cap_per_min * (base_tph / total_base_tph)
    # Corridor assignment (0 = Brighton B/Q, 1 = 4th Ave D/N/R)
    corridor_idx = np.array([0 if ln.corridor == "brighton" else 1 for ln in LINES], dtype=np.int32)
    jammed_c = 0 if jam_corridor == "brighton" else 1

    # Cross-line bleed matrix M[i, j] = coupling from line j backlog onto line i capacity loss
    bleed_mat = np.zeros((NUM_LINES, NUM_LINES), dtype=np.float64)
    for i, li in enumerate(LINE_CODES):
        for j, lj in enumerate(LINE_CODES):
            if i == j:
                continue
            raw_b = CROSS_LINE_BLEED_MATRIX.get(lj, {}).get(li, 0.0)
            if corridor_idx[i] == corridor_idx[j]:
                # Same physical trunk (e.g., B/Q on Brighton or D/N on 4th Ave) shares track
                bleed_mat[i, j] = raw_b * (0.45 if regime.deinterlined else regime.bleed_scale)
            else:
                # Cross-corridor bleed: ZERO when switch is welded shut (de-interlined)!
                bleed_mat[i, j] = raw_b * regime.bleed_scale

    # State variables per line
    # backlog[i]: queued/delayed train-equivalents stacked behind signals at/entering DeKalb
    backlog = np.zeros(NUM_LINES, dtype=np.float64)
    # active_delayed[i]: delayed trains currently circulating across line i (incl. downstream ripple)
    active_delayed = np.zeros(NUM_LINES, dtype=np.float64)
    # delayed_history[minute, line] for terminal turnaround echo wave (~48-60 min round trip)
    delayed_hist = np.zeros((horizon_min + 1, NUM_LINES), dtype=np.float64)

    # Minute-level outputs (length horizon_min + 1)
    n_min = horizon_min + 1
    minutes = np.arange(n_min, dtype=np.int32)
    delayed_trains_by_line = np.zeros((n_min, NUM_LINES), dtype=np.float64)
    total_delayed_trains = np.zeros(n_min, dtype=np.float64)
    bridge_queue_trains = np.zeros(n_min, dtype=np.float64)
    otp_pct = np.zeros(n_min, dtype=np.float64)
    cum_commuter_hours = np.zeros(n_min, dtype=np.float64)

    # Stochastic jitter factors (1.0 in deterministic hero run)
    if stochastic:
        # Jittered minor door holds + demand surges
        demand_mult = float(np.clip(rng.normal(1.0, 0.045), 0.88, 1.12))
        jam_eff_min = float(np.clip(rng.normal(jam_minutes, 3.0), 7.0, 28.0))
        jam_start_eff = float(np.clip(rng.uniform(0.0, 12.0), 0.0, 15.0))
    else:
        demand_mult = 1.0
        jam_eff_min = float(jam_minutes)
        jam_start_eff = float(jam_start_min)

    arr_rate_line = arr_rate_base * demand_mult
    # Average rush-hour riders per train per line
    riders_per_train = np.array([TRAIN_CAP * ln.avg_load_factor for ln in LINES], dtype=np.float64)
    # Cumulative extra commuter-minutes from forced cross-platform transfers (de-interlined regimes)
    cum_transfer_hours = 0.0
    if regime.transfer_penalty_min > 0.0:
        displaced_share = np.array([ln.one_seat_displaced_share for ln in LINES], dtype=np.float64)
    else:
        displaced_share = np.zeros(NUM_LINES, dtype=np.float64)

    cum_delay_hours = 0.0
    # Effective express-bypass relief during recovery
    bypass_factor = 1.12 if regime.express_bypass else 1.0

    # Baseline circulating trains across the 5-line network (~90 active trains in AM rush)
    total_active_fleet = 92.0
    station_delay_matrix = (
        np.zeros((n_min, len(STATIONS)), dtype=np.float64)
        if return_station_snapshots
        else None
    )

    jam_end_eff = jam_start_eff + jam_eff_min
    is_jam_run = jam_eff_min > 0.01

    for step in range(total_steps):
        t_min = step * dt
        minute_idx = int(round(t_min))
        in_jam = is_jam_run and (jam_start_eff <= t_min < jam_end_eff)

        # Tiny random door-hold noise in stochastic ensemble
        door_noise = (
            rng.gamma(shape=1.2, scale=0.008, size=NUM_LINES)
            if (stochastic and rng.random() < 0.08)
            else 0.0
        )

        # 1. Terminal turnaround echo wave (late trains arrive at terminal 46-56 min later,
        #    eating into terminal buffer before spilling into return rush service)
        echo_in = np.zeros(NUM_LINES, dtype=np.float64)
        if t_min >= 46.0:
            lag_idx = max(0, int(round(t_min - 50.0)))
            past_delayed = delayed_hist[lag_idx]
            # Turnaround buffer absorbs small delays; large waves bounce back as a gentle secondary bump
            excess = np.maximum(0.0, past_delayed - (regime.terminal_recovery_buffer_min * 0.25))
            echo_in = np.minimum(arr_rate_line * 0.28, excess * 0.0028)

        # 2. Switch blockage during the jam window
        #    A jammed DeKalb crossover halts the jammed corridor completely (92% blocked)
        #    and bleeds into crossing lines when interlined.
        if in_jam:
            jam_block = np.where(corridor_idx == jammed_c, 0.92, 0.0)
            if not regime.deinterlined:
                # At-grade flat diamond locks intersecting bridge/tunnel lines during switch throw failure
                for i in range(NUM_LINES):
                    if corridor_idx[i] != jammed_c:
                        jam_block[i] = 0.62 if LINES[i].crossing == "bridge" else 0.34
        else:
            jam_block = np.zeros(NUM_LINES, dtype=np.float64)

        # 3. Positive-feedback dwell-time amplification + cross-line bleed
        #    As trains stack behind signals, headways gap and waiting passengers slow boarding.
        total_backlog = float(backlog.sum())
        # Slight rush-hour shoulder fade after 10:30 AM (t > 150 min) allows real-world recovery
        rush_taper = 1.0 if t_min < 130.0 else max(0.76, 1.0 - 0.0024 * (t_min - 130.0))
        arr_now = arr_rate_line * rush_taper

        # Coupled congestion pressure from intersecting lines
        bleed_pressure = bleed_mat @ backlog
        # Bounded physical dwell-time amplification (max ~35% effective slowdown at severe bunching)
        congestion_term = backlog + 0.65 * bleed_pressure
        dwell_slowdown = 1.0 / (1.0 + np.minimum(0.65, regime.dwell_feedback * congestion_term * 2.1))

        # Effective throat service capacity per line during this tick
        eff_cap = line_cap * (1.0 - jam_block) * dwell_slowdown * bypass_factor
        # When backlog is high post-jam, dispatchers squeeze a modest boost only if CBTC / de-interlined
        if (not in_jam) and total_backlog > 0.2:
            eff_cap = eff_cap * (1.0 + 0.08 * (regime.recovery_boost - 1.0))

        # Queue dynamics (fluid conservation with nonnegative backlog)
        inflow = arr_now + echo_in + door_noise
        # Add delayed arrival spike only if jam active or backlog present
        if not in_jam and total_backlog < 1e-4 and np.all(echo_in == 0):
            # In steady zero-jam operation, scheduled capacity >= arrival rate -> stable!
            served = np.minimum(arr_now, eff_cap)
            backlog = np.maximum(0.0, backlog + (inflow - served) * dt)
        else:
            desired_out = np.maximum(0.0, backlog / dt + inflow)
            served = np.minimum(desired_out, eff_cap)
            backlog = np.maximum(0.0, backlog + (inflow - served) * dt)

        # Ripple into active delayed trains circulating across the borough network
        ripple_in = (backlog * 0.22 + bleed_pressure * 0.16)
        active_decay = 0.036 * regime.recovery_boost * (1.15 if t_min > 150.0 else 1.0)
        active_delayed = np.maximum(
            0.0,
            active_delayed + (ripple_in - active_decay * active_delayed) * dt,
        )
        # Keep active delayed bounded to realistic line fleets
        fleet_caps = np.array([18.0, 22.0, 18.0, 19.0, 15.0], dtype=np.float64)
        active_delayed = np.minimum(active_delayed, fleet_caps)

        # Accumulate commuter-hours lost (delay + honest transfer penalty for de-interlined riders)
        tick_delay_hours = float(np.dot(active_delayed, riders_per_train)) * (dt / 60.0) * 0.62
        cum_delay_hours += tick_delay_hours

        if regime.transfer_penalty_min > 0.0:
            tick_displaced_riders = float(np.dot(arr_now * dt, riders_per_train * displaced_share))
            cum_transfer_hours += tick_displaced_riders * (regime.transfer_penalty_min / 60.0)

        # Record minute snapshots
        if abs(t_min - minute_idx) < 1e-6 and minute_idx < n_min:
            delayed_hist[minute_idx] = backlog + 0.35 * active_delayed
            delayed_trains_by_line[minute_idx] = active_delayed
            tot_del = float(active_delayed.sum())
            total_delayed_trains[minute_idx] = tot_del
            # Manhattan Bridge queue = delayed trains stacked on B/D/N/Q approaches
            bridge_queue_trains[minute_idx] = float(
                backlog[0] + backlog[1] + backlog[2] + backlog[3]
            )
            otp_pct[minute_idx] = max(12.0, 100.0 * (1.0 - min(0.88, tot_del / total_active_fleet)))
            cum_commuter_hours[minute_idx] = cum_delay_hours

            if station_delay_matrix is not None:
                for si, st in enumerate(STATIONS):
                    lag = STATION_TRAVEL_MIN.get(st.id, 15.0)
                    # Pull delayed intensity on lines serving this station at t - lag
                    t_src = minute_idx - int(round(lag * 0.65))
                    if t_src < 0:
                        val = 0.0
                    else:
                        line_vals = [
                            delayed_trains_by_line[t_src, LINE_CODES.index(lc)]
                            for lc in st.lines
                        ]
                        avg_lv = float(np.mean(line_vals)) if line_vals else 0.0
                        # Normalize 0..1 intensity scaled by station demand weight
                        dist_decay = math.exp(-lag / 72.0)
                        val = min(1.0, (avg_lv / 11.5) * dist_decay * (0.7 + 0.3 * st.rider_weight))
                    station_delay_matrix[minute_idx, si] = val

    # Compute recovery time: last minute (after jam_end) where active delayed >= 2.5 trains
    # (or OTP below 97.3%). If baseline zero-jam, recovery = 0.
    recovery_min = 0
    if is_jam_run:
        peak_del = float(total_delayed_trains.max())
        threshold = max(2.2, 0.05 * total_active_fleet * 0.65)  # ~3.0 delayed trains across 5 lines
        after_jam = np.where((minutes >= int(math.ceil(jam_end_eff))) & (total_delayed_trains >= threshold))[0]
        if len(after_jam) > 0:
            recovery_min = int(after_jam[-1] - int(math.ceil(jam_start_eff)))
        else:
            recovery_min = int(math.ceil(jam_eff_min))
    else:
        peak_del = float(total_delayed_trains.max())

    # Borough-level average delay intensity & peak spillover
    queens_idx = [i for i, s in enumerate(STATIONS) if s.borough == "Queens"]
    manhattan_idx = [i for i, s in enumerate(STATIONS) if s.borough == "Manhattan"]
    brooklyn_idx = [i for i, s in enumerate(STATIONS) if s.borough == "Brooklyn"]

    # Peak trains delayed on the NON-jammed corridor (proof of cross-corridor contagion)
    non_jam_lines = [i for i in range(NUM_LINES) if corridor_idx[i] != jammed_c]
    jam_lines = [i for i in range(NUM_LINES) if corridor_idx[i] == jammed_c]
    peak_non_jam_delayed = float(delayed_trains_by_line[:, non_jam_lines].sum(axis=1).max())
    peak_jam_delayed = float(delayed_trains_by_line[:, jam_lines].sum(axis=1).max())

    # Peak minute
    peak_minute = int(np.argmax(total_delayed_trains))
    min_otp = float(otp_pct.min())

    # Net commuter-hours = delay hours + honest transfer penalty hours
    net_commuter_hours = cum_delay_hours + cum_transfer_hours

    result: Dict[str, object] = {
        "regime": regime.name,
        "label": regime.label,
        "utilization_rho": round(rho, 4),
        "jam_minutes": round(jam_eff_min, 2),
        "jam_start_min": round(jam_start_eff, 2),
        "recovery_minutes": int(recovery_min),
        "recovery_hours": round(recovery_min / 60.0, 2),
        "peak_delayed_trains": round(peak_del, 2),
        "peak_minute": peak_minute,
        "peak_bridge_queue_trains": round(float(bridge_queue_trains.max()), 2),
        "peak_jam_corridor_delayed": round(peak_jam_delayed, 2),
        "peak_non_jam_corridor_delayed": round(peak_non_jam_delayed, 2),
        "min_otp_pct": round(min_otp, 2),
        "final_otp_pct": round(float(otp_pct[-1]), 2),
        "delay_commuter_hours": round(cum_delay_hours, 1),
        "transfer_penalty_hours": round(cum_transfer_hours, 1),
        "net_commuter_hours": round(net_commuter_hours, 1),
        "total_delayed_at_120m": round(float(total_delayed_trains[min(120, n_min - 1)]), 2),
        "total_delayed_at_180m": round(float(total_delayed_trains[min(180, n_min - 1)]), 2),
        "total_delayed_at_240m": round(float(total_delayed_trains[min(240, n_min - 1)]), 2),
        "peak_by_line": {
            LINE_CODES[i]: round(float(delayed_trains_by_line[:, i].max()), 2)
            for i in range(NUM_LINES)
        },
        "curves": {
            "minutes": minutes.tolist(),
            "total_delayed_trains": [round(float(x), 3) for x in total_delayed_trains],
            "bridge_queue_trains": [round(float(x), 3) for x in bridge_queue_trains],
            "otp_pct": [round(float(x), 2) for x in otp_pct],
            "cum_commuter_hours": [round(float(x), 1) for x in cum_commuter_hours],
            "by_line": {
                LINE_CODES[i]: [round(float(x), 3) for x in delayed_trains_by_line[:, i]]
                for i in range(NUM_LINES)
            },
        },
    }

    if station_delay_matrix is not None:
        # Compute peak station intensity + borough peaks
        st_peaks = {
            STATIONS[i].id: round(float(station_delay_matrix[:, i].max()), 3)
            for i in range(len(STATIONS))
        }
        # Downsampled time snapshots every 2 minutes (121 frames >= 120) for smooth Remotion NYC map
        snap_indices = list(range(0, n_min, 2))
        if snap_indices[-1] != n_min - 1:
            snap_indices.append(n_min - 1)
        result["station_peaks"] = st_peaks
        result["borough_peaks"] = {
            "Brooklyn": round(float(station_delay_matrix[:, brooklyn_idx].max()), 3),
            "Manhattan": round(float(station_delay_matrix[:, manhattan_idx].max()), 3),
            "Queens": round(float(station_delay_matrix[:, queens_idx].max()), 3),
        }
        result["station_snapshots"] = {
            "minutes": [int(m) for m in snap_indices],
            "values": {
                STATIONS[i].id: [round(float(station_delay_matrix[m, i]), 3) for m in snap_indices]
                for i in range(len(STATIONS))
            },
        }

    return result
