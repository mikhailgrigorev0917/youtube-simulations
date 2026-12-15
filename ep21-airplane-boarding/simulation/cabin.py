"""Core discrete-time cellular-automaton cabin simulator for A320 / B737-800.

Empirical calibration sources:
- Cabin geometry: Airbus A320 / Boeing 737-800 (30 rows x 6 seats A-F = 180 seats).
- Walking speed: ~0.8 m/s across ~0.8 m seat pitch = 1.0 row/sec (Schultz 2018, Aerospace).
- Luggage stowage time: Weibull(shape=1.7, scale=16.0 s) for carry-on roller bags
  (Schultz 2018, Aerospace; mean ~14.3 s, clipped to [4, 45] s).
- Seat interference (shuffle) delays: 2 s unblocked, 10 s for 1 seated blocker,
  20 s for 2 seated blockers (Schultz 2018; Ferrari & Nagel 2005).
- Overhead bin capacity: 2 roller bags per 3-seat half-row bin (120 bags cabin-wide),
  with +12 s bin-search penalty on local overflow and +20 s on cabin-wide overflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple


# Seat indices on each side of the aisle:
# Left side (0):  A=Window (0), B=Middle (1), C=Aisle (2)
# Right side (1): F=Window (0), E=Middle (1), D=Aisle (2)
SEAT_LETTERS = ("A", "B", "C", "D", "E", "F")
SEAT_TO_SIDE_DEPTH: Dict[str, Tuple[int, int]] = {
    "A": (0, 0),  # Left, Window
    "B": (0, 1),  # Left, Middle
    "C": (0, 2),  # Left, Aisle
    "F": (1, 0),  # Right, Window
    "E": (1, 1),  # Right, Middle
    "D": (1, 2),  # Right, Aisle
}


@dataclass(frozen=True)
class CabinConfig:
    """Calibrated physical parameters for a 180-seat narrow-body aircraft."""

    num_rows: int = 30
    seats_per_row: int = 6
    door_headway_sec: int = 2          # Gate scan rate (~30 pax/min = 1 pax / 2s)
    carry_on_fraction: float = 0.70    # 70% of pax stow an overhead roller bag
    weibull_shape: float = 1.7         # Schultz (2018) Aerospace
    weibull_scale_sec: float = 16.0    # Schultz (2018) Aerospace
    min_stow_sec: int = 4
    max_stow_sec: int = 45
    personal_item_sec: int = 2         # Under-seat personal item only
    bin_capacity_per_side: int = 2     # 2 roller bags per 3-seat bin (120 cabin-wide)
    local_overflow_penalty_sec: int = 12
    global_overflow_penalty_sec: int = 20
    seat_entry_base_sec: int = 2       # Stepping into an unblocked seat
    shuffle_1_pax_sec: int = 10        # 1 seated pax must stand up & re-sit
    shuffle_2_pax_sec: int = 20        # 2 seated pax must stand up & re-sit
    max_ticks: int = 4000              # Hard safety cap against infinite loops


@dataclass
class Passenger:
    """A single passenger agent."""

    pax_id: int
    row: int          # 1..30 (1 = front, 30 = rear)
    seat: str         # 'A'..'F'
    side: int         # 0 = Left (A,B,C), 1 = Right (D,E,F)
    depth: int        # 0 = Window, 1 = Middle, 2 = Aisle
    has_carry_on: bool
    stow_sec: int     # Pre-sampled base stowage duration (excluding overflow penalty)
    group_id: int = -1


@dataclass
class SimulationResult:
    """Outcome and telemetry of a single deterministic boarding run."""

    total_time_sec: int
    total_seated: int
    seat_shuffles: int
    bin_overflows: int
    aisle_block_pct: float
    parallel_stowers_mean: float
    seated_curve: List[int]           # Seated count at each tick t=0..total_time_sec
    aisle_jam_curve: List[int]        # Blocked-walking pax count at each tick
    active_stowers_curve: List[int]   # Pax stowing/shuffling at each tick
    snapshots: Optional[List[Dict]] = None


def generate_passengers(config: CabinConfig, rng: random.Random) -> List[Passenger]:
    """Generate all 180 passengers with calibrated luggage attributes."""
    passengers: List[Passenger] = []
    pax_id = 0
    for row in range(1, config.num_rows + 1):
        for seat in SEAT_LETTERS:
            side, depth = SEAT_TO_SIDE_DEPTH[seat]
            has_bag = rng.random() < config.carry_on_fraction
            if has_bag:
                # Weibull(shape=alpha, scale=beta): beta * (-ln(1 - U))^(1/alpha)
                u = min(max(rng.random(), 1e-9), 1.0 - 1e-9)
                raw = config.weibull_scale_sec * ((-math.log(1.0 - u)) ** (1.0 / config.weibull_shape))
                stow_sec = int(round(min(max(raw, config.min_stow_sec), config.max_stow_sec)))
            else:
                stow_sec = config.personal_item_sec
            passengers.append(
                Passenger(
                    pax_id=pax_id,
                    row=row,
                    seat=seat,
                    side=side,
                    depth=depth,
                    has_carry_on=has_bag,
                    stow_sec=stow_sec,
                )
            )
            pax_id += 1
    return passengers


def simulate_boarding(
    ordered_passengers: List[Passenger],
    config: CabinConfig,
    record_snapshots: bool = False,
    snapshot_interval: int = 4,
) -> SimulationResult:
    """Run one deterministic cellular-automaton boarding simulation.

    States for each passenger:
      0 = queued at boarding gate (outside aircraft)
      1 = walking in aisle (aisle[pos] = pax_idx, pos in 1..num_rows)
      2 = stowing bag / seat-shuffle in aisle at target row (blocking aisle cell)
      3 = seated in assigned seat
    """
    n_pax = len(ordered_passengers)
    num_rows = config.num_rows

    # Aisle cells: index 1..num_rows (index 0 unused). Stores index into ordered_passengers or -1.
    aisle = [-1] * (num_rows + 1)

    # Seated occupancy: seated[row][side][depth] -> bool
    # depth: 0=Window, 1=Middle, 2=Aisle
    seated_grid = [[[False, False, False], [False, False, False]] for _ in range(num_rows + 1)]

    # Overhead bin occupancy: bins[row][side] -> count of roller bags stored
    bins = [[0, 0] for _ in range(num_rows + 1)]
    total_bin_cap = num_rows * 2 * config.bin_capacity_per_side
    total_bags_stored = 0

    # Per-passenger dynamic arrays (indexed by queue order 0..n_pax-1)
    state = [0] * n_pax        # 0=queue, 1=walking, 2=stowing/shuffling, 3=seated
    pos = [0] * n_pax          # Current aisle row (1..num_rows)
    wait_rem = [0] * n_pax     # Remaining seconds to stow/shuffle
    blocked_now = [False] * n_pax

    next_queue_idx = 0
    next_door_tick = 0
    seated_count = 0
    seat_shuffles = 0
    bin_overflows = 0

    total_walking_pax_ticks = 0
    total_blocked_pax_ticks = 0
    total_active_stower_ticks = 0
    active_ticks = 0

    seated_curve: List[int] = [0]
    aisle_jam_curve: List[int] = [0]
    active_stowers_curve: List[int] = [0]
    snapshots: Optional[List[Dict]] = [] if record_snapshots else None

    def capture_snapshot(t: int) -> Dict:
        agents = []
        for idx in range(n_pax):
            st = state[idx]
            if st == 0:
                continue  # Still outside door
            p = ordered_passengers[idx]
            # Compact state code: 'W'=walking, 'B'=blocked, 'S'=stowing/shuffling, 'D'=seated(done)
            if st == 1:
                code = "B" if blocked_now[idx] else "W"
                agents.append([p.pax_id, pos[idx], p.row, p.seat, code])
            elif st == 2:
                agents.append([p.pax_id, pos[idx], p.row, p.seat, "S"])
            else:
                agents.append([p.pax_id, p.row, p.row, p.seat, "D"])
        return {
            "t": t,
            "seated": seated_count,
            "queued": n_pax - next_queue_idx,
            "agents": agents,
        }

    if record_snapshots and snapshots is not None:
        snapshots.append(capture_snapshot(0))

    t = 0
    while seated_count < n_pax and t < config.max_ticks:
        t += 1
        active_ticks += 1

        # Reset per-tick blocked flag
        for r in range(1, num_rows + 1):
            idx = aisle[r]
            if idx != -1:
                blocked_now[idx] = False

        # Step 1: Process aisle from rear (row 30) to front (row 1) so movement
        # propagates cleanly without double-stepping in a single tick.
        tick_blocked = 0
        tick_stowers = 0

        for r in range(num_rows, 0, -1):
            idx = aisle[r]
            if idx == -1:
                continue

            p = ordered_passengers[idx]
            st = state[idx]

            if st == 2:
                # Currently stowing bag / shuffling into seat
                tick_stowers += 1
                wait_rem[idx] -= 1
                if wait_rem[idx] <= 0:
                    # Finish seating and free aisle cell
                    state[idx] = 3
                    aisle[r] = -1
                    seated_grid[p.row][p.side][p.depth] = True
                    seated_count += 1
            elif st == 1:
                # Walking down the aisle
                if r == p.row:
                    # Arrived at target row -> compute stowage + bin overflow + seat shuffle
                    delay = p.stow_sec

                    if p.has_carry_on:
                        if bins[r][p.side] < config.bin_capacity_per_side:
                            bins[r][p.side] += 1
                            total_bags_stored += 1
                        else:
                            # Local bin full -> search nearby bins (+/- 3 rows)
                            bin_overflows += 1
                            placed_nearby = False
                            for delta in range(0, 4):
                                for cand_r in (r - delta, r + delta):
                                    if 1 <= cand_r <= num_rows:
                                        for cand_s in (p.side, 1 - p.side):
                                            if bins[cand_r][cand_s] < config.bin_capacity_per_side:
                                                bins[cand_r][cand_s] += 1
                                                total_bags_stored += 1
                                                placed_nearby = True
                                                break
                                    if placed_nearby:
                                        break
                                if placed_nearby:
                                    break
                            if placed_nearby:
                                delay += config.local_overflow_penalty_sec
                            else:
                                # Cabin-wide or local neighborhood full -> gate-check / distant swim
                                if total_bags_stored < total_bin_cap:
                                    # Place in any remaining open bin
                                    for cand_r in range(1, num_rows + 1):
                                        for cand_s in (0, 1):
                                            if bins[cand_r][cand_s] < config.bin_capacity_per_side:
                                                bins[cand_r][cand_s] += 1
                                                total_bags_stored += 1
                                                break
                                        else:
                                            continue
                                        break
                                delay += config.global_overflow_penalty_sec

                    # Check seat interference on passenger's side
                    # depth 0 (Window) blocked by depth 1 (Middle) and depth 2 (Aisle)
                    # depth 1 (Middle) blocked by depth 2 (Aisle)
                    # depth 2 (Aisle) never blocked
                    blockers = 0
                    row_side = seated_grid[p.row][p.side]
                    if p.depth == 0:
                        if row_side[1]:
                            blockers += 1
                        if row_side[2]:
                            blockers += 1
                    elif p.depth == 1:
                        if row_side[2]:
                            blockers += 1

                    if blockers == 0:
                        delay += config.seat_entry_base_sec
                    elif blockers == 1:
                        delay += config.shuffle_1_pax_sec
                        seat_shuffles += 1
                    else:
                        delay += config.shuffle_2_pax_sec
                        seat_shuffles += 1

                    state[idx] = 2
                    wait_rem[idx] = max(1, delay)
                    tick_stowers += 1
                else:
                    # Target row is further back -> try advancing to r + 1
                    total_walking_pax_ticks += 1
                    if aisle[r + 1] == -1:
                        aisle[r + 1] = idx
                        aisle[r] = -1
                        pos[idx] = r + 1
                    else:
                        blocked_now[idx] = True
                        total_blocked_pax_ticks += 1
                        tick_blocked += 1

        # Step 2: Admit next passenger from gate queue into row 1 if headway met and cell 1 empty
        if next_queue_idx < n_pax and t >= next_door_tick and aisle[1] == -1:
            aisle[1] = next_queue_idx
            state[next_queue_idx] = 1
            pos[next_queue_idx] = 1
            next_queue_idx += 1
            next_door_tick = t + config.door_headway_sec

        total_active_stower_ticks += tick_stowers
        seated_curve.append(seated_count)
        aisle_jam_curve.append(tick_blocked)
        active_stowers_curve.append(tick_stowers)

        if record_snapshots and snapshots is not None and (t % snapshot_interval == 0 or seated_count == n_pax):
            snapshots.append(capture_snapshot(t))

    aisle_block_pct = (
        100.0 * total_blocked_pax_ticks / total_walking_pax_ticks
        if total_walking_pax_ticks > 0
        else 0.0
    )
    parallel_stowers_mean = (
        total_active_stower_ticks / active_ticks if active_ticks > 0 else 0.0
    )

    return SimulationResult(
        total_time_sec=t,
        total_seated=seated_count,
        seat_shuffles=seat_shuffles,
        bin_overflows=bin_overflows,
        aisle_block_pct=aisle_block_pct,
        parallel_stowers_mean=parallel_stowers_mean,
        seated_curve=seated_curve,
        aisle_jam_curve=aisle_jam_curve,
        active_stowers_curve=active_stowers_curve,
        snapshots=snapshots,
    )
