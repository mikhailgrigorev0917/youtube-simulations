"""Discrete-event simulation engine for Ep22: Supermarket Checkout Lines.

Models a 6-lane supermarket checkout bank with paired shopper arrivals
(Common Random Numbers) calibrated to empirical retail parameters:
  - Bimodal retail basket distribution (quick-trip vs full weekly cart)
  - Trained human cashier scan speed (~24 items/min = 2.5 s/item + 30s overhead)
  - Consumer self-checkout scan speed (~12 items/min = 5.0 s/item + 25s overhead)
  - ECR Retail Loss Group empirical SCO intervention rate (18% baseline, 0-30% sweep)
    handled by 1 shared human attendant (~30s mean resolution time)

All policies are evaluated apples-to-apples on identical arrival streams.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Empirical Retail Parameters (Single Source of Truth)
# ---------------------------------------------------------------------------

HUMAN_SEC_PER_ITEM: float = 2.5       # 24 items/min trained cashier
HUMAN_OVERHEAD_MEAN: float = 30.0     # s (payment, bagging, greeting)
HUMAN_OVERHEAD_SHAPE: float = 6.25    # Gamma shape -> SD = 30 / sqrt(6.25) = 12.0s

SCO_SEC_PER_ITEM: float = 5.0         # 12 items/min consumer scan speed
SCO_OVERHEAD_MEAN: float = 25.0       # s (card tap, bagging)
SCO_OVERHEAD_SHAPE: float = 6.25      # Gamma shape -> SD = 10.0s

SCO_INTERVENTION_RATE_DEFAULT: float = 0.18   # ECR Retail Loss Group (~15-20%)
SCO_RESOLUTION_MEAN: float = 30.0             # s mean attendant walk + resolve
SCO_RESOLUTION_SHAPE: float = 3.0             # Gamma shape -> SD = 17.32s

QUICK_TRIP_PROB: float = 0.55         # 55% quick-trip, 45% weekly cart


@dataclass(frozen=True)
class Shopper:
    """Immutable pre-generated shopper for paired apples-to-apples simulation."""
    shopper_id: int
    arrival_time: float
    is_measured: bool
    items: int
    human_scan_time: float
    human_overhead: float
    human_service_time: float
    sco_base_service_time: float
    u_intervention: float
    intervention_frac: float
    intervention_duration: float
    tie_break: int


@dataclass
class ShopperOutcome:
    """Observed checkout metrics for a single shopper under one policy."""
    shopper_id: int
    arrival_time: float
    is_measured: bool
    items: int
    wait_time: float          # queue wait before starting service (s)
    service_time: float       # total time at register/kiosk incl. lockups (s)
    total_time: float         # wait_time + service_time (s)
    lane_id: int
    jockeyed: bool = False
    intervention_triggered: bool = False
    attendant_wait: float = 0.0
    # Neighbor-lane illusion fields (populated for multi-lane policies)
    had_neighbor: bool = False
    neighbor_was_faster: bool = False
    neighbor_tied_headcount: bool = False
    neighbor_tied_was_faster: bool = False
    any_other_lane_faster: bool = False
    # Inspection paradox field
    in_service_items_ahead: Optional[int] = None


def theoretical_mean_human_service(n_samples: int = 200_000, seed: int = 12345) -> float:
    """Compute high-precision empirical mean human service time for the basket model."""
    rng = np.random.default_rng(seed)
    is_quick = rng.random(n_samples) < QUICK_TRIP_PROB
    items = np.where(
        is_quick,
        np.clip(np.rint(rng.gamma(3.5, 2.0, n_samples)).astype(int), 1, 14),
        np.clip(np.rint(rng.gamma(4.5, 7.5, n_samples)).astype(int), 15, 85),
    )
    overhead = rng.gamma(HUMAN_OVERHEAD_SHAPE, HUMAN_OVERHEAD_MEAN / HUMAN_OVERHEAD_SHAPE, n_samples)
    return float(np.mean(items * HUMAN_SEC_PER_ITEM + overhead))


MEAN_HUMAN_SERVICE_SEC: float = theoretical_mean_human_service()


def generate_day_shoppers(
    rng: np.random.Generator,
    arrival_rate_per_sec: float,
    warmup_sec: float = 900.0,
    measure_sec: float = 3600.0,
    rate_multiplier_fn=None,
) -> List[Shopper]:
    """Generate a deterministic stream of shoppers for one rush-hour session.

    If `rate_multiplier_fn` is provided, generates a non-homogeneous Poisson
    process via thinning with peak rate = arrival_rate_per_sec * max_mult.
    """
    total_sec = warmup_sec + measure_sec
    if rate_multiplier_fn is None:
        # Homogeneous Poisson process
        arrivals: List[float] = []
        t = 0.0
        while True:
            t += float(rng.exponential(1.0 / arrival_rate_per_sec))
            if t >= total_sec:
                break
            arrivals.append(t)
    else:
        # Non-homogeneous Poisson via Lewis-Shedler thinning
        max_mult = 1.5
        peak_rate = arrival_rate_per_sec * max_mult
        arrivals = []
        t = 0.0
        while True:
            t += float(rng.exponential(1.0 / peak_rate))
            if t >= total_sec:
                break
            mult = float(rate_multiplier_fn(t))
            if rng.random() < (mult / max_mult):
                arrivals.append(t)

    n = len(arrivals)
    if n == 0:
        return []

    is_quick = rng.random(n) < QUICK_TRIP_PROB
    items_arr = np.where(
        is_quick,
        np.clip(np.rint(rng.gamma(3.5, 2.0, n)).astype(int), 1, 14),
        np.clip(np.rint(rng.gamma(4.5, 7.5, n)).astype(int), 15, 85),
    )
    human_overhead = rng.gamma(
        HUMAN_OVERHEAD_SHAPE, HUMAN_OVERHEAD_MEAN / HUMAN_OVERHEAD_SHAPE, n
    )
    sco_overhead = rng.gamma(
        SCO_OVERHEAD_SHAPE, SCO_OVERHEAD_MEAN / SCO_OVERHEAD_SHAPE, n
    )
    u_int = rng.random(n)
    int_frac = rng.uniform(0.25, 0.85, n)
    int_dur = rng.gamma(
        SCO_RESOLUTION_SHAPE, SCO_RESOLUTION_MEAN / SCO_RESOLUTION_SHAPE, n
    )
    tie_breaks = rng.integers(0, 10_000, size=n)

    shoppers: List[Shopper] = []
    for i in range(n):
        it = int(items_arr[i])
        h_scan = it * HUMAN_SEC_PER_ITEM
        h_over = float(human_overhead[i])
        h_tot = h_scan + h_over
        sco_base = it * SCO_SEC_PER_ITEM + float(sco_overhead[i])
        arr_t = arrivals[i]
        shoppers.append(
            Shopper(
                shopper_id=i,
                arrival_time=arr_t,
                is_measured=(warmup_sec <= arr_t < total_sec),
                items=it,
                human_scan_time=h_scan,
                human_overhead=h_over,
                human_service_time=h_tot,
                sco_base_service_time=sco_base,
                u_intervention=float(u_int[i]),
                intervention_frac=float(int_frac[i]),
                intervention_duration=float(int_dur[i]),
                tie_break=int(tie_breaks[i]),
            )
        )
    return shoppers


def generate_crn_base_stream(
    rng: np.random.Generator,
    n_shoppers: int,
) -> Tuple[np.ndarray, List[Shopper]]:
    """Generate unit-rate exponential inter-arrivals + shopper attributes for CRN sweeps.

    Scaling `unit_arrivals / rate` produces silky-smooth monotone sweep curves.
    """
    unit_inter = rng.exponential(1.0, size=n_shoppers)
    unit_arrivals = np.cumsum(unit_inter)

    is_quick = rng.random(n_shoppers) < QUICK_TRIP_PROB
    items_arr = np.where(
        is_quick,
        np.clip(np.rint(rng.gamma(3.5, 2.0, n_shoppers)).astype(int), 1, 14),
        np.clip(np.rint(rng.gamma(4.5, 7.5, n_shoppers)).astype(int), 15, 85),
    )
    human_overhead = rng.gamma(
        HUMAN_OVERHEAD_SHAPE, HUMAN_OVERHEAD_MEAN / HUMAN_OVERHEAD_SHAPE, n_shoppers
    )
    sco_overhead = rng.gamma(
        SCO_OVERHEAD_SHAPE, SCO_OVERHEAD_MEAN / SCO_OVERHEAD_SHAPE, n_shoppers
    )
    u_int = rng.random(n_shoppers)
    int_frac = rng.uniform(0.25, 0.85, n_shoppers)
    int_dur = rng.gamma(
        SCO_RESOLUTION_SHAPE, SCO_RESOLUTION_MEAN / SCO_RESOLUTION_SHAPE, n_shoppers
    )
    tie_breaks = rng.integers(0, 10_000, size=n_shoppers)

    template_shoppers: List[Shopper] = []
    for i in range(n_shoppers):
        it = int(items_arr[i])
        h_scan = it * HUMAN_SEC_PER_ITEM
        h_over = float(human_overhead[i])
        template_shoppers.append(
            Shopper(
                shopper_id=i,
                arrival_time=0.0,
                is_measured=False,
                items=it,
                human_scan_time=h_scan,
                human_overhead=h_over,
                human_service_time=h_scan + h_over,
                sco_base_service_time=it * SCO_SEC_PER_ITEM + float(sco_overhead[i]),
                u_intervention=float(u_int[i]),
                intervention_frac=float(int_frac[i]),
                intervention_duration=float(int_dur[i]),
                tie_break=int(tie_breaks[i]),
            )
        )
    return unit_arrivals, template_shoppers


def instantiate_crn_stream(
    unit_arrivals: np.ndarray,
    template_shoppers: List[Shopper],
    arrival_rate_per_sec: float,
    warmup_frac: float = 0.20,
) -> List[Shopper]:
    """Scale a CRN base stream to a target arrival rate."""
    n = len(template_shoppers)
    warmup_idx = int(n * warmup_frac)
    inv_rate = 1.0 / arrival_rate_per_sec
    result: List[Shopper] = []
    for i, s in enumerate(template_shoppers):
        result.append(
            Shopper(
                shopper_id=s.shopper_id,
                arrival_time=float(unit_arrivals[i] * inv_rate),
                is_measured=(i >= warmup_idx),
                items=s.items,
                human_scan_time=s.human_scan_time,
                human_overhead=s.human_overhead,
                human_service_time=s.human_service_time,
                sco_base_service_time=s.sco_base_service_time,
                u_intervention=s.u_intervention,
                intervention_frac=s.intervention_frac,
                intervention_duration=s.intervention_duration,
                tie_break=s.tie_break,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Policy 1 & 2 & 5: Independent Multi-Lane Policies
#   - multi_shortest_people
#   - multi_fewest_items
#   - express_lane_10
# ---------------------------------------------------------------------------

def simulate_independent_lanes(
    shoppers: List[Shopper],
    n_lanes: int = 6,
    mode: str = "shortest_people",
    express_limit: int = 10,
    sample_times: Optional[np.ndarray] = None,
) -> Tuple[List[ShopperOutcome], Optional[np.ndarray]]:
    """Simulate independent FIFO lanes (shortest_people, fewest_items, express_10).

    Because each independent lane is strictly FIFO with no jockeying, each lane's
    exact completion time (lane_free_time) and active queue are tracked in O(n_lanes)
    per arrival.
    """
    # Per-lane list of (start_time, finish_time, shopper) for people currently in lane
    # (index 0 is in service if finish_time > t, rest are waiting)
    lanes: List[List[Tuple[float, float, Shopper]]] = [[] for _ in range(n_lanes)]
    lane_free_time = [0.0] * n_lanes

    outcomes: List[ShopperOutcome] = []
    queue_samples = np.zeros(len(sample_times), dtype=float) if sample_times is not None else None
    sample_idx = 0
    n_samples = len(sample_times) if sample_times is not None else 0

    def prune_lanes(t: float) -> None:
        for j in range(n_lanes):
            q = lanes[j]
            while q and q[0][1] <= t:
                q.pop(0)

    def record_samples_up_to(t: float) -> None:
        nonlocal sample_idx
        if sample_times is None:
            return
        while sample_idx < n_samples and sample_times[sample_idx] <= t:
            st = float(sample_times[sample_idx])
            prune_lanes(st)
            total_waiting = sum(max(0, len(lanes[j]) - 1) for j in range(n_lanes))
            queue_samples[sample_idx] = total_waiting
            sample_idx += 1

    for s in shoppers:
        t = s.arrival_time
        record_samples_up_to(t)
        prune_lanes(t)

        # Eligible lanes
        if mode == "express_10":
            if s.items <= express_limit:
                eligible = list(range(n_lanes))
            else:
                eligible = list(range(1, n_lanes))
        else:
            eligible = list(range(n_lanes))

        # Score each eligible lane
        best_lane = eligible[0]
        best_key = None
        for j in eligible:
            people_cnt = len(lanes[j])
            if mode == "fewest_items":
                vis_items = 0.0
                if people_cnt > 0:
                    st0, fin0, s0 = lanes[j][0]
                    # Remaining visible items on belt for shopper currently in service
                    elapsed = max(0.0, t - st0)
                    rem_scan = max(0.0, s0.human_scan_time - elapsed)
                    vis_items += rem_scan / HUMAN_SEC_PER_ITEM
                    for _, _, sq in lanes[j][1:]:
                        vis_items += sq.items
                key = (round(vis_items, 4), people_cnt, (s.tie_break + j) % n_lanes)
            elif mode == "express_10" and s.items <= express_limit:
                # Prefer lane 0 (express) on headcount ties
                key = (people_cnt, 0 if j == 0 else 1, (s.tie_break + j) % n_lanes)
            else:
                key = (people_cnt, (s.tie_break + j) % n_lanes)

            if best_key is None or key < best_key:
                best_key = key
                best_lane = j

        # Counterfactual waits for Neighbor-Lane Illusion (exact FIFO!)
        my_wait = max(0.0, lane_free_time[best_lane] - t)
        my_headcount_before = len(lanes[best_lane])
        in_service_items = lanes[best_lane][0][2].items if lanes[best_lane] else None

        neighbors = []
        if best_lane > 0:
            neighbors.append(best_lane - 1)
        if best_lane < n_lanes - 1:
            neighbors.append(best_lane + 1)

        had_neighbor = False
        neighbor_was_faster = False
        neighbor_tied_headcount = False
        neighbor_tied_was_faster = False
        any_other_lane_faster = False

        if my_wait > 1e-9:
            # Check adjacent lanes
            for nb in neighbors:
                nb_wait = max(0.0, lane_free_time[nb] - t)
                had_neighbor = True
                if nb_wait < my_wait - 1e-9:
                    neighbor_was_faster = True
                if len(lanes[nb]) == my_headcount_before:
                    neighbor_tied_headcount = True
                    if nb_wait < my_wait - 1e-9:
                        neighbor_tied_was_faster = True
            # Check all other lanes
            for j in eligible:
                if j != best_lane:
                    if max(0.0, lane_free_time[j] - t) < my_wait - 1e-9:
                        any_other_lane_faster = True
                        break

        start_t = max(t, lane_free_time[best_lane])
        finish_t = start_t + s.human_service_time
        lane_free_time[best_lane] = finish_t
        lanes[best_lane].append((start_t, finish_t, s))

        outcomes.append(
            ShopperOutcome(
                shopper_id=s.shopper_id,
                arrival_time=t,
                is_measured=s.is_measured,
                items=s.items,
                wait_time=start_t - t,
                service_time=s.human_service_time,
                total_time=finish_t - t,
                lane_id=best_lane,
                had_neighbor=had_neighbor,
                neighbor_was_faster=neighbor_was_faster,
                neighbor_tied_headcount=neighbor_tied_headcount,
                neighbor_tied_was_faster=neighbor_tied_was_faster,
                any_other_lane_faster=any_other_lane_faster,
                in_service_items_ahead=in_service_items,
            )
        )

    if sample_times is not None:
        record_samples_up_to(float(sample_times[-1]) + 1.0)

    return outcomes, queue_samples


# ---------------------------------------------------------------------------
# Policy 3: Multi-Lane with Adjacent Jockeying
# ---------------------------------------------------------------------------

def simulate_jockeying(
    shoppers: List[Shopper],
    n_lanes: int = 6,
    sample_times: Optional[np.ndarray] = None,
) -> Tuple[List[ShopperOutcome], Optional[np.ndarray]]:
    """6 independent lanes where the last shopper in an adjacent lane switches
    whenever a neighboring lane becomes strictly shorter (by >= 2 people in queue,
    meaning switching reduces the number of people ahead of them).
    """
    EV_ARRIVAL = 0
    EV_DEPARTURE = 1

    # Event heap: (time, ev_type, payload)
    heap: List[Tuple[float, int, int]] = []
    for idx, s in enumerate(shoppers):
        heapq.heappush(heap, (s.arrival_time, EV_ARRIVAL, idx))

    busy: List[Optional[Shopper]] = [None] * n_lanes
    queues: List[List[Tuple[Shopper, bool]]] = [[] for _ in range(n_lanes)]  # (shopper, jockeyed)
    outcomes_by_id: Dict[int, ShopperOutcome] = {}

    queue_samples = np.zeros(len(sample_times), dtype=float) if sample_times is not None else None
    sample_idx = 0
    n_samples = len(sample_times) if sample_times is not None else 0

    def record_samples_up_to(t: float) -> None:
        nonlocal sample_idx
        if sample_times is None:
            return
        while sample_idx < n_samples and sample_times[sample_idx] <= t:
            queue_samples[sample_idx] = sum(len(q) for q in queues)
            sample_idx += 1

    def total_in_lane(j: int) -> int:
        return len(queues[j]) + (1 if busy[j] is not None else 0)

    def try_jockey_into(target: int) -> None:
        """Check if tail of adjacent lane benefits from switching to target."""
        changed = True
        while changed:
            changed = False
            candidates = []
            if target > 0 and len(queues[target - 1]) > 0:
                candidates.append(target - 1)
            if target < n_lanes - 1 and len(queues[target + 1]) > 0:
                candidates.append(target + 1)
            # Pick longer adjacent lane if switching strictly reduces people ahead
            # People ahead of tail in `adj` = total_in_lane(adj) - 1
            # People ahead if moving to `target` = total_in_lane(target)
            best_adj = None
            best_len = -1
            t_len = total_in_lane(target)
            for adj in candidates:
                adj_len = total_in_lane(adj)
                if adj_len - 1 > t_len and adj_len > best_len:
                    best_len = adj_len
                    best_adj = adj
            if best_adj is not None:
                mover, _ = queues[best_adj].pop()
                queues[target].append((mover, True))
                # Cascade check for best_adj now that it shrank
                target = best_adj
                changed = True

    while heap:
        t, ev_type, payload = heapq.heappop(heap)
        record_samples_up_to(t)

        if ev_type == EV_ARRIVAL:
            s = shoppers[payload]
            best_lane = min(
                range(n_lanes),
                key=lambda j: (total_in_lane(j), (s.tie_break + j) % n_lanes),
            )
            if busy[best_lane] is None:
                busy[best_lane] = s
                fin_t = t + s.human_service_time
                heapq.heappush(heap, (fin_t, EV_DEPARTURE, best_lane))
                outcomes_by_id[s.shopper_id] = ShopperOutcome(
                    shopper_id=s.shopper_id,
                    arrival_time=t,
                    is_measured=s.is_measured,
                    items=s.items,
                    wait_time=0.0,
                    service_time=s.human_service_time,
                    total_time=s.human_service_time,
                    lane_id=best_lane,
                    jockeyed=False,
                )
            else:
                queues[best_lane].append((s, False))

        else:  # EV_DEPARTURE
            lane = payload
            busy[lane] = None
            if queues[lane]:
                next_s, was_jockey = queues[lane].pop(0)
                busy[lane] = next_s
                fin_t = t + next_s.human_service_time
                heapq.heappush(heap, (fin_t, EV_DEPARTURE, lane))
                outcomes_by_id[next_s.shopper_id] = ShopperOutcome(
                    shopper_id=next_s.shopper_id,
                    arrival_time=next_s.arrival_time,
                    is_measured=next_s.is_measured,
                    items=next_s.items,
                    wait_time=t - next_s.arrival_time,
                    service_time=next_s.human_service_time,
                    total_time=fin_t - next_s.arrival_time,
                    lane_id=lane,
                    jockeyed=was_jockey,
                )
                try_jockey_into(lane)
            else:
                # Lane became idle; an adjacent waiting tail can immediately move in
                try_jockey_into(lane)
                if queues[lane]:
                    next_s, was_jockey = queues[lane].pop(0)
                    busy[lane] = next_s
                    fin_t = t + next_s.human_service_time
                    heapq.heappush(heap, (fin_t, EV_DEPARTURE, lane))
                    outcomes_by_id[next_s.shopper_id] = ShopperOutcome(
                        shopper_id=next_s.shopper_id,
                        arrival_time=next_s.arrival_time,
                        is_measured=next_s.is_measured,
                        items=next_s.items,
                        wait_time=t - next_s.arrival_time,
                        service_time=next_s.human_service_time,
                        total_time=fin_t - next_s.arrival_time,
                        lane_id=lane,
                        jockeyed=was_jockey,
                    )

    if sample_times is not None:
        record_samples_up_to(float(sample_times[-1]) + 1.0)

    outcomes = [outcomes_by_id[s.shopper_id] for s in shoppers]
    return outcomes, queue_samples


# ---------------------------------------------------------------------------
# Policy 4: Single Shared Serpentine Queue (G/G/c)
# ---------------------------------------------------------------------------

def simulate_serpentine(
    shoppers: List[Shopper],
    n_lanes: int = 6,
    sample_times: Optional[np.ndarray] = None,
) -> Tuple[List[ShopperOutcome], Optional[np.ndarray]]:
    """Single shared FIFO serpentine queue feeding `n_lanes` human cashiers."""
    EV_ARRIVAL = 0
    EV_DEPARTURE = 1

    heap: List[Tuple[float, int, int]] = []
    for idx, s in enumerate(shoppers):
        heapq.heappush(heap, (s.arrival_time, EV_ARRIVAL, idx))

    idle_lanes = list(range(n_lanes))
    queue: List[Shopper] = []
    outcomes_by_id: Dict[int, ShopperOutcome] = {}

    queue_samples = np.zeros(len(sample_times), dtype=float) if sample_times is not None else None
    sample_idx = 0
    n_samples = len(sample_times) if sample_times is not None else 0

    def record_samples_up_to(t: float) -> None:
        nonlocal sample_idx
        if sample_times is None:
            return
        while sample_idx < n_samples and sample_times[sample_idx] <= t:
            queue_samples[sample_idx] = len(queue)
            sample_idx += 1

    while heap:
        t, ev_type, payload = heapq.heappop(heap)
        record_samples_up_to(t)

        if ev_type == EV_ARRIVAL:
            s = shoppers[payload]
            if idle_lanes:
                lane = idle_lanes.pop(0)
                fin_t = t + s.human_service_time
                heapq.heappush(heap, (fin_t, EV_DEPARTURE, lane))
                outcomes_by_id[s.shopper_id] = ShopperOutcome(
                    shopper_id=s.shopper_id,
                    arrival_time=t,
                    is_measured=s.is_measured,
                    items=s.items,
                    wait_time=0.0,
                    service_time=s.human_service_time,
                    total_time=s.human_service_time,
                    lane_id=lane,
                )
            else:
                queue.append(s)
        else:
            lane = payload
            if queue:
                next_s = queue.pop(0)
                fin_t = t + next_s.human_service_time
                heapq.heappush(heap, (fin_t, EV_DEPARTURE, lane))
                outcomes_by_id[next_s.shopper_id] = ShopperOutcome(
                    shopper_id=next_s.shopper_id,
                    arrival_time=next_s.arrival_time,
                    is_measured=next_s.is_measured,
                    items=next_s.items,
                    wait_time=t - next_s.arrival_time,
                    service_time=next_s.human_service_time,
                    total_time=fin_t - next_s.arrival_time,
                    lane_id=lane,
                )
            else:
                idle_lanes.append(lane)

    if sample_times is not None:
        record_samples_up_to(float(sample_times[-1]) + 1.0)

    outcomes = [outcomes_by_id[s.shopper_id] for s in shoppers]
    return outcomes, queue_samples


# ---------------------------------------------------------------------------
# Policy 6: Self-Checkout Bank (Coupled K-Kiosk + Shared Attendant DES)
# ---------------------------------------------------------------------------

@dataclass
class SCODiagnostics:
    attendant_utilization: float
    mean_locked_kiosks: float
    max_simultaneous_locked: int
    pct_time_2plus_locked: float
    pct_time_3plus_locked: float
    intervention_count: int
    mean_attendant_wait_sec: float


def simulate_sco_bank(
    shoppers: List[Shopper],
    n_kiosks: int = 6,
    n_attendants: int = 1,
    p_intervention: float = SCO_INTERVENTION_RATE_DEFAULT,
    resolution_scale: float = 1.0,
    warmup_sec: float = 900.0,
    measure_sec: float = 3600.0,
    sample_times: Optional[np.ndarray] = None,
) -> Tuple[List[ShopperOutcome], SCODiagnostics, Optional[np.ndarray]]:
    """Coupled two-stage DES: 1 serpentine queue -> `n_kiosks` SCO kiosks,
    where `p_intervention` of transactions freeze their kiosk and queue for
    `n_attendants` shared human attendants.
    """
    EV_ARRIVAL = 0
    EV_INT_TRIGGER = 1
    EV_ATT_DONE = 2
    EV_SCO_DONE = 3

    heap: List[Tuple[float, int, int]] = []
    for idx, s in enumerate(shoppers):
        heapq.heappush(heap, (s.arrival_time, EV_ARRIVAL, idx))

    idle_kiosks = list(range(n_kiosks))
    sco_queue: List[Shopper] = []
    # Active kiosk state: kiosk_id -> (shopper, start_time, trigger_time, att_wait)
    kiosk_state: Dict[int, Tuple[Shopper, float, float, float]] = {}

    busy_attendants = 0
    att_queue: List[int] = []  # kiosk_ids waiting for attendant
    locked_kiosks = 0

    outcomes_by_id: Dict[int, ShopperOutcome] = {}

    # Time-integrated telemetry over [warmup_sec, warmup_sec + measure_sec]
    t_start_m = warmup_sec
    t_end_m = warmup_sec + measure_sec
    last_t = 0.0
    att_busy_time = 0.0
    locked_kiosk_time = 0.0
    time_2plus_locked = 0.0
    time_3plus_locked = 0.0
    max_locked = 0
    int_count = 0
    att_waits: List[float] = []

    queue_samples = np.zeros(len(sample_times), dtype=float) if sample_times is not None else None
    sample_idx = 0
    n_samples = len(sample_times) if sample_times is not None else 0

    def accumulate_stats(now: float) -> None:
        nonlocal last_t, att_busy_time, locked_kiosk_time, time_2plus_locked, time_3plus_locked, max_locked
        a = max(last_t, t_start_m)
        b = min(now, t_end_m)
        if b > a:
            dt = b - a
            if busy_attendants > 0:
                att_busy_time += dt * (busy_attendants / n_attendants)
            locked_kiosk_time += dt * locked_kiosks
            if locked_kiosks >= 2:
                time_2plus_locked += dt
            if locked_kiosks >= 3:
                time_3plus_locked += dt
            if locked_kiosks > max_locked:
                max_locked = locked_kiosks
        last_t = now

    def record_samples_up_to(t: float) -> None:
        nonlocal sample_idx
        if sample_times is None:
            return
        while sample_idx < n_samples and sample_times[sample_idx] <= t:
            queue_samples[sample_idx] = len(sco_queue)
            sample_idx += 1

    def start_on_kiosk(kiosk: int, s: Shopper, now: float) -> None:
        kiosk_state[kiosk] = (s, now, 0.0, 0.0)
        if s.u_intervention < p_intervention:
            t_trig = now + s.sco_base_service_time * s.intervention_frac
            heapq.heappush(heap, (t_trig, EV_INT_TRIGGER, kiosk))
        else:
            t_done = now + s.sco_base_service_time
            heapq.heappush(heap, (t_done, EV_SCO_DONE, kiosk))

    while heap:
        t, ev_type, payload = heapq.heappop(heap)
        accumulate_stats(t)
        record_samples_up_to(t)

        if ev_type == EV_ARRIVAL:
            s = shoppers[payload]
            if idle_kiosks:
                kiosk = idle_kiosks.pop(0)
                start_on_kiosk(kiosk, s, t)
            else:
                sco_queue.append(s)

        elif ev_type == EV_INT_TRIGGER:
            kiosk = payload
            s, start_t, _, _ = kiosk_state[kiosk]
            kiosk_state[kiosk] = (s, start_t, t, 0.0)
            locked_kiosks += 1
            if s.is_measured:
                int_count += 1
            if busy_attendants < n_attendants:
                busy_attendants += 1
                res_dur = s.intervention_duration * resolution_scale
                heapq.heappush(heap, (t + res_dur, EV_ATT_DONE, kiosk))
            else:
                att_queue.append(kiosk)

        elif ev_type == EV_ATT_DONE:
            kiosk = payload
            s, start_t, trig_t, att_wait = kiosk_state[kiosk]
            locked_kiosks -= 1
            if s.is_measured:
                att_waits.append(att_wait)
            # Resume remaining scan/pay
            rem_scan = s.sco_base_service_time * (1.0 - s.intervention_frac)
            heapq.heappush(heap, (t + rem_scan, EV_SCO_DONE, kiosk))

            # Assign freed attendant to next waiting kiosk if any
            if att_queue:
                next_k = att_queue.pop(0)
                ns, n_start, n_trig, _ = kiosk_state[next_k]
                kiosk_state[next_k] = (ns, n_start, n_trig, t - n_trig)
                res_dur = ns.intervention_duration * resolution_scale
                heapq.heappush(heap, (t + res_dur, EV_ATT_DONE, next_k))
            else:
                busy_attendants -= 1

        else:  # EV_SCO_DONE
            kiosk = payload
            s, start_t, trig_t, att_wait = kiosk_state.pop(kiosk)
            outcomes_by_id[s.shopper_id] = ShopperOutcome(
                shopper_id=s.shopper_id,
                arrival_time=s.arrival_time,
                is_measured=s.is_measured,
                items=s.items,
                wait_time=start_t - s.arrival_time,
                service_time=t - start_t,
                total_time=t - s.arrival_time,
                lane_id=kiosk,
                intervention_triggered=(trig_t > 0.0),
                attendant_wait=att_wait,
            )
            if sco_queue:
                next_s = sco_queue.pop(0)
                start_on_kiosk(kiosk, next_s, t)
            else:
                idle_kiosks.append(kiosk)

    accumulate_stats(t_end_m)
    if sample_times is not None:
        record_samples_up_to(float(sample_times[-1]) + 1.0)

    m_dur = max(1e-9, measure_sec)
    diag = SCODiagnostics(
        attendant_utilization=att_busy_time / m_dur,
        mean_locked_kiosks=locked_kiosk_time / m_dur,
        max_simultaneous_locked=max_locked,
        pct_time_2plus_locked=100.0 * time_2plus_locked / m_dur,
        pct_time_3plus_locked=100.0 * time_3plus_locked / m_dur,
        intervention_count=int_count,
        mean_attendant_wait_sec=float(np.mean(att_waits)) if att_waits else 0.0,
    )
    outcomes = [outcomes_by_id[s.shopper_id] for s in shoppers]
    return outcomes, diag, queue_samples


# ---------------------------------------------------------------------------
# Policy 7: Hybrid Storefront (4 Human Cashiers + 6 SCO Kiosks / 1 Attendant)
#           Equal-Labor 5-Staff Comparison
# ---------------------------------------------------------------------------

def simulate_hybrid_store(
    shoppers: List[Shopper],
    n_human: int = 4,
    n_kiosks: int = 6,
    n_attendants: int = 1,
    p_intervention: float = SCO_INTERVENTION_RATE_DEFAULT,
    sco_item_cap: int = 20,
    resolution_scale: float = 1.0,
    warmup_sec: float = 900.0,
    measure_sec: float = 3600.0,
    sample_times: Optional[np.ndarray] = None,
) -> Tuple[List[ShopperOutcome], SCODiagnostics, Optional[np.ndarray]]:
    """Hybrid supermarket front end: `n_human` independent human lanes +
    `n_kiosks` SCO kiosks with 1 shared attendant (= n_human + n_attendants staff).

    Routing:
      - Shoppers with `items <= sco_item_cap` compare per-kiosk SCO queue
        (`(len(sco_queue) + busy_kiosks) / n_kiosks`) against shortest human lane
        headcount and choose whichever looks shorter (realistic retail choice).
      - Shoppers with `items > sco_item_cap` use the shortest human lane.
    """
    EV_ARRIVAL = 0
    EV_HUMAN_DONE = 1
    EV_INT_TRIGGER = 2
    EV_ATT_DONE = 3
    EV_SCO_DONE = 4

    heap: List[Tuple[float, int, int]] = []
    for idx, s in enumerate(shoppers):
        heapq.heappush(heap, (s.arrival_time, EV_ARRIVAL, idx))

    human_busy: List[Optional[Shopper]] = [None] * n_human
    human_queues: List[List[Shopper]] = [[] for _ in range(n_human)]

    idle_kiosks = list(range(n_kiosks))
    sco_queue: List[Shopper] = []
    kiosk_state: Dict[int, Tuple[Shopper, float, float, float]] = {}

    busy_attendants = 0
    att_queue: List[int] = []
    locked_kiosks = 0

    outcomes_by_id: Dict[int, ShopperOutcome] = {}

    t_start_m = warmup_sec
    t_end_m = warmup_sec + measure_sec
    last_t = 0.0
    att_busy_time = 0.0
    locked_kiosk_time = 0.0
    time_2plus_locked = 0.0
    time_3plus_locked = 0.0
    max_locked = 0
    int_count = 0
    att_waits: List[float] = []

    queue_samples = np.zeros(len(sample_times), dtype=float) if sample_times is not None else None
    sample_idx = 0
    n_samples = len(sample_times) if sample_times is not None else 0

    def accumulate_stats(now: float) -> None:
        nonlocal last_t, att_busy_time, locked_kiosk_time, time_2plus_locked, time_3plus_locked, max_locked
        a = max(last_t, t_start_m)
        b = min(now, t_end_m)
        if b > a:
            dt = b - a
            if busy_attendants > 0:
                att_busy_time += dt * (busy_attendants / n_attendants)
            locked_kiosk_time += dt * locked_kiosks
            if locked_kiosks >= 2:
                time_2plus_locked += dt
            if locked_kiosks >= 3:
                time_3plus_locked += dt
            if locked_kiosks > max_locked:
                max_locked = locked_kiosks
        last_t = now

    def record_samples_up_to(t: float) -> None:
        nonlocal sample_idx
        if sample_times is None:
            return
        while sample_idx < n_samples and sample_times[sample_idx] <= t:
            queue_samples[sample_idx] = sum(len(q) for q in human_queues) + len(sco_queue)
            sample_idx += 1

    def start_on_kiosk(kiosk: int, s: Shopper, now: float) -> None:
        kiosk_state[kiosk] = (s, now, 0.0, 0.0)
        if s.u_intervention < p_intervention:
            t_trig = now + s.sco_base_service_time * s.intervention_frac
            heapq.heappush(heap, (t_trig, EV_INT_TRIGGER, kiosk))
        else:
            t_done = now + s.sco_base_service_time
            heapq.heappush(heap, (t_done, EV_SCO_DONE, kiosk))

    while heap:
        t, ev_type, payload = heapq.heappop(heap)
        accumulate_stats(t)
        record_samples_up_to(t)

        if ev_type == EV_ARRIVAL:
            s = shoppers[payload]
            best_h = min(
                range(n_human),
                key=lambda j: (
                    len(human_queues[j]) + (1 if human_busy[j] is not None else 0),
                    (s.tie_break + j) % n_human,
                ),
            )
            h_len = len(human_queues[best_h]) + (1 if human_busy[best_h] is not None else 0)
            sco_busy_cnt = n_kiosks - len(idle_kiosks)
            sco_per_kiosk = (len(sco_queue) + sco_busy_cnt) / n_kiosks

            use_sco = (s.items <= sco_item_cap) and (
                len(idle_kiosks) > 0 or sco_per_kiosk <= h_len
            )

            if use_sco:
                if idle_kiosks:
                    kiosk = idle_kiosks.pop(0)
                    start_on_kiosk(kiosk, s, t)
                else:
                    sco_queue.append(s)
            else:
                if human_busy[best_h] is None:
                    human_busy[best_h] = s
                    fin_t = t + s.human_service_time
                    heapq.heappush(heap, (fin_t, EV_HUMAN_DONE, best_h))
                    outcomes_by_id[s.shopper_id] = ShopperOutcome(
                        shopper_id=s.shopper_id,
                        arrival_time=t,
                        is_measured=s.is_measured,
                        items=s.items,
                        wait_time=0.0,
                        service_time=s.human_service_time,
                        total_time=s.human_service_time,
                        lane_id=best_h,
                    )
                else:
                    human_queues[best_h].append(s)

        elif ev_type == EV_HUMAN_DONE:
            h = payload
            human_busy[h] = None
            if human_queues[h]:
                ns = human_queues[h].pop(0)
                human_busy[h] = ns
                fin_t = t + ns.human_service_time
                heapq.heappush(heap, (fin_t, EV_HUMAN_DONE, h))
                outcomes_by_id[ns.shopper_id] = ShopperOutcome(
                    shopper_id=ns.shopper_id,
                    arrival_time=ns.arrival_time,
                    is_measured=ns.is_measured,
                    items=ns.items,
                    wait_time=t - ns.arrival_time,
                    service_time=ns.human_service_time,
                    total_time=fin_t - ns.arrival_time,
                    lane_id=h,
                )

        elif ev_type == EV_INT_TRIGGER:
            kiosk = payload
            s, start_t, _, _ = kiosk_state[kiosk]
            kiosk_state[kiosk] = (s, start_t, t, 0.0)
            locked_kiosks += 1
            if s.is_measured:
                int_count += 1
            if busy_attendants < n_attendants:
                busy_attendants += 1
                res_dur = s.intervention_duration * resolution_scale
                heapq.heappush(heap, (t + res_dur, EV_ATT_DONE, kiosk))
            else:
                att_queue.append(kiosk)

        elif ev_type == EV_ATT_DONE:
            kiosk = payload
            s, start_t, trig_t, att_wait = kiosk_state[kiosk]
            locked_kiosks -= 1
            if s.is_measured:
                att_waits.append(att_wait)
            rem_scan = s.sco_base_service_time * (1.0 - s.intervention_frac)
            heapq.heappush(heap, (t + rem_scan, EV_SCO_DONE, kiosk))
            if att_queue:
                next_k = att_queue.pop(0)
                ns, n_start, n_trig, _ = kiosk_state[next_k]
                kiosk_state[next_k] = (ns, n_start, n_trig, t - n_trig)
                res_dur = ns.intervention_duration * resolution_scale
                heapq.heappush(heap, (t + res_dur, EV_ATT_DONE, next_k))
            else:
                busy_attendants -= 1

        else:  # EV_SCO_DONE
            kiosk = payload
            s, start_t, trig_t, att_wait = kiosk_state.pop(kiosk)
            outcomes_by_id[s.shopper_id] = ShopperOutcome(
                shopper_id=s.shopper_id,
                arrival_time=s.arrival_time,
                is_measured=s.is_measured,
                items=s.items,
                wait_time=start_t - s.arrival_time,
                service_time=t - start_t,
                total_time=t - s.arrival_time,
                lane_id=n_human + kiosk,
                intervention_triggered=(trig_t > 0.0),
                attendant_wait=att_wait,
            )
            if sco_queue:
                next_s = sco_queue.pop(0)
                start_on_kiosk(kiosk, next_s, t)
            else:
                idle_kiosks.append(kiosk)

    accumulate_stats(t_end_m)
    if sample_times is not None:
        record_samples_up_to(float(sample_times[-1]) + 1.0)

    m_dur = max(1e-9, measure_sec)
    diag = SCODiagnostics(
        attendant_utilization=att_busy_time / m_dur,
        mean_locked_kiosks=locked_kiosk_time / m_dur,
        max_simultaneous_locked=max_locked,
        pct_time_2plus_locked=100.0 * time_2plus_locked / m_dur,
        pct_time_3plus_locked=100.0 * time_3plus_locked / m_dur,
        intervention_count=int_count,
        mean_attendant_wait_sec=float(np.mean(att_waits)) if att_waits else 0.0,
    )
    outcomes = [outcomes_by_id[s.shopper_id] for s in shoppers]
    return outcomes, diag, queue_samples


# ---------------------------------------------------------------------------
# Summary Metrics Helper
# ---------------------------------------------------------------------------

def summarize_outcomes(outcomes: List[ShopperOutcome], express_limit: int = 10) -> Dict[str, float]:
    """Compute canonical summary statistics over measured shoppers."""
    m = [o for o in outcomes if o.is_measured]
    waits = np.array([o.wait_time for o in m], dtype=float)
    totals = np.array([o.total_time for o in m], dtype=float)
    items = np.array([o.items for o in m], dtype=int)

    small_mask = items <= express_limit
    reg_mask = items > express_limit

    return {
        "n_shoppers": int(len(m)),
        "mean_wait_sec": float(np.mean(waits)),
        "median_wait_sec": float(np.median(waits)),
        "p90_wait_sec": float(np.percentile(waits, 90)),
        "p95_wait_sec": float(np.percentile(waits, 95)),
        "p99_wait_sec": float(np.percentile(waits, 99)),
        "std_wait_sec": float(np.std(waits)),
        "mean_total_sec": float(np.mean(totals)),
        "p95_total_sec": float(np.percentile(totals, 95)),
        "pct_zero_wait": float(100.0 * np.mean(waits <= 1e-9)),
        "pct_wait_over_5min": float(100.0 * np.mean(waits >= 300.0)),
        "small_basket_mean_wait_sec": float(np.mean(waits[small_mask])) if np.any(small_mask) else 0.0,
        "small_basket_p95_wait_sec": float(np.percentile(waits[small_mask], 95)) if np.any(small_mask) else 0.0,
        "small_basket_mean_total_sec": float(np.mean(totals[small_mask])) if np.any(small_mask) else 0.0,
        "regular_basket_mean_wait_sec": float(np.mean(waits[reg_mask])) if np.any(reg_mask) else 0.0,
        "regular_basket_p95_wait_sec": float(np.percentile(waits[reg_mask], 95)) if np.any(reg_mask) else 0.0,
        "regular_basket_mean_total_sec": float(np.mean(totals[reg_mask])) if np.any(reg_mask) else 0.0,
    }
