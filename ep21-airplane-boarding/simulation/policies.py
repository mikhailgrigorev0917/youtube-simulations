"""Boarding policy queue generators and real-world perturbation layers.

Policies implemented:
1. back_to_front   - 5 zones of 6 rows, rear to front (rows 25-30 down to 1-6)
2. front_to_back   - 5 zones of 6 rows, front to rear (rows 1-6 up to 25-30)
3. random          - Uniform random order (Southwest-style open boarding proxy)
4. wilma           - Window -> Middle -> Aisle (3 zones, United Airlines)
5. reverse_pyramid - 5 diagonal zones combining back-to-front + outside-in
6. steffen_optimal - Steffen (2008) 12-wave alternating even/odd, W -> M -> A

Perturbation layers (Midpoint Re-Hook Stress Tests):
- apply_family_groups: Traveling pairs/families (2-3 adjacent same-row seats)
  refuse to split and board consecutively at their earliest member's slot.
- apply_non_compliance: Priority Group 1 (front-of-line elite/paid boarders)
  plus out-of-order / late-arriving passengers.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from simulation.cabin import Passenger


POLICY_NAMES = (
    "back_to_front",
    "front_to_back",
    "random",
    "wilma",
    "reverse_pyramid",
    "steffen_optimal",
)

POLICY_LABELS: Dict[str, str] = {
    "back_to_front": "Back-to-Front (5 Zones)",
    "front_to_back": "Front-to-Back (Priority)",
    "random": "Pure Random",
    "wilma": "WilMA (Window-Middle-Aisle)",
    "reverse_pyramid": "Reverse Pyramid (5 Zones)",
    "steffen_optimal": "Steffen Optimal",
}


def _shuffle_zones(zones: List[List[Passenger]], rng: random.Random) -> List[Passenger]:
    ordered: List[Passenger] = []
    for zone in zones:
        z = list(zone)
        rng.shuffle(z)
        ordered.extend(z)
    return ordered


def order_passengers(
    passengers: List[Passenger],
    policy: str,
    rng: random.Random,
    num_rows: int = 30,
) -> List[Passenger]:
    """Return a boarding queue according to the requested policy."""
    if policy == "random":
        ordered = list(passengers)
        rng.shuffle(ordered)
        return ordered

    if policy == "back_to_front":
        # 5 zones of 6 rows: 25-30, 19-24, 13-18, 7-12, 1-6
        zones: List[List[Passenger]] = [[] for _ in range(5)]
        for p in passengers:
            zone_idx = (num_rows - p.row) // 6
            zone_idx = min(max(zone_idx, 0), 4)
            zones[zone_idx].append(p)
        return _shuffle_zones(zones, rng)

    if policy == "front_to_back":
        # 5 zones of 6 rows: 1-6, 7-12, 13-18, 19-24, 25-30
        zones = [[] for _ in range(5)]
        for p in passengers:
            zone_idx = (p.row - 1) // 6
            zone_idx = min(max(zone_idx, 0), 4)
            zones[zone_idx].append(p)
        return _shuffle_zones(zones, rng)

    if policy == "wilma":
        # 3 zones: Window (depth 0) -> Middle (depth 1) -> Aisle (depth 2)
        zones = [[], [], []]
        for p in passengers:
            zones[p.depth].append(p)
        return _shuffle_zones(zones, rng)

    if policy == "reverse_pyramid":
        # Balanced 5-zone diagonal Reverse Pyramid (strictly W < M < A per row)
        zones = [[] for _ in range(5)]
        for p in passengers:
            if p.depth == 0:  # Window
                z = 0 if p.row >= 16 else 1
            elif p.depth == 1:  # Middle
                if p.row >= 25:
                    z = 1
                elif p.row >= 7:
                    z = 2
                else:
                    z = 3
            else:  # Aisle (depth 2)
                z = 3 if p.row >= 19 else 4
            zones[z].append(p)
        return _shuffle_zones(zones, rng)

    if policy == "steffen_optimal":
        # Exact Steffen (2008) 12-wave interleaved ordering:
        # depth (0=W, 1=M, 2=A) -> parity (0=even, 1=odd) -> side (0=L, 1=R) -> row desc
        def steffen_key(p: Passenger) -> Tuple[int, int, int, int]:
            parity = 0 if (p.row % 2 == 0) else 1
            return (p.depth, parity, p.side, -p.row)

        return sorted(passengers, key=steffen_key)

    raise ValueError(f"Unknown boarding policy: {policy}")


def apply_family_groups(
    ordered: List[Passenger],
    group_fraction: float,
    rng: random.Random,
) -> List[Passenger]:
    """Cluster a fraction of passengers into adjacent same-row traveling groups.

    Groups (pairs of 2 or families of 3 on the same row-side) board together
    consecutively at the queue position of their earliest-boarding member,
    entering window-first within the family.
    """
    if group_fraction <= 0.0:
        return list(ordered)

    target_grouped = int(round(len(ordered) * min(max(group_fraction, 0.0), 1.0)))
    if target_grouped < 2:
        return list(ordered)

    # Index passengers by (row, side)
    by_row_side: Dict[Tuple[int, int], List[Passenger]] = {}
    for p in ordered:
        by_row_side.setdefault((p.row, p.side), []).append(p)

    # Shuffle all 60 half-rows to pick traveling groups uniformly across cabin
    half_rows = list(by_row_side.keys())
    rng.shuffle(half_rows)

    pax_to_group: Dict[int, List[Passenger]] = {}
    grouped_count = 0

    for key in half_rows:
        if grouped_count >= target_grouped:
            break
        seats = sorted(by_row_side[key], key=lambda x: x.depth)  # Window, Middle, Aisle
        remaining = target_grouped - grouped_count
        if remaining >= 3 and rng.random() < 0.5:
            # Family of 3 (W, M, A)
            grp = seats
        else:
            # Pair of 2: either (W, M) or (M, A)
            grp = seats[:2] if rng.random() < 0.6 else seats[1:]
        for member in grp:
            pax_to_group[member.pax_id] = grp
        grouped_count += len(grp)

    # Rebuild queue: when encountering any unemitted group's earliest member,
    # emit the entire group consecutively (window-first).
    emitted_ids = set()
    result: List[Passenger] = []
    for p in ordered:
        if p.pax_id in emitted_ids:
            continue
        if p.pax_id in pax_to_group:
            grp = pax_to_group[p.pax_id]
            for member in grp:
                if member.pax_id not in emitted_ids:
                    result.append(member)
                    emitted_ids.add(member.pax_id)
        else:
            result.append(p)
            emitted_ids.add(p.pax_id)

    return result


def apply_non_compliance(
    ordered: List[Passenger],
    non_compliance_fraction: float,
    rng: random.Random,
) -> List[Passenger]:
    """Model Priority Zone 1 + out-of-order / late-arriving passengers.

    Half of non-compliant passengers board at the very front (Priority Group 1,
    random seat order); the other half board at random out-of-order queue slots.
    """
    if non_compliance_fraction <= 0.0:
        return list(ordered)

    n = len(ordered)
    k = int(round(n * min(max(non_compliance_fraction, 0.0), 1.0)))
    if k <= 0:
        return list(ordered)

    chosen_indices = set(rng.sample(range(n), k))
    non_compliant = [ordered[i] for i in range(n) if i in chosen_indices]
    compliant = [ordered[i] for i in range(n) if i not in chosen_indices]

    rng.shuffle(non_compliant)
    n_priority = k // 2
    priority_group = non_compliant[:n_priority]
    random_stragglers = non_compliant[n_priority:]

    # Start with Priority Group 1 at the front, followed by compliant queue
    result = list(priority_group) + list(compliant)

    # Insert stragglers at uniformly random positions after Priority Group 1
    for pax in random_stragglers:
        pos = rng.randint(len(priority_group), len(result))
        result.insert(pos, pax)

    return result
