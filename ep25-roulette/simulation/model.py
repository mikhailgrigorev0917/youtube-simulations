"""Exact Monte Carlo & analytical engine for Episode 26: Roulette Bankruptcy.

Models European (single-zero, 37 pockets, edge = 1/37 = 2.7027%) and American
(double-zero, 38 pockets, edge = 2/38 = 5.2632%) roulette wheels with vectorized
NumPy simulations totaling well over 10,000,000 spins.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WheelSpec:
    name: str
    pockets: int
    red: int
    black: int
    green: int

    @property
    def p_red(self) -> float:
        return self.red / self.pockets

    @property
    def p_non_red(self) -> float:
        return (self.black + self.green) / self.pockets

    @property
    def p_james_bond_high(self) -> float:
        # 19-36 (18 pockets)
        return 18 / self.pockets

    @property
    def p_james_bond_line(self) -> float:
        # 13-18 (6 pockets)
        return 6 / self.pockets

    @property
    def p_james_bond_zero(self) -> float:
        # Single pocket '0' (even on American wheel you cover '0', losing on '00')
        return 1 / self.pockets

    @property
    def house_edge(self) -> float:
        return self.green / self.pockets


EUROPEAN = WheelSpec(name="European (0)", pockets=37, red=18, black=18, green=1)
AMERICAN = WheelSpec(name="American (0 & 00)", pockets=38, red=18, black=18, green=2)


def gamblers_ruin_prob(start_units: int, target_units: int, p_win: float) -> float:
    """Exact analytical probability of hitting target_units before 0 with flat 1-unit bets."""
    q = 1.0 - p_win
    if abs(p_win - q) < 1e-12:
        return start_units / target_units
    r = q / p_win
    return (1.0 - r**start_units) / (1.0 - r**target_units)


def martingale_cycle_win_prob(wheel: WheelSpec, max_losses: int) -> float:
    """Exact probability of winning +1 base unit before losing max_losses spins in a row."""
    return 1.0 - (wheel.p_non_red**max_losses)


def max_martingale_losses(bankroll: float, base_bet: float, table_limit: float | None) -> int:
    """Number of consecutive doublings affordable before next bet exceeds bankroll or table cap."""
    remaining = bankroll
    bet = base_bet
    losses = 0
    while bet <= remaining + 1e-9 and (table_limit is None or bet <= table_limit + 1e-9):
        remaining -= bet
        losses += 1
        bet *= 2.0
    return losses


def simulate_hero_martingale_run(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    start_bankroll: float = 1000.0,
    base_bet: float = 5.0,
    table_limit: float = 500.0,
    min_cycles_before_bust: int = 55,
    max_cycles_before_bust: int = 95,
) -> dict:
    """Find a realistic deterministic European Martingale run climbing smoothly then crashing on 7 losses."""
    p_red = wheel.p_red
    for _ in range(5000):
        bankroll = start_bankroll
        bet = base_bet
        history: list[dict] = [{"spin": 0, "bankroll": round(bankroll, 2), "bet": 0.0, "outcome": "START", "streak": 0}]
        streak = 0
        cycles_won = 0
        total_wagered = 0.0
        spin = 0
        busted = False
        peak = start_bankroll
        while spin < 400 and bankroll >= base_bet:
            if bet > table_limit or bet > bankroll:
                busted = True
                break
            spin += 1
            total_wagered += bet
            pocket = int(rng.integers(0, wheel.pockets))
            if pocket <= wheel.red and pocket >= 1:
                bankroll += bet
                streak = 0
                cycles_won += 1
                outcome = "RED"
                bet = base_bet
            else:
                bankroll -= bet
                streak += 1
                outcome = "GREEN" if pocket == 0 else "BLACK"
                bet *= 2.0
            peak = max(peak, bankroll)
            history.append({
                "spin": spin,
                "bankroll": round(bankroll, 2),
                "bet": 0.0,
                "outcome": outcome,
                "streak": streak,
            })
            if bankroll < bet or bet > table_limit:
                # Reached table limit or insufficient bankroll for next doubling
                if outcome in ("BLACK", "GREEN") and streak >= 7:
                    busted = True
                    break
        if busted and min_cycles_before_bust <= cycles_won <= max_cycles_before_bust and peak >= start_bankroll + 275:
            # Clean bet field accurately per spin
            clean_hist = []
            cur_bet = base_bet
            for idx, pt in enumerate(history):
                if idx == 0:
                    clean_hist.append(pt)
                    continue
                clean_hist.append({**pt, "bet": round(cur_bet, 2)})
                cur_bet = base_bet if pt["outcome"] == "RED" else cur_bet * 2.0
            return {
                "start_bankroll": start_bankroll,
                "peak_bankroll": round(peak, 2),
                "final_bankroll": round(bankroll, 2),
                "cycles_won": cycles_won,
                "total_spins": spin,
                "total_wagered": round(total_wagered, 2),
                "busted_streak": streak,
                "blocked_next_bet": round(cur_bet, 2),
                "history": clean_hist,
            }
    raise RuntimeError("Could not find representative hero Martingale run within retry limit")


def simulate_martingale_nights(
    rng: np.random.Generator,
    wheel: WheelSpec,
    n_players: int = 10_000,
    n_nights: int = 100,
    start_bankroll: float = 1000.0,
    base_bet: float = 5.0,
    nightly_target: float = 100.0,
    table_limit: float | None = 500.0,
) -> dict:
    """Vectorized simulation of n_players trying to win +nightly_target each night for n_nights.

    Each player keeps a running session bankroll; if they bust (cannot place the next required
    doubled bet within bankroll or table cap), they are eliminated. Returns survival checkpoints
    and exact spin counts.
    """
    bankroll = np.full(n_players, start_bankroll, dtype=np.float64)
    alive = np.ones(n_players, dtype=bool)
    p_non_red = wheel.p_non_red
    # Track cumulative survival at each night 0..n_nights
    survival_curve = [100.0]
    total_spins = 0
    total_wagered = np.zeros(n_players, dtype=np.float64)
    bust_night = np.full(n_players, -1, dtype=np.int32)
    win_cycles_per_night = int(round(nightly_target / base_bet))

    for night in range(1, n_nights + 1):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            survival_curve.append(0.0)
            continue
        br = bankroll[idx].copy()
        wager = np.zeros(idx.size, dtype=np.float64)
        active = np.ones(idx.size, dtype=bool)
        # Pre-calculate max affordable consecutive losses for each active player at start of each cycle
        for _cycle in range(win_cycles_per_night):
            sub_idx = np.flatnonzero(active)
            if sub_idx.size == 0:
                break
            cur_br = br[sub_idx]
            # Vectorized geometric streak simulation: sample number of losses before next red
            # Geometric(p_red) shifted to 0-based count of consecutive losses.
            # Using fast uniform transform: L = floor(log(u) / log(p_non_red))
            u = rng.random(sub_idx.size)
            u = np.maximum(u, 1e-15)
            losses = np.floor(np.log(u) / math.log(p_non_red)).astype(np.int32)

            # Max losses affordable given current bankroll and table limit
            # Sum of 0..k-1 doublings = base_bet * (2^k - 1); next bet = base_bet * 2^k
            cap_losses = np.floor(np.log2(cur_br / base_bet + 1.0)).astype(np.int32)
            if table_limit is not None:
                # Maximum k where bet base_bet*2^(k-1) <= table_limit
                tbl_k = int(math.floor(math.log2(table_limit / base_bet))) + 1
                cap_losses = np.minimum(cap_losses, tbl_k)
            cap_losses = np.maximum(cap_losses, 0)

            busted_now = losses >= cap_losses
            eff_losses = np.where(busted_now, cap_losses, losses)
            total_spins += int(eff_losses.sum() + (~busted_now).sum())
            loss_cost = base_bet * (np.ldexp(1.0, eff_losses) - 1.0)
            wager[sub_idx] += np.where(busted_now, loss_cost, loss_cost + base_bet * np.ldexp(1.0, eff_losses))
            new_br = np.where(busted_now, cur_br - loss_cost, cur_br + base_bet)
            br[sub_idx] = new_br
            active[sub_idx] = ~busted_now

        bankroll[idx] = br
        total_wagered[idx] += wager
        newly_dead = idx[~active]
        alive[newly_dead] = False
        bust_night[newly_dead] = night
        survival_curve.append(round(float(alive.mean() * 100.0), 2))

    checkpoints = {str(n): survival_curve[n] for n in [1, 5, 10, 15, 20, 30, 50, 75, 100] if n <= n_nights}
    return {
        "n_players": n_players,
        "n_nights": n_nights,
        "wheel": wheel.name,
        "table_limit": table_limit,
        "survival_checkpoints_pct": checkpoints,
        "survival_curve_pct": survival_curve,
        "median_bust_night": float(np.median(bust_night[bust_night > 0])) if np.any(bust_night > 0) else float(n_nights),
        "mean_pnl": round(float((bankroll - start_bankroll).mean()), 2),
        "mean_turnover": round(float(total_wagered.mean()), 2),
        "total_spins": total_spins,
    }


def simulate_wheel_memory_check(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    n_spins: int = 10_000_000,
    chunk_size: int = 1_000_000,
) -> dict:
    """Simulate n_spins independent European spins to test Gambler's Fallacy (streak memory)."""
    p_red = wheel.p_red
    p_black = wheel.p_red  # equal red/black pockets
    k_levels = [1, 3, 5, 8, 10, 12]
    after_k_total = {k: 0 for k in k_levels}
    after_k_red = {k: 0 for k in k_levels}
    streak = 0
    max_black_streak = 0
    max_red_streak = 0
    red_streak = 0
    total_red = 0
    total_black = 0
    total_green = 0
    streaks_ge_7 = 0
    streaks_ge_10 = 0
    streaks_ge_15 = 0

    for start in range(0, n_spins, chunk_size):
        m = min(chunk_size, n_spins - start)
        r = rng.integers(0, wheel.pockets, size=m, dtype=np.uint8)
        # 0 = green, 1..18 = red, 19..36 = black
        total_green += int(np.count_nonzero(r == 0))
        is_red = (r >= 1) & (r <= wheel.red)
        is_black = r > wheel.red
        total_red += int(np.count_nonzero(is_red))
        total_black += int(np.count_nonzero(is_black))

        # Vectorized run-length computation for black streaks in this chunk
        # First handle streak continuation at chunk boundary cleanly
        idx_non_black = np.flatnonzero(~is_black)
        if idx_non_black.size == 0:
            streak += m
            if streak > max_black_streak:
                max_black_streak = streak
            continue

        # Build positions of all black-run ends (where a non-black follows a run)
        # Count transitions at exact run lengths
        for k in k_levels:
            pass  # filled via exact prefix/diff below

        # Compute exact run length ending immediately BEFORE each element via vectorized segment tricks
        # Create array of black streak lengths before index i
        # Marker: positions where ~is_black
        prev_non_black = np.empty(m, dtype=np.int32)
        reset_pos = np.arange(m, dtype=np.int32)
        reset_pos[is_black] = -1
        # Forward-fill last non-black index
        last_nb = np.maximum.accumulate(reset_pos)
        # streak_before[i] = streak length right before spin i
        streak_before = np.empty(m, dtype=np.int32)
        first_nb = int(idx_non_black[0])
        streak_before[0] = streak
        if m > 1:
            idx_range = np.arange(m - 1, dtype=np.int32)
            sb = idx_range - last_nb[:-1]
            # Before first non-black, carry incoming streak
            if first_nb > 0:
                sb[:first_nb] += streak
            else:
                sb[0] = 0
            # Wait: let's be exact for positions <= first_nb
            streak_before[1:] = idx_range - last_nb[:-1]
            if first_nb > 0:
                streak_before[1 : first_nb + 1] = np.arange(streak + 1, streak + first_nb + 1, dtype=np.int32)

        # Verify: spin i sees streak_before[i] consecutive blacks immediately preceding it
        for k in k_levels:
            mask = streak_before >= k
            cnt = int(np.count_nonzero(mask))
            if cnt > 0:
                after_k_total[k] += cnt
                after_k_red[k] += int(np.count_nonzero(mask & is_red))

        # Count exact completed black streaks (where streak_before >= L and ~is_black)
        ended_lengths = streak_before[~is_black]
        if ended_lengths.size > 0:
            chunk_max = int(ended_lengths.max())
            if chunk_max > max_black_streak:
                max_black_streak = chunk_max
            streaks_ge_7 += int(np.count_nonzero(ended_lengths >= 7))
            streaks_ge_10 += int(np.count_nonzero(ended_lengths >= 10))
            streaks_ge_15 += int(np.count_nonzero(ended_lengths >= 15))

        # Carry trailing black streak into next chunk
        last_nb_pos = int(idx_non_black[-1])
        if last_nb_pos == m - 1:
            streak = 0
        else:
            tail = m - 1 - last_nb_pos
            streak = (streak + m) if first_nb == m else tail
            if streak > max_black_streak:
                max_black_streak = streak

        # Simple red max streak tracker
        idx_non_red = np.flatnonzero(~is_red)
        if idx_non_red.size == 0:
            red_streak += m
            max_red_streak = max(max_red_streak, red_streak)
        else:
            padded = np.concatenate(([-1], idx_non_red, [m]))
            runs = np.diff(padded) - 1
            runs[0] += red_streak
            max_red_streak = max(max_red_streak, int(runs.max()))
            red_streak = int(runs[-1])

    probs_after_k = []
    for k in k_levels:
        tot = after_k_total[k]
        red_cnt = after_k_red[k]
        probs_after_k.append({
            "streak_k": k,
            "occurrences": tot,
            "red_hits": red_cnt,
            "empirical_p_red_pct": round(100.0 * red_cnt / tot, 2) if tot > 0 else None,
            "theoretical_p_red_pct": round(100.0 * p_red, 2),
        })

    return {
        "n_spins": n_spins,
        "wheel": wheel.name,
        "total_red": total_red,
        "total_black": total_black,
        "total_green": total_green,
        "red_pct": round(100.0 * total_red / n_spins, 3),
        "black_pct": round(100.0 * total_black / n_spins, 3),
        "green_pct": round(100.0 * total_green / n_spins, 3),
        "max_black_streak": max_black_streak,
        "max_red_streak": max_red_streak,
        "streaks_ge_7": streaks_ge_7,
        "streaks_ge_10": streaks_ge_10,
        "streaks_ge_15": streaks_ge_15,
        "monte_carlo_1913_streak": 26,
        "after_black_streak": probs_after_k,
    }


def simulate_table_limit_myth(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    base_bet: float = 5.0,
    target_profit: float = 100.0,
    n_players: int = 20_000,
) -> dict:
    """Compare Capped ($500) vs Unlimited Table Limit across $1K, $10K, $100K bankrolls."""
    configs = [
        ("cap_500_1k", 1000.0, 500.0),
        ("unlimited_1k", 1000.0, None),
        ("unlimited_10k", 10_000.0, None),
        ("unlimited_100k", 100_000.0, None),
    ]
    results = []
    total_spins_all = 0
    for key, start_br, limit in configs:
        out = simulate_martingale_nights(
            rng=rng,
            wheel=wheel,
            n_players=n_players,
            n_nights=1,
            start_bankroll=start_br,
            base_bet=base_bet,
            nightly_target=target_profit,
            table_limit=limit,
        )
        # Compute exact win rate & avg loss when busted from a fast dedicated loop matching single night
        # Using mean_pnl = win_rate * target_profit + (1 - win_rate) * avg_bust_loss
        win_rate = out["survival_checkpoints_pct"]["1"] / 100.0
        bust_rate = 1.0 - win_rate
        mean_pnl = out["mean_pnl"]
        avg_bust_loss = (mean_pnl - win_rate * target_profit) / bust_rate if bust_rate > 1e-6 else 0.0
        max_losses = max_martingale_losses(start_br, base_bet, limit)
        # Theoretical average loss when a single bust stops at max_losses doublings
        single_cycle_bust_loss = base_bet * (2**max_losses - 1)
        expected_pnl_from_turnover = -wheel.house_edge * out["mean_turnover"]
        total_spins_all += out["total_spins"]
        results.append({
            "key": key,
            "start_bankroll": start_br,
            "table_limit": limit,
            "max_consecutive_losses": max_losses,
            "single_bust_loss": single_cycle_bust_loss,
            "win_rate_pct": round(win_rate * 100.0, 2),
            "bust_rate_pct": round(bust_rate * 100.0, 2),
            "mean_bust_pnl": round(avg_bust_loss, 2),
            "mean_pnl": mean_pnl,
            "mean_turnover": out["mean_turnover"],
            "expected_pnl_from_turnover": round(expected_pnl_from_turnover, 2),
            "edge_gap_dollars": round(mean_pnl - expected_pnl_from_turnover, 2),
            "total_spins": out["total_spins"],
        })
    return {"wheel": wheel.name, "target_profit": target_profit, "base_bet": base_bet, "n_players": n_players, "tiers": results, "total_spins": total_spins_all}


def _downsample_path(path: list[float], n_pts: int = 48) -> list[float]:
    if len(path) <= n_pts:
        return [round(x, 1) for x in path]
    idx = np.linspace(0, len(path) - 1, n_pts).round().astype(int)
    return [round(path[i], 1) for i in idx]


def simulate_double_or_nothing_tournament(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    n_players: int = 20_000,
    start_bankroll: float = 1000.0,
    target_bankroll: float = 2000.0,
    base_bet: float = 10.0,
    table_limit: float = 500.0,
    max_spins_per_player: int = 25_000,
    save_sample_paths: int = 20,
) -> dict:
    """Race 5 roulette strategies trying to turn $1,000 into $2,000 before hitting $0."""
    strategies = ["flat_grinder", "fibonacci", "james_bond", "martingale_capped", "bold_play"]
    results: dict[str, dict] = {}
    sample_paths: dict[str, list[list[float]]] = {}
    total_spins_all = 0
    fib_seq = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]

    p_red = wheel.p_red
    p_jb_high = wheel.p_james_bond_high
    p_jb_line = p_jb_high + wheel.p_james_bond_line
    p_jb_zero = p_jb_line + wheel.p_james_bond_zero

    for strat in strategies:
        wins = 0
        busts = 0
        timeouts = 0
        spins_list = np.empty(n_players, dtype=np.float64)
        turnover_list = np.empty(n_players, dtype=np.float64)
        final_br_list = np.empty(n_players, dtype=np.float64)
        paths: list[list[float]] = []

        if strat == "bold_play":
            # Exact vectorized single spin
            u = rng.random(n_players)
            won = u < p_red
            wins = int(won.sum())
            busts = n_players - wins
            spins_list.fill(1.0)
            turnover_list.fill(start_bankroll)
            final_br_list = np.where(won, target_bankroll, 0.0)
            total_spins_all += n_players
            for i in range(save_sample_paths):
                paths.append([start_bankroll, float(final_br_list[i])])
        elif strat == "flat_grinder":
            # Fast vectorized batched flat-bet simulation
            br = np.full(n_players, start_bankroll, dtype=np.float64)
            wager = np.zeros(n_players, dtype=np.float64)
            spins = np.zeros(n_players, dtype=np.int32)
            active = np.ones(n_players, dtype=bool)
            tracked = [ [start_bankroll] for _ in range(save_sample_paths) ]
            step = 0
            while np.any(active) and step < max_spins_per_player:
                idx = np.flatnonzero(active)
                u = rng.random(idx.size)
                won = u < p_red
                br[idx] += np.where(won, base_bet, -base_bet)
                wager[idx] += base_bet
                spins[idx] += 1
                step += 1
                if step % 20 == 0:
                    for k in range(save_sample_paths):
                        if len(tracked[k]) < 150:
                            tracked[k].append(float(br[k]))
                done = (br[idx] >= target_bankroll) | (br[idx] < base_bet)
                if np.any(done):
                    active[idx[done]] = False
            for k in range(save_sample_paths):
                if tracked[k][-1] != float(br[k]):
                    tracked[k].append(float(br[k]))
                paths.append(_downsample_path(tracked[k], 48))
            wins = int(np.count_nonzero(br >= target_bankroll))
            busts = int(np.count_nonzero(br < base_bet))
            timeouts = n_players - wins - busts
            spins_list = spins.astype(np.float64)
            turnover_list = wager
            final_br_list = br
            total_spins_all += int(spins.sum())
        elif strat == "martingale_capped":
            # Fast vectorized Martingale simulation
            br = np.full(n_players, start_bankroll, dtype=np.float64)
            bet = np.full(n_players, base_bet, dtype=np.float64)
            wager = np.zeros(n_players, dtype=np.float64)
            spins = np.zeros(n_players, dtype=np.int32)
            active = np.ones(n_players, dtype=bool)
            tracked = [ [start_bankroll] for _ in range(save_sample_paths) ]
            step = 0
            while np.any(active) and step < max_spins_per_player:
                idx = np.flatnonzero(active)
                cur_bet = np.minimum(bet[idx], np.minimum(br[idx], table_limit))
                u = rng.random(idx.size)
                won = u < p_red
                br[idx] += np.where(won, cur_bet, -cur_bet)
                wager[idx] += cur_bet
                spins[idx] += 1
                next_bet = np.where(won, base_bet, cur_bet * 2.0)
                # Reset to base_bet if doubling would exceed table limit (standard casino Martingale cap behavior)
                next_bet = np.where(next_bet > table_limit, base_bet, next_bet)
                bet[idx] = next_bet
                step += 1
                if step % 5 == 0:
                    for k in range(save_sample_paths):
                        if len(tracked[k]) < 150:
                            tracked[k].append(float(br[k]))
                done = (br[idx] >= target_bankroll) | (br[idx] < base_bet)
                if np.any(done):
                    active[idx[done]] = False
            for k in range(save_sample_paths):
                if tracked[k][-1] != float(br[k]):
                    tracked[k].append(float(br[k]))
                paths.append(_downsample_path(tracked[k], 48))
            wins = int(np.count_nonzero(br >= target_bankroll))
            busts = int(np.count_nonzero(br < base_bet))
            timeouts = n_players - wins - busts
            spins_list = spins.astype(np.float64)
            turnover_list = wager
            final_br_list = br
            total_spins_all += int(spins.sum())
        elif strat == "fibonacci":
            # Vectorized Fibonacci progression ($10 unit, resets back 2 steps on win)
            br = np.full(n_players, start_bankroll, dtype=np.float64)
            fib_idx = np.zeros(n_players, dtype=np.int32)
            wager = np.zeros(n_players, dtype=np.float64)
            spins = np.zeros(n_players, dtype=np.int32)
            active = np.ones(n_players, dtype=bool)
            fib_arr = np.array(fib_seq, dtype=np.float64) * base_bet
            max_fi = len(fib_arr) - 1
            tracked = [ [start_bankroll] for _ in range(save_sample_paths) ]
            step = 0
            while np.any(active) and step < max_spins_per_player:
                idx = np.flatnonzero(active)
                cur_bet = np.minimum(fib_arr[fib_idx[idx]], np.minimum(br[idx], table_limit))
                u = rng.random(idx.size)
                won = u < p_red
                br[idx] += np.where(won, cur_bet, -cur_bet)
                wager[idx] += cur_bet
                spins[idx] += 1
                new_fi = np.where(won, np.maximum(0, fib_idx[idx] - 2), np.minimum(max_fi, fib_idx[idx] + 1))
                # If capped at table limit on loss, reset
                hit_cap = (~won) & (fib_idx[idx] == max_fi)
                new_fi = np.where(hit_cap, 0, new_fi)
                fib_idx[idx] = new_fi
                step += 1
                if step % 10 == 0:
                    for k in range(save_sample_paths):
                        if len(tracked[k]) < 150:
                            tracked[k].append(float(br[k]))
                done = (br[idx] >= target_bankroll) | (br[idx] < base_bet)
                if np.any(done):
                    active[idx[done]] = False
            for k in range(save_sample_paths):
                if tracked[k][-1] != float(br[k]):
                    tracked[k].append(float(br[k]))
                paths.append(_downsample_path(tracked[k], 48))
            wins = int(np.count_nonzero(br >= target_bankroll))
            busts = int(np.count_nonzero(br < base_bet))
            timeouts = n_players - wins - busts
            spins_list = spins.astype(np.float64)
            turnover_list = wager
            final_br_list = br
            total_spins_all += int(spins.sum())
        elif strat == "james_bond":
            # Classic James Bond $200 spread: $140 High (19-36 -> +$80), $50 Line (13-18 -> +$100), $10 Zero (0 -> +$160), else -$200
            # Scaled proportionally if bankroll < $200 (min unit $20).
            br = np.full(n_players, start_bankroll, dtype=np.float64)
            wager = np.zeros(n_players, dtype=np.float64)
            spins = np.zeros(n_players, dtype=np.int32)
            active = np.ones(n_players, dtype=bool)
            tracked = [ [start_bankroll] for _ in range(save_sample_paths) ]
            step = 0
            while np.any(active) and step < max_spins_per_player:
                idx = np.flatnonzero(active)
                scale = np.minimum(1.0, br[idx] / 200.0)
                cur_bet = 200.0 * scale
                u = rng.random(idx.size)
                delta = np.where(
                    u < p_jb_high,
                    80.0 * scale,
                    np.where(
                        u < p_jb_line,
                        100.0 * scale,
                        np.where(u < p_jb_zero, 160.0 * scale, -200.0 * scale),
                    ),
                )
                br[idx] += delta
                wager[idx] += cur_bet
                spins[idx] += 1
                step += 1
                if step % 2 == 0:
                    for k in range(save_sample_paths):
                        if len(tracked[k]) < 150:
                            tracked[k].append(float(br[k]))
                done = (br[idx] >= target_bankroll) | (br[idx] < 20.0)
                if np.any(done):
                    active[idx[done]] = False
            for k in range(save_sample_paths):
                if tracked[k][-1] != float(br[k]):
                    tracked[k].append(float(br[k]))
                paths.append(_downsample_path(tracked[k], 48))
            wins = int(np.count_nonzero(br >= target_bankroll))
            busts = int(np.count_nonzero(br < 20.0))
            timeouts = n_players - wins - busts
            spins_list = spins.astype(np.float64)
            turnover_list = wager
            final_br_list = br
            total_spins_all += int(spins.sum())

        mean_pnl = float((final_br_list - start_bankroll).mean())
        mean_turnover = float(turnover_list.mean())
        results[strat] = {
            "double_up_pct": round(100.0 * wins / n_players, 2),
            "bust_pct": round(100.0 * busts / n_players, 2),
            "timeout_pct": round(100.0 * timeouts / n_players, 2),
            "mean_spins": round(float(spins_list.mean()), 1),
            "median_spins": round(float(np.median(spins_list)), 1),
            "mean_turnover": round(mean_turnover, 2),
            "mean_pnl": round(mean_pnl, 2),
            "expected_pnl_from_turnover": round(-wheel.house_edge * mean_turnover, 2),
        }
        sample_paths[strat] = paths

    return {
        "wheel": wheel.name,
        "house_edge_pct": round(wheel.house_edge * 100.0, 2),
        "n_players_per_strategy": n_players,
        "start_bankroll": start_bankroll,
        "target_bankroll": target_bankroll,
        "base_bet": base_bet,
        "table_limit": table_limit,
        "analytical_flat_grinder_pct": round(100.0 * gamblers_ruin_prob(100, 200, p_red), 3),
        "analytical_bold_play_pct": round(100.0 * p_red, 2),
        "strategies": results,
        "sample_paths": sample_paths,
        "total_spins": total_spins_all,
    }


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _exact_profit_prob_binomial(n: int, p_win: float) -> float:
    """Exact P(wins > losses) = P(wins > n/2) for flat even-money bets."""
    min_wins = (n // 2) + 1
    if min_wins > n:
        return 0.0
    if n <= 1000:
        # Compute exact binomial tail using log-gamma to avoid overflow
        q = 1.0 - p_win
        lp = math.log(p_win)
        lq = math.log(q)
        lg_n1 = math.lgamma(n + 1)
        total = 0.0
        for k in range(min_wins, n + 1):
            log_pmf = lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
            if log_pmf > -700:
                total += math.exp(log_pmf)
        return total
    # CLT normal approximation with continuity correction (extremely accurate for n > 1000)
    mu = n * p_win
    sigma = math.sqrt(n * p_win * (1.0 - p_win))
    cutoff = (n / 2.0) + 0.5
    return 1.0 - _norm_cdf((cutoff - mu) / sigma)


def simulate_clt_funnel(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    bet_size: float = 10.0,
    n_players: int = 50_000,
    checkpoints: list[int] | None = None,
    n_sample_paths: int = 40,
    traj_horizon: int = 1000,
) -> dict:
    """Simulate the Central Limit Theorem (CLT) & Law of Large Numbers funnel.

    Demonstrates why variance (sigma * sqrt(N)) initially dominates linear house-edge drift
    (-mu * N), giving players ~40% odds of being ahead after 10 spins — and how N growing
    to 10,000 lets the CLT collapse profit odds below 0.5%.
    """
    if checkpoints is None:
        checkpoints = [1, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000]
    p = wheel.p_red
    q = 1.0 - p
    mu_per_spin = (p - q) * bet_size  # negative drift per spin (e.g. -$0.2703 for EU $10 bet)
    sigma_per_spin = 2.0 * bet_size * math.sqrt(p * q)

    max_n = max(checkpoints)
    wins_cum = np.zeros(n_players, dtype=np.int32)
    prev_n = 0
    rows = []
    bell_curves = {}
    bell_targets = {10, 100, 1000, 10000}

    for n in sorted(checkpoints):
        delta_n = n - prev_n
        if delta_n > 0:
            wins_cum += rng.binomial(delta_n, p, size=n_players).astype(np.int32)
            prev_n = n
        net_pnl = (2 * wins_cum - n) * bet_size
        mc_profit_pct = float((net_pnl > 0).mean() * 100.0)
        exact_profit_pct = _exact_profit_prob_binomial(n, p) * 100.0
        mean_pnl = n * mu_per_spin
        std_pnl = math.sqrt(n) * sigma_per_spin
        z_breakeven = (0.0 - mean_pnl) / std_pnl
        rows.append({
            "spins": n,
            "exact_p_profit_pct": round(exact_profit_pct, 3),
            "mc_p_profit_pct": round(mc_profit_pct, 2),
            "mean_pnl": round(mean_pnl, 2),
            "std_dev": round(std_pnl, 2),
            "drift_over_sigma": round(abs(mean_pnl) / std_pnl, 3),
            "cone_plus_2s": round(mean_pnl + 2.0 * std_pnl, 1),
            "cone_minus_2s": round(mean_pnl - 2.0 * std_pnl, 1),
            "z_breakeven": round(z_breakeven, 3),
        })
        if n in bell_targets:
            xs = np.linspace(mean_pnl - 3.6 * std_pnl, mean_pnl + 3.6 * std_pnl, 65)
            ys = np.exp(-0.5 * ((xs - mean_pnl) / std_pnl) ** 2)
            bell_curves[str(n)] = {
                "x": [round(float(v), 1) for v in xs],
                "y": [round(float(v), 4) for v in ys],
                "mean": round(mean_pnl, 2),
                "std": round(std_pnl, 2),
                "p_profit_pct": round(exact_profit_pct, 2),
            }

    # Generate 40 smooth sample trajectories across 0..traj_horizon
    path_steps = 50
    step_size = traj_horizon // path_steps
    paths: list[list[float]] = []
    for _ in range(n_sample_paths):
        increments = (2 * rng.binomial(step_size, p, size=path_steps) - step_size) * bet_size
        cum = np.concatenate(([0.0], np.cumsum(increments)))
        paths.append([round(float(v), 1) for v in cum])

    return {
        "wheel": wheel.name,
        "bet_size": bet_size,
        "n_players": n_players,
        "mu_per_spin": round(mu_per_spin, 4),
        "sigma_per_spin": round(sigma_per_spin, 4),
        "checkpoints": rows,
        "bell_curves": bell_curves,
        "sample_paths_1000": {
            "horizon": traj_horizon,
            "step_size": step_size,
            "paths": paths,
        },
        "total_spins": n_players * max_n,
    }


def simulate_early_exit_window(
    rng: np.random.Generator,
    wheel: WheelSpec = EUROPEAN,
    bet_size: float = 10.0,
    start_bankroll: float = 1000.0,
    n_players: int = 30_000,
    horizons: list[int] | None = None,
) -> dict:
    """Measure the shrinking 'Early Exit' window where players can still leave ahead.

    For each max session length N, reports:
      - P(finish strictly ahead at spin N)
      - P(ever touched +20% / +$200 profit during spins 1..N)
      - P(finish strictly behind)
      - Average net PnL if player stays the full N spins
    """
    if horizons is None:
        horizons = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000]
    p = wheel.p_red
    q = 1.0 - p
    mu = (p - q) * bet_size
    max_h = max(horizons)
    rows = []
    for n in horizons:
        exact_ahead = _exact_profit_prob_binomial(n, p) * 100.0
        wins = rng.binomial(n, p, size=n_players)
        pnl = (2 * wins - n) * bet_size
        mc_ahead = float((pnl > 0).mean() * 100.0)
        rows.append({
            "spins": n,
            "exact_ahead_pct": round(exact_ahead, 2),
            "mc_ahead_pct": round(mc_ahead, 2),
            "behind_pct": round(100.0 - exact_ahead, 2),
            "expected_pnl": round(n * mu, 2),
            "expected_loss_pct_of_stack": round(100.0 * abs(n * mu) / start_bankroll, 2),
        })
    return {
        "wheel": wheel.name,
        "bet_size": bet_size,
        "start_bankroll": start_bankroll,
        "n_players": n_players,
        "horizons": rows,
        "total_spins": n_players * max_h,
    }
