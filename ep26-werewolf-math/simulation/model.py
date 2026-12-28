"""Exact DP & Fast Monte Carlo Simulation Engine for Werewolf / Mafia (ep26).

Ruleset (Ultimate Werewolf / Classic Mafia):
- Win conditions:
    * Village wins when w == 0 (all werewolves eliminated).
    * Werewolves win when w >= v (wolves equal or outnumber villagers).
- Turn order (Day 1 starts first; nobody dies on Night 0):
    * Day: Village either votes to eliminate 1 player (card flipped face-up) or skips.
    * Night: Surviving werewolves eliminate 1 villager (cannot target themselves).
- Special roles (Monte Carlo modes):
    * Dumb Seer: investigates 1 unchecked player each night; reveals on wolf hit.
    * Full-Memory Seer: tracks all cleared villagers AND wolves; reveals when finding a wolf,
      when targeted/voted, or at critical threshold, narrowing the vote pool to unchecked players.
    * Wolf Counter-Claim: when the real Seer reveals, one living wolf immediately counter-claims;
      village flips a coin to eliminate one claimant; next day, after the flipped card proves who lied,
      village eliminates the other (unless wolves already reached parity).
    * Doctor: protects 1 player each night (cannot protect same player two nights in a row).
      If protected player == wolf target, nobody dies that night.
    * Lie-Detection Multiplier (k): relative weight on picking a wolf during unguided Day votes.
      k = 1.0 is pure random guessing; k > 1.0 models human social reads.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np


def _day_always_vote_fn():
    @lru_cache(maxsize=None)
    def day(v: int, w: int) -> float:
        if w <= 0:
            return 1.0
        if w >= v:
            return 0.0
        n = v + w
        # Random elimination during Day
        p_hit_wolf = (w / n) * night(v, w - 1)
        p_hit_vil = (v / n) * night(v - 1, w)
        return p_hit_wolf + p_hit_vil

    @lru_cache(maxsize=None)
    def night(v: int, w: int) -> float:
        if w <= 0:
            return 1.0
        if w >= v:
            return 0.0
        # Wolves kill 1 villager
        return day(v - 1, w)

    return day, night


def _day_optimal_skip_fn():
    @lru_cache(maxsize=None)
    def day(v: int, w: int) -> float:
        if w <= 0:
            return 1.0
        if w >= v:
            return 0.0
        n = v + w
        p_vote = (w / n) * night(v, w - 1) + (v / n) * night(v - 1, w)
        p_skip = night(v, w)
        return max(p_vote, p_skip)

    @lru_cache(maxsize=None)
    def night(v: int, w: int) -> float:
        if w <= 0:
            return 1.0
        if w >= v:
            return 0.0
        return day(v - 1, w)

    @lru_cache(maxsize=None)
    def should_skip(v: int, w: int) -> bool:
        if w <= 0 or w >= v:
            return False
        n = v + w
        p_vote = (w / n) * night(v, w - 1) + (v / n) * night(v - 1, w)
        p_skip = night(v, w)
        return p_skip > p_vote + 1e-12

    return day, night, should_skip


def solve_no_roles_dp(n_players: int, n_wolves: int, optimal_skip: bool = False) -> dict:
    """Exact DP village & werewolf win probabilities for Day-1 start, no roles."""
    v = n_players - n_wolves
    w = n_wolves
    if optimal_skip:
        day, _, should_skip = _day_optimal_skip_fn()
        p_vil = day(v, w)
        skip_d1 = should_skip(v, w)
    else:
        day, _ = _day_always_vote_fn()
        p_vil = day(v, w)
        skip_d1 = False
    return {
        "n_players": n_players,
        "n_wolves": n_wolves,
        "n_villagers": v,
        "optimal_skip": optimal_skip,
        "skip_day1": skip_d1,
        "village_win_prob": float(p_vil),
        "wolf_win_prob": float(1.0 - p_vil),
    }


def solve_no_roles_table_sweep(n_min: int = 6, n_max: int = 30) -> list[dict]:
    """Compute exact DP curves and optimal wolf count w*(N) across table sizes."""
    day_vote, _ = _day_always_vote_fn()
    day_opt, _, should_skip = _day_optimal_skip_fn()
    rows = []
    for n in range(n_min, n_max + 1):
        best_w = 1
        best_diff = 1.0
        w_probs = []
        for w in range(1, min(8, n // 2 + 1)):
            v = n - w
            pv_always = day_vote(v, w)
            pv_opt = day_opt(v, w)
            w_probs.append({
                "w": w,
                "village_win_always_vote": round(pv_always, 6),
                "wolf_win_always_vote": round(1.0 - pv_always, 6),
                "village_win_optimal_skip": round(pv_opt, 6),
                "wolf_win_optimal_skip": round(1.0 - pv_opt, 6),
                "skip_day1": should_skip(v, w),
            })
            diff = abs(pv_opt - 0.5)
            if diff < best_diff:
                best_diff = diff
                best_w = w
        rows.append({
            "n_players": n,
            "is_even": (n % 2 == 0),
            "fair_w_opt_skip": best_w,
            "sqrt_n_approx": round(n ** 0.5, 3),
            "setups": w_probs,
        })
    return rows


def simulate_games(
    n_games: int,
    n_players: int,
    n_wolves: int,
    *,
    optimal_skip: bool = True,
    seer_mode: str = "none",  # "none" | "dumb" | "full_memory" | "full_memory_counterclaim"
    doctor_enabled: bool = False,
    lie_detect_k: float = 1.0,
    seed: int = 20261226,
) -> dict:
    """Fast seeded Monte Carlo simulator supporting Seer, Counter-Claim, Doctor, and human reads."""
    rng = np.random.default_rng(seed)
    village_wins = 0
    wolf_wins = 0
    total_days = 0
    seer_reveals = 0
    doctor_saves = 0

    for _ in range(n_games):
        # State counts:
        # wolves alive = w
        # villagers alive (excluding seer/doctor if tracked) = v_plain
        #Track individual slots only for seer/doctor simplicity via fast counts + flags
        w = n_wolves
        v = n_players - n_wolves
        has_seer = seer_mode != "none"
        seer_alive = has_seer
        seer_revealed = False
        has_doc = doctor_enabled
        doc_alive = has_doc
        doc_last_target = -1  # -1 none, 0 doc, 1 seer, 2 cleared_vil, 3 unknown_vil, 4 wolf

        # Knowledge pools (for Seer)
        known_wolves_found = 0      # discovered by Seer (still alive)
        known_cleared_vil = 0       # non-seer villagers cleared by Seer (still alive)
        # In counterclaim mode: 1 real seer + 1 fake wolf seer locked in duel
        counterclaim_active = False
        counterclaim_wolf_alive = False
        # Track if seer has revealed and village knows safe list
        village_knows_seer_id = False
        village_knows_cleared = 0
        village_knows_wolves = 0

        day_num = 0
        while True:
            if w <= 0:
                village_wins += 1
                total_days += day_num
                break
            if w >= v:
                wolf_wins += 1
                total_days += day_num
                break

            day_num += 1

            # --- DAY PHASE ---
            # 1) Resolve ongoing Seer vs Fake-Seer counter-claim execution
            if counterclaim_active:
                counterclaim_active = False
                if seer_alive and counterclaim_wolf_alive:
                    # Village flips a coin between real seer and fake wolf
                    if rng.random() < 0.5:
                        # Lynched the real Seer -> card flips Town -> next day wolf is doomed!
                        seer_alive = False
                        v -= 1
                        # Village now knows counterclaimer is 100% wolf!
                        village_knows_wolves = max(village_knows_wolves, 1)
                        village_knows_cleared = known_cleared_vil
                    else:
                        # Lynched the fake wolf immediately!
                        w -= 1
                        counterclaim_wolf_alive = False
                        village_knows_seer_id = True
                        village_knows_cleared = known_cleared_vil
                        village_knows_wolves = max(0, known_wolves_found - 1)
                elif counterclaim_wolf_alive:
                    # Real seer died at night -> village executes fake wolf
                    w -= 1
                    counterclaim_wolf_alive = False
                    village_knows_cleared = known_cleared_vil
                    village_knows_wolves = max(0, known_wolves_found - 1)
                elif seer_alive:
                    # Only real seer remains
                    village_knows_seer_id = True
                    village_knows_cleared = known_cleared_vil
                    village_knows_wolves = known_wolves_found
                else:
                    # Fallback normal vote
                    pass
            elif village_knows_wolves > 0:
                # Execute a confirmed wolf immediately
                w -= 1
                village_knows_wolves -= 1
                known_wolves_found = max(0, known_wolves_found - 1)
            else:
                # Should Seer proactively reveal now?
                if seer_alive and not seer_revealed and known_wolves_found > 0:
                    seer_revealed = True
                    seer_reveals += 1
                    if seer_mode == "dumb":
                        # 1-for-1 trade: reveals wolf and village executes immediately today (no cleared list)
                        village_knows_seer_id = True
                        w -= 1
                        known_wolves_found = max(0, known_wolves_found - 1)
                        village_knows_wolves = known_wolves_found
                        village_knows_cleared = 0
                    elif seer_mode == "full_memory":
                        # Full-Memory Seer executes wolf immediately AND shares every cleared villager
                        village_knows_seer_id = True
                        w -= 1
                        known_wolves_found = max(0, known_wolves_found - 1)
                        village_knows_wolves = known_wolves_found
                        village_knows_cleared = known_cleared_vil
                    elif seer_mode == "full_memory_counterclaim":
                        if w >= 1:
                            # Wolf counter-claims -> 50/50 coin flip on which claimant dies today.
                            # Note: real Seer's cleared list is NOT trusted until the flip proves who lied!
                            if rng.random() < 0.5:
                                # Lynched real Seer -> card flips Town -> liar wolf dies tomorrow (and Seer is gone!)
                                seer_alive = False
                                v -= 1
                                village_knows_wolves = 1
                                village_knows_cleared = known_cleared_vil
                            else:
                                # Lynched fake wolf immediately -> real Seer is 100% confirmed & shares clears!
                                w -= 1
                                village_knows_seer_id = True
                                village_knows_cleared = known_cleared_vil
                                village_knows_wolves = max(0, known_wolves_found - 1)
                        else:
                            village_knows_seer_id = True
                            w -= 1
                            known_wolves_found = max(0, known_wolves_found - 1)
                            village_knows_wolves = known_wolves_found
                            village_knows_cleared = known_cleared_vil
                else:
                    # Normal Day vote (with optional parity skip when no known wolf)
                    n_alive = v + w
                    # Determine whether village skips on even tables (optimal parity)
                    do_skip = optimal_skip and (n_alive % 2 == 0) and (village_knows_wolves == 0) and (v - w >= 2)
                    if not do_skip:
                        # Restrict candidate pool to unchecked/suspect players if village trusts Seer's clears
                        safe_v = min(v - (1 if (seer_alive and village_knows_seer_id) else 0), village_knows_cleared)
                        seer_safe = 1 if (seer_alive and village_knows_seer_id) else 0
                        suspect_v = max(0, v - safe_v - seer_safe)
                        suspect_w = w
                        if suspect_v + suspect_w == 0:
                            # Everyone remaining is checked -> only wolves left (handled above)
                            suspect_v = v
                        # Weighted random pick with human lie detection factor k
                        denom = suspect_v + lie_detect_k * suspect_w
                        p_wolf = (lie_detect_k * suspect_w) / denom
                        if rng.random() < p_wolf:
                            w -= 1
                            if known_wolves_found > 0:
                                known_wolves_found -= 1
                        else:
                            # Eliminated a suspect villager
                            v -= 1
                            # Check if we accidentally lynched hidden Seer or Doctor
                            if seer_alive and not village_knows_seer_id:
                                if rng.random() < (1.0 / max(1, suspect_v)):
                                    seer_alive = False
                            elif doc_alive:
                                if rng.random() < (1.0 / max(1, suspect_v - (1 if (seer_alive and not village_knows_seer_id) else 0))):
                                    doc_alive = False

            # Check win after Day
            if w <= 0:
                village_wins += 1
                total_days += day_num
                break
            if w >= v:
                wolf_wins += 1
                total_days += day_num
                break

            # --- NIGHT PHASE ---
            # 1) Wolves choose target (if Seer is revealed and Doctor exists, wolves still threaten Seer)
            if seer_alive and village_knows_seer_id:
                wolf_target_type = 1  # Seer
            elif doc_alive and v > 1 and rng.random() < (1.0 / v):
                wolf_target_type = 0  # Doctor
            elif known_cleared_vil > 0 and rng.random() < (known_cleared_vil / max(1, v)):
                wolf_target_type = 2  # Cleared villager
            else:
                wolf_target_type = 3  # Unknown villager

            # 2) Doctor chooses protection target (cannot repeat same slot consecutively; only targets alive villagers/self)
            saved = False
            if doc_alive:
                if seer_alive and village_knows_seer_id and doc_last_target != 1:
                    doc_target = 1  # Smart Doctor guards revealed Seer
                else:
                    # Pick uniformly among valid alive village slots (doc, revealed/hidden seer, cleared, unknown)
                    pool = []
                    if doc_last_target != 0:
                        pool.append((0, 1))
                    if known_cleared_vil > 0:
                        pool.append((2, known_cleared_vil))
                    unk_count = max(1, v - known_cleared_vil - (1 if (seer_alive and village_knows_seer_id) else 0) - 1)
                    pool.append((3, unk_count))
                    total_w = sum(cnt for _, cnt in pool)
                    r = rng.random() * total_w
                    acc = 0.0
                    doc_target = 3
                    for t_id, cnt in pool:
                        acc += cnt
                        if r <= acc:
                            doc_target = t_id
                            break
                doc_last_target = doc_target
                if doc_target == wolf_target_type:
                    if wolf_target_type in (0, 1):
                        saved = True
                    elif wolf_target_type == 2 and rng.random() < (1.0 / max(1, known_cleared_vil)):
                        saved = True
                    elif wolf_target_type == 3:
                        unk = max(1, v - known_cleared_vil - (1 if (seer_alive and village_knows_seer_id) else 0) - 1)
                        if rng.random() < (1.0 / unk):
                            saved = True

            if saved:
                doctor_saves += 1
            else:
                v -= 1
                if wolf_target_type == 1:
                    seer_alive = False
                elif wolf_target_type == 0:
                    doc_alive = False
                elif wolf_target_type == 2 and known_cleared_vil > 0:
                    known_cleared_vil -= 1
                    village_knows_cleared = max(0, village_knows_cleared - 1)

            # 3) Seer investigates an unchecked alive player (after surviving night kill)
            if seer_alive and v > 0 and w > 0:
                unchecked_w = max(0, w - known_wolves_found)
                unchecked_v = max(0, v - 1 - known_cleared_vil)
                total_unchecked = unchecked_w + unchecked_v
                if total_unchecked > 0:
                    if rng.random() < (unchecked_w / total_unchecked):
                        known_wolves_found += 1
                        if village_knows_seer_id:
                            village_knows_wolves += 1
                    else:
                        known_cleared_vil += 1
                        if village_knows_seer_id:
                            village_knows_cleared += 1

    return {
        "n_games": n_games,
        "n_players": n_players,
        "n_wolves": n_wolves,
        "optimal_skip": optimal_skip,
        "seer_mode": seer_mode,
        "doctor_enabled": doctor_enabled,
        "lie_detect_k": lie_detect_k,
        "village_win_prob": round(village_wins / n_games, 5),
        "wolf_win_prob": round(wolf_wins / n_games, 5),
        "avg_days": round(total_days / n_games, 3),
        "seer_reveal_rate": round(seer_reveals / n_games, 4),
        "doctor_saves_per_game": round(doctor_saves / n_games, 4),
    }
