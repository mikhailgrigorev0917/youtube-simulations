"""Core Axelrod Iterated Prisoner's Dilemma tournament & evolutionary simulator for ep29."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# Payoffs: C = 0 (Cooperate), D = 1 (Defect)
PAYOFF = {
    (0, 0): (3, 3),
    (0, 1): (0, 5),
    (1, 0): (5, 0),
    (1, 1): (1, 1),
}

STRATEGIES = [
    ("tit_for_tat", "Tit-for-Tat", "nice"),
    ("generous_tft", "Generous TFT", "nice"),
    ("tit_for_two_tats", "Tit-for-2-Tats", "nice"),
    ("pavlov", "Pavlov (WSLS)", "nice"),
    ("grim_trigger", "Grim Trigger", "nice"),
    ("always_cooperate", "Always Cooperate", "nice"),
    ("gradual", "Gradual", "nice"),
    ("always_defect", "Always Defect", "nasty"),
    ("suspicious_tft", "Suspicious TFT", "nasty"),
    ("joss", "Joss (Sneaky)", "nasty"),
    ("tester", "Tester", "nasty"),
    ("random", "Random", "chaotic"),
]


class StrategyState:
    def __init__(self, key: str, rng: np.random.Generator):
        self.key = key
        self.rng = rng
        self.my_hist: List[int] = []
        self.opp_hist: List[int] = []
        self.grim_angry = False
        self.gradual_punish = 0
        self.gradual_calm = 0
        self.gradual_defections = 0
        self.tester_mode = "probe"

    def move(self) -> int:
        k = self.key
        t = len(self.my_hist)
        opp_last = self.opp_hist[-1] if t > 0 else 0
        my_last = self.my_hist[-1] if t > 0 else 0

        if k == "always_cooperate":
            return 0
        if k == "always_defect":
            return 1
        if k == "random":
            return 1 if self.rng.random() < 0.5 else 0
        if k == "tit_for_tat":
            return 0 if t == 0 else opp_last
        if k == "suspicious_tft":
            return 1 if t == 0 else opp_last
        if k == "generous_tft":
            if t == 0 or opp_last == 0:
                return 0
            # Forgive 10% of defections
            return 0 if self.rng.random() < 0.10 else 1
        if k == "tit_for_two_tats":
            if t >= 2 and self.opp_hist[-1] == 1 and self.opp_hist[-2] == 1:
                return 1
            return 0
        if k == "pavlov":
            if t == 0:
                return 0
            # Win-Stay, Lose-Shift: cooperate if both matched last round
            return 0 if my_last == opp_last else 1
        if k == "grim_trigger":
            if opp_last == 1 and t > 0:
                self.grim_angry = True
            return 1 if self.grim_angry else 0
        if k == "joss":
            if t == 0:
                return 0
            if opp_last == 1:
                return 1
            # 10% sneaky defection even after cooperation
            return 1 if self.rng.random() < 0.10 else 0
        if k == "gradual":
            if self.gradual_punish > 0:
                self.gradual_punish -= 1
                return 1
            if self.gradual_calm > 0:
                self.gradual_calm -= 1
                return 0
            if t > 0 and opp_last == 1:
                self.gradual_defections += 1
                self.gradual_punish = self.gradual_defections - 1
                self.gradual_calm = 2
                return 1
            return 0
        if k == "tester":
            if t == 0:
                return 1
            if t == 1:
                if opp_last == 1:
                    self.tester_mode = "tft"
                else:
                    self.tester_mode = "exploit"
                return 0
            if self.tester_mode == "tft":
                return opp_last
            return 1 if t % 2 == 0 else 0
        return 0

    def record(self, my_action: int, opp_action: int) -> None:
        self.my_hist.append(my_action)
        self.opp_hist.append(opp_action)


def play_match(
    key_a: str,
    key_b: str,
    rounds: int = 200,
    noise: float = 0.0,
    seed: int = 0,
) -> Tuple[float, float]:
    """Play one iterated match with optional symmetric communication noise."""
    rng = np.random.default_rng(seed)
    sa = StrategyState(key_a, rng)
    sb = StrategyState(key_b, rng)
    score_a = 0
    score_b = 0
    for _ in range(rounds):
        ma = sa.move()
        mb = sb.move()
        # Apply execution/communication noise
        if noise > 0.0:
            if rng.random() < noise:
                ma = 1 - ma
            if rng.random() < noise:
                mb = 1 - mb
        pa, pb = PAYOFF[(ma, mb)]
        score_a += pa
        score_b += pb
        sa.record(ma, mb)
        sb.record(mb, ma)
    return score_a / rounds, score_b / rounds


def build_payoff_matrix(
    rounds: int = 200,
    noise: float = 0.0,
    repeats: int = 12,
    base_seed: int = 2029,
) -> np.ndarray:
    """Return N x N matrix of average payoff per round for row vs col."""
    n = len(STRATEGIES)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            ka = STRATEGIES[i][0]
            kb = STRATEGIES[j][0]
            sa_sum = 0.0
            sb_sum = 0.0
            for r in range(repeats):
                pa, pb = play_match(ka, kb, rounds=rounds, noise=noise, seed=base_seed + i * 1000 + j * 37 + r)
                sa_sum += pa
                sb_sum += pb
            mat[i, j] = sa_sum / repeats
            mat[j, i] = sb_sum / repeats
    return mat


def evolve_replicator(
    payoff_mat: np.ndarray,
    generations: int = 200,
    init_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Discrete-time replicator dynamics: returns (generations + 1, N) population shares."""
    n = payoff_mat.shape[0]
    if init_weights is None:
        w = np.ones(n, dtype=np.float64) / n
    else:
        w = np.asarray(init_weights, dtype=np.float64)
        w = w / np.sum(w)
    history = np.zeros((generations + 1, n), dtype=np.float64)
    history[0] = w
    for g in range(1, generations + 1):
        fitness = payoff_mat @ w
        avg_fit = float(np.dot(w, fitness))
        if avg_fit <= 1e-12:
            history[g] = w
            continue
        w = w * (fitness / avg_fit)
        w = np.maximum(w, 0.0)
        w = w / np.sum(w)
        history[g] = w
    return history
