"""Core simulation for ep28-fake-randomness.

Compares true i.i.d. Bernoulli(0.5) coin sequences against empirically calibrated
human fake-random sequences (higher alternation rate, suppressed long streaks),
plus 2D spatial clustering (Poisson vs repelled) and playlist shuffle clumps.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def max_run_length(seq: np.ndarray) -> int:
    """Return longest contiguous run of identical bits in a 1D binary array."""
    if len(seq) == 0:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def alternation_rate(seq: np.ndarray) -> float:
    """Fraction of adjacent flips that switch outcome (H->T or T->H)."""
    if len(seq) < 2:
        return 0.0
    return float(np.mean(seq[1:] != seq[:-1]))


def generate_human_fake(
    rng: np.random.Generator,
    n_flips: int,
    alt_prob: float = 0.61,
    hard_cap_run: int = 3,
    soft_revert_run: int = 3,
) -> np.ndarray:
    """Generate a human-like fake coin sequence.

    Empirical literature (Bar-Hillel & Wagenaar, Nickerson) shows humans alternate
    ~60-62% of the time instead of 50%, and strongly suppress streaks >= 4.
    """
    seq = np.zeros(n_flips, dtype=np.int8)
    seq[0] = int(rng.random() < 0.5)
    run = 1
    for i in range(1, n_flips):
        if run >= hard_cap_run and rng.random() < 0.92:
            seq[i] = 1 - seq[i - 1]
        elif run >= soft_revert_run and rng.random() < 0.85:
            seq[i] = 1 - seq[i - 1]
        elif rng.random() < alt_prob:
            seq[i] = 1 - seq[i - 1]
        else:
            seq[i] = seq[i - 1]
        run = run + 1 if seq[i] == seq[i - 1] else 1
    return seq


def log_likelihood_ratio_human_vs_fair(seq: np.ndarray, p_alt_human: float = 0.61) -> float:
    """Simple Markov(1) log-likelihood ratio for Human fake vs Fair coin.
    Positive score -> looks human-fake; Negative score -> looks fair/real.
    """
    if len(seq) < 2:
        return 0.0
    n_trans = len(seq) - 1
    k_alt = int(np.sum(seq[1:] != seq[:-1]))
    k_same = n_trans - k_alt
    llr = k_alt * math.log(p_alt_human / 0.5) + k_same * math.log((1.0 - p_alt_human) / 0.5)
    # Add streak penalty: true random occasionally gets runs >= 5
    mr = max_run_length(seq)
    if mr >= 5:
        llr -= 0.75 * (mr - 4)
    return llr


def find_interactive_pair(n_flips: int = 30, start_seed: int = 42) -> Dict:
    """Find a vivid 30-flip pair:
    - Real fair coin sequence with ~50% heads and a natural 6-in-a-row streak
    - Human fake sequence with ~50% heads, max streak <= 3, high alternation
    """
    real_pick = None
    fake_pick = None
    for seed in range(start_seed, start_seed + 5000):
        rng = np.random.default_rng(seed)
        if real_pick is None:
            r = (rng.random(n_flips) < 0.5).astype(np.int8)
            heads = int(np.sum(r))
            mr = max_run_length(r)
            if 14 <= heads <= 16 and mr == 6:
                real_pick = (seed, r)
        if fake_pick is None:
            f = generate_human_fake(rng, n_flips, alt_prob=0.63, hard_cap_run=3)
            heads = int(np.sum(f))
            mr = max_run_length(f)
            alt = alternation_rate(f)
            if 14 <= heads <= 16 and mr <= 3 and alt >= 0.62:
                fake_pick = (seed, f)
        if real_pick is not None and fake_pick is not None:
            break
    if real_pick is None or fake_pick is None:
        raise RuntimeError("Could not locate clean interactive pair.")

    r_seed, r_seq = real_pick
    f_seed, f_seq = fake_pick
    return {
        "n_flips": n_flips,
        "real": {
            "seed": r_seed,
            "string": "".join("H" if x else "T" for x in r_seq),
            "bits": [int(x) for x in r_seq],
            "heads_count": int(np.sum(r_seq)),
            "max_run": max_run_length(r_seq),
            "alternation_pct": round(alternation_rate(r_seq) * 100.0, 1),
        },
        "human_fake": {
            "seed": f_seed,
            "string": "".join("H" if x else "T" for x in f_seq),
            "bits": [int(x) for x in f_seq],
            "heads_count": int(np.sum(f_seq)),
            "max_run": max_run_length(f_seq),
            "alternation_pct": round(alternation_rate(f_seq) * 100.0, 1),
        },
    }


def simulate_spotify_shuffle(n_trials: int = 10_000, n_songs: int = 100, n_artists: int = 10, seed: int = 999) -> Dict:
    """Compare true Fisher-Yates shuffle against balanced spread on 100 songs (10 artists x 10 songs)."""
    rng = np.random.default_rng(seed)
    base = np.repeat(np.arange(n_artists), n_songs // n_artists)
    back_to_back_counts = np.zeros(n_trials, dtype=np.int32)
    has_triple = 0
    for i in range(n_trials):
        perm = rng.permutation(base)
        b2b = int(np.sum(perm[1:] == perm[:-1]))
        back_to_back_counts[i] = b2b
        # Check for 3 same-artist songs in a row
        if n_songs >= 3 and np.any((perm[2:] == perm[1:-1]) & (perm[1:-1] == perm[:-2])):
            has_triple += 1
    return {
        "n_trials": n_trials,
        "n_songs": n_songs,
        "n_artists": n_artists,
        "pct_with_back_to_back": round(float(np.mean(back_to_back_counts > 0)) * 100.0, 2),
        "avg_back_to_back_per_shuffle": round(float(np.mean(back_to_back_counts)), 2),
        "pct_with_triple_same_artist": round(has_triple / n_trials * 100.0, 2),
        "max_back_to_back_seen": int(np.max(back_to_back_counts)),
    }


def simulate_2d_clustering(n_points: int = 120, seed: int = 2028) -> Dict:
    """Generate true uniform Poisson 2D dots vs human-like minimum-spaced dots."""
    rng = np.random.default_rng(seed)
    true_pts = rng.random((n_points, 2))

    # Repelled / blue-noise style human dots (reject if closer than d_min)
    fake_pts: List[List[float]] = []
    d_min = 0.068
    attempts = 0
    while len(fake_pts) < n_points and attempts < 200_000:
        attempts += 1
        cand = rng.random(2)
        if not fake_pts:
            fake_pts.append([float(cand[0]), float(cand[1])])
            continue
        arr = np.asarray(fake_pts)
        dists = np.sqrt(np.sum((arr - cand) ** 2, axis=1))
        if float(np.min(dists)) >= d_min:
            fake_pts.append([float(cand[0]), float(cand[1])])
    fake_arr = np.asarray(fake_pts)

    def nn_distances(pts: np.ndarray) -> np.ndarray:
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        np.fill_diagonal(dist, np.inf)
        return np.min(dist, axis=1)

    nn_true = nn_distances(true_pts)
    nn_fake = nn_distances(fake_arr)

    return {
        "n_points": n_points,
        "true_random_mean_nn": round(float(np.mean(nn_true)), 4),
        "human_spaced_mean_nn": round(float(np.mean(nn_fake)), 4),
        "true_random_min_nn": round(float(np.min(nn_true)), 4),
        "human_spaced_min_nn": round(float(np.min(nn_fake)), 4),
        "true_points": [[round(float(x), 4), round(float(y), 4)] for x, y in true_pts],
        "human_points": [[round(float(x), 4), round(float(y), 4)] for x, y in fake_arr],
    }
