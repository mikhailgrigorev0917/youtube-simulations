"""Run all simulations for ep28-fake-randomness and export data/results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
EP_DIR = SIM_DIR.parent
DATA_DIR = EP_DIR / "data"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from simulator import (  # noqa: E402
    alternation_rate,
    find_interactive_pair,
    generate_human_fake,
    log_likelihood_ratio_human_vs_fair,
    max_run_length,
    simulate_2d_clustering,
    simulate_spotify_shuffle,
)
from llm_experiment import run_llm_randomness_benchmark  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    n_seqs = 10_000
    n_flips = 100
    rng = np.random.default_rng(20281228)

    print("[1/5] Simulating 10,000 true random vs 10,000 human-fake 100-flip sequences...", flush=True)
    real_max_runs = np.zeros(n_seqs, dtype=np.int32)
    fake_max_runs = np.zeros(n_seqs, dtype=np.int32)
    real_alts = np.zeros(n_seqs, dtype=np.float64)
    fake_alts = np.zeros(n_seqs, dtype=np.float64)

    real_seqs = (rng.random((n_seqs, n_flips)) < 0.5).astype(np.int8)
    fake_seqs = np.zeros((n_seqs, n_flips), dtype=np.int8)

    for i in range(n_seqs):
        r = real_seqs[i]
        f = generate_human_fake(rng, n_flips, alt_prob=0.61, hard_cap_run=3)
        fake_seqs[i] = f
        real_max_runs[i] = max_run_length(r)
        fake_max_runs[i] = max_run_length(f)
        real_alts[i] = alternation_rate(r)
        fake_alts[i] = alternation_rate(f)

    pct_real_run_ge_6 = float(np.mean(real_max_runs >= 6)) * 100.0
    pct_real_run_ge_7 = float(np.mean(real_max_runs >= 7)) * 100.0
    pct_fake_run_ge_6 = float(np.mean(fake_max_runs >= 6)) * 100.0

    # Distribution histogram of max run length 1..14
    max_run_hist = []
    for k in range(2, 14):
        max_run_hist.append(
            {
                "run_len": k,
                "true_random_pct": round(float(np.mean(real_max_runs == k)) * 100.0, 2),
                "human_fake_pct": round(float(np.mean(fake_max_runs == k)) * 100.0, 2),
            }
        )

    print("[2/5] Computing detector accuracy curve across 156 flip counts (k=5..160)...", flush=True)
    # Pre-generate 2,000 longer sequences of length 160 for fast prefix evaluation
    eval_n = 2_000
    eval_real = (rng.random((eval_n, 160)) < 0.5).astype(np.int8)
    eval_fake = np.array([generate_human_fake(rng, 160, alt_prob=0.61, hard_cap_run=3) for _ in range(eval_n)], dtype=np.int8)

    detector_curve = []
    acc_at_12 = 0.0
    acc_at_20 = 0.0
    acc_at_50 = 0.0
    acc_at_100 = 0.0
    for k in range(5, 161):
        correct = 0
        for i in range(eval_n):
            if log_likelihood_ratio_human_vs_fair(eval_real[i, :k]) <= 0.0:
                correct += 1
            if log_likelihood_ratio_human_vs_fair(eval_fake[i, :k]) > 0.0:
                correct += 1
        acc = correct / (2.0 * eval_n) * 100.0
        detector_curve.append({"flips": k, "accuracy_pct": round(acc, 2)})
        if k == 12:
            acc_at_12 = acc
        elif k == 20:
            acc_at_20 = acc
        elif k == 50:
            acc_at_50 = acc
        elif k == 100:
            acc_at_100 = acc

    print(
        f"    Detector acc: 12 flips={acc_at_12:.1f}% | 20={acc_at_20:.1f}% | 50={acc_at_50:.1f}% | 100={acc_at_100:.1f}%",
        flush=True,
    )

    print("[3/5] Generating interactive 30-flip pair (A vs B)...", flush=True)
    pair = find_interactive_pair(n_flips=30, start_seed=100)

    print("[4/6] Running Midpoint Twist: Spotify shuffle & 2D spatial clustering...", flush=True)
    spotify = simulate_spotify_shuffle(n_trials=10_000, n_songs=100, n_artists=10)
    clusters_2d = simulate_2d_clustering(n_points=120)

    print("[5/6] Running LLM 1-100 randomness benchmark (live Gemini API or calibrated softmax)...", flush=True)
    llm_bench = run_llm_randomness_benchmark()
    print(
        f"    LLM mode={llm_bench['mode']} | top=#{llm_bench['top_number']} ({llm_bench['top_number_pct']}%) "
        f"| entropy: uniform={llm_bench['entropy_bits']['true_uniform']}, human={llm_bench['entropy_bits']['human']}, llm={llm_bench['entropy_bits']['llm']}",
        flush=True,
    )

    # Also build alternation curve across 151 bins from 0.25..0.85 for smooth visualization
    bins = np.linspace(0.25, 0.85, 151)
    true_kde_like = []
    human_kde_like = []
    mu_r, sd_r = float(np.mean(real_alts)), float(np.std(real_alts))
    mu_f, sd_f = float(np.mean(fake_alts)), float(np.std(fake_alts))
    for b in bins:
        xr = (b - mu_r) / max(sd_r, 1e-6)
        xf = (b - mu_f) / max(sd_f, 1e-6)
        true_kde_like.append(round(float(np.exp(-0.5 * xr * xr)), 4))
        human_kde_like.append(round(float(np.exp(-0.5 * xf * xf)), 4))

    results = {
        "meta": {
            "episode": "ep28-fake-randomness",
            "title": "Your Brain Can't Be Random",
            "n_sequences": n_seqs,
            "n_flips_per_seq": n_flips,
            "human_alt_prob": 0.61,
        },
        "summary": {
            "true_random_pct_run_ge_6": round(pct_real_run_ge_6, 2),
            "true_random_pct_run_ge_7": round(pct_real_run_ge_7, 2),
            "human_fake_pct_run_ge_6": round(pct_fake_run_ge_6, 2),
            "true_random_avg_max_run": round(float(np.mean(real_max_runs)), 2),
            "human_fake_avg_max_run": round(float(np.mean(fake_max_runs)), 2),
            "true_random_mean_alt_pct": round(float(np.mean(real_alts)) * 100.0, 2),
            "human_fake_mean_alt_pct": round(float(np.mean(fake_alts)) * 100.0, 2),
            "detector_acc_12_flips": round(acc_at_12, 2),
            "detector_acc_20_flips": round(acc_at_20, 2),
            "detector_acc_50_flips": round(acc_at_50, 2),
            "detector_acc_100_flips": round(acc_at_100, 2),
        },
        "max_run_histogram": max_run_hist,
        "alternation_curve": {
            "x_pct": [round(float(b * 100.0), 2) for b in bins],
            "true_random": true_kde_like,
            "human_fake": human_kde_like,
        },
        "detector_curve": detector_curve,
        "interactive_pair": pair,
        "spotify_shuffle": spotify,
        "clusters_2d": clusters_2d,
        "llm_randomness": llm_bench,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[6/6] DONE -> {out} ({out.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
