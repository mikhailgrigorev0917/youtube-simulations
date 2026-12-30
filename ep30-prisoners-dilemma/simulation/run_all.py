"""Run all simulations for ep29-prisoners-dilemma and export data/results.json."""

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
    STRATEGIES,
    build_payoff_matrix,
    evolve_replicator,
    play_match,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    keys = [s[0] for s in STRATEGIES]
    labels = {s[0]: s[1] for s in STRATEGIES}
    groups = {s[0]: s[2] for s in STRATEGIES}

    print("[1/5] Building exact 0%-noise round-robin tournament matrix (12x12)...", flush=True)
    mat_clean = build_payoff_matrix(rounds=200, noise=0.0, repeats=10, base_seed=2029)
    avg_scores_clean = np.mean(mat_clean, axis=1)
    ranking_clean = sorted(
        [
            {
                "key": keys[i],
                "name": labels[keys[i]],
                "group": groups[keys[i]],
                "avg_score": round(float(avg_scores_clean[i]), 3),
                "total_200_rounds": round(float(avg_scores_clean[i] * 200), 1),
                "matches_won": int(np.sum(mat_clean[i, :] > mat_clean[:, i] + 1e-9)),
                "matches_tied": int(np.sum(np.abs(mat_clean[i, :] - mat_clean[:, i]) <= 1e-9)),
                "matches_lost": int(np.sum(mat_clean[i, :] < mat_clean[:, i] - 1e-9)),
            }
            for i in range(len(keys))
        ],
        key=lambda x: x["avg_score"],
        reverse=True,
    )
    print(f"    Clean #1: {ranking_clean[0]['name']} ({ranking_clean[0]['avg_score']} pts/rd, wins={ranking_clean[0]['matches_won']})", flush=True)

    print("[2/5] Running 200-generation evolution at 0% noise...", flush=True)
    evo_clean = evolve_replicator(mat_clean, generations=200)
    tft_idx = keys.index("tit_for_tat")
    def_idx = keys.index("always_defect")
    coop_idx = keys.index("always_cooperate")
    print(
        f"    Gen 0->200 (0% noise): TFT={evo_clean[0,tft_idx]*100:.1f}%->{evo_clean[-1,tft_idx]*100:.1f}%, "
        f"AllD={evo_clean[-1,def_idx]*100:.2f}%, AllC={evo_clean[-1,coop_idx]*100:.2f}%",
        flush=True,
    )

    print("[3/5] Running Midpoint Twist: 5% communication noise tournament & 200-gen evolution...", flush=True)
    mat_noisy = build_payoff_matrix(rounds=200, noise=0.05, repeats=16, base_seed=5050)
    evo_noisy = evolve_replicator(mat_noisy, generations=200)
    avg_scores_noisy = np.mean(mat_noisy, axis=1)
    ranking_noisy = sorted(
        [
            {
                "key": keys[i],
                "name": labels[keys[i]],
                "group": groups[keys[i]],
                "avg_score": round(float(avg_scores_noisy[i]), 3),
                "final_share_pct": round(float(evo_noisy[-1, i] * 100.0), 2),
            }
            for i in range(len(keys))
        ],
        key=lambda x: x["final_share_pct"],
        reverse=True,
    )
    print(
        f"    5% Noise evo winner: {ranking_noisy[0]['name']} ({ranking_noisy[0]['final_share_pct']}%), "
        f"TFT={evo_noisy[-1,tft_idx]*100:.2f}%",
        flush=True,
    )

    print("[4/5] Sweeping noise 0% -> 20% across 151 smooth points...", flush=True)
    noise_grid = np.linspace(0.0, 0.20, 151)
    noise_curve = []
    # Fast analytical/sampled sweep over the 4 iconic competitors for smooth 151-pt chart
    core_keys = ["tit_for_tat", "generous_tft", "pavlov", "always_defect"]
    for idx_n, nv in enumerate(noise_grid):
        nvf = float(nv)
        # Compact 4x4 + AllC matrix for speed and exact qualitative sweep
        sub_keys = ["tit_for_tat", "generous_tft", "pavlov", "always_defect", "always_cooperate"]
        n_s = len(sub_keys)
        smat = np.zeros((n_s, n_s), dtype=np.float64)
        for i in range(n_s):
            for j in range(i, n_s):
                pa, pb = play_match(sub_keys[i], sub_keys[j], rounds=160, noise=nvf, seed=9000 + idx_n * 17 + i * 5 + j)
                smat[i, j] = pa
                smat[j, i] = pb
        ev = evolve_replicator(smat, generations=120)
        row = {"noise_pct": round(nvf * 100.0, 2)}
        for ci, ck in enumerate(sub_keys):
            row[ck] = round(float(ev[-1, ci] * 100.0), 2)
        noise_curve.append(row)

    # Specific clean match: TFT vs TFT at 0% vs 5% noise
    tft_vs_tft_clean, _ = play_match("tit_for_tat", "tit_for_tat", rounds=200, noise=0.0, seed=1)
    tft_vs_tft_noisy, _ = play_match("tit_for_tat", "tit_for_tat", rounds=200, noise=0.05, seed=1)
    gtft_vs_gtft_noisy, _ = play_match("generous_tft", "generous_tft", rounds=200, noise=0.05, seed=1)

    results = {
        "meta": {
            "episode": "ep29-prisoners-dilemma",
            "title": "Two Rules That Beat Every Genius",
            "rounds_per_match": 200,
            "generations": 200,
            "n_strategies": len(keys),
        },
        "strategies": [{"key": k, "name": labels[k], "group": groups[k]} for k in keys],
        "tournament_clean": {
            "ranking": ranking_clean,
            "payoff_matrix": [[round(float(x), 3) for x in row] for row in mat_clean],
            "tft_matches_won": next(r["matches_won"] for r in ranking_clean if r["key"] == "tit_for_tat"),
            "tft_matches_lost": next(r["matches_lost"] for r in ranking_clean if r["key"] == "tit_for_tat"),
            "tft_vs_tft_score": round(tft_vs_tft_clean, 2),
        },
        "evolution_clean": {
            "generations": list(range(201)),
            "shares_pct": {
                keys[i]: [round(float(evo_clean[g, i] * 100.0), 2) for g in range(201)]
                for i in range(len(keys))
            },
            "all_defect_peak_pct": round(float(np.max(evo_clean[:, def_idx]) * 100.0), 2),
            "all_defect_peak_gen": int(np.argmax(evo_clean[:, def_idx])),
            "all_defect_final_pct": round(float(evo_clean[-1, def_idx] * 100.0), 2),
            "tft_final_pct": round(float(evo_clean[-1, tft_idx] * 100.0), 2),
        },
        "tournament_noise_5pct": {
            "noise_pct": 5.0,
            "ranking": ranking_noisy,
            "tft_vs_tft_score": round(tft_vs_tft_noisy, 2),
            "gtft_vs_gtft_score": round(gtft_vs_gtft_noisy, 2),
        },
        "evolution_noise_5pct": {
            "generations": list(range(201)),
            "shares_pct": {
                keys[i]: [round(float(evo_noisy[g, i] * 100.0), 2) for g in range(201)]
                for i in range(len(keys))
            },
            "winner_key": ranking_noisy[0]["key"],
            "winner_name": ranking_noisy[0]["name"],
            "winner_final_pct": ranking_noisy[0]["final_share_pct"],
            "tft_final_pct": round(float(evo_noisy[-1, tft_idx] * 100.0), 2),
        },
        "noise_sweep": noise_curve,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[5/5] DONE -> {out} ({out.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
