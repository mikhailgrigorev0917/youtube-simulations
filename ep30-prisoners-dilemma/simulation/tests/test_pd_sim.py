"""Unit tests for ep29-prisoners-dilemma."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
EP_DIR = SIM_DIR.parent
RESULTS_PATH = EP_DIR / "data" / "results.json"

if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from simulator import play_match  # noqa: E402


def test_tft_never_beats_all_defect_head_to_head():
    tft, alld = play_match("tit_for_tat", "always_defect", rounds=200, noise=0.0, seed=7)
    assert tft < alld


def test_tft_cooperates_with_itself_clean():
    a, b = play_match("tit_for_tat", "tit_for_tat", rounds=200, noise=0.0, seed=7)
    assert abs(a - 3.0) < 1e-9 and abs(b - 3.0) < 1e-9


def test_results_schema_and_noise_twist():
    assert RESULTS_PATH.exists()
    d = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert len(d["evolution_clean"]["generations"]) == 201
    assert len(d["evolution_noise_5pct"]["generations"]) == 201
    assert len(d["noise_sweep"]) >= 150
    # Tit-for-Tat never wins a head-to-head match cleanly
    assert d["tournament_clean"]["tft_matches_won"] == 0
    # Noise hurts strict TFT vs TFT significantly
    assert d["tournament_noise_5pct"]["tft_vs_tft_score"] < 2.6
