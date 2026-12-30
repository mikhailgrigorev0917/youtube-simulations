"""Unit tests for ep28-fake-randomness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
EP_DIR = SIM_DIR.parent
RESULTS_PATH = EP_DIR / "data" / "results.json"

if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from simulator import alternation_rate, max_run_length  # noqa: E402
import numpy as np  # noqa: E402


def test_helpers():
    seq = np.array([1, 1, 1, 0, 1, 0, 0], dtype=np.int8)
    assert max_run_length(seq) == 3
    assert abs(alternation_rate(seq) - 0.5) < 1e-9


def test_results_integrity():
    assert RESULTS_PATH.exists()
    d = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert len(d["detector_curve"]) >= 150
    assert len(d["alternation_curve"]["x_pct"]) >= 150
    s = d["summary"]
    assert s["true_random_pct_run_ge_6"] > 75.0
    assert s["human_fake_pct_run_ge_6"] < 10.0
    assert s["detector_acc_100_flips"] > 90.0
    assert s["detector_acc_50_flips"] > 80.0
    assert d["spotify_shuffle"]["pct_with_back_to_back"] > 99.0
    assert d["clusters_2d"]["human_spaced_mean_nn"] > d["clusters_2d"]["true_random_mean_nn"]
    llm = d["llm_randomness"]
    assert len(llm["llm_1_to_100"]) == 100
    assert llm["entropy_bits"]["llm"] < llm["entropy_bits"]["human"] < llm["entropy_bits"]["true_uniform"]
    assert llm["top3_concentration_pct"] > 20.0
