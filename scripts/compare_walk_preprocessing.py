#!/usr/bin/env python3
"""Compare three preprocessing choices on the same seeded paths. Print a JSON report."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_framework.calibration import simulate_directed_pair
from drr_framework.dependent_noise import (
    coupled_edge_recovery,
    null_false_alarms,
    simulate_garch,
    simulate_random_walk,
)
from drr_framework.preprocessing import fractional_difference

N_SCORED = 512
WIDTH = 64
ORDER = 0.5
LAG = 2
COUPLING = 0.3
ARCH, GARCH = 0.10, 0.85
SEEDS = {"gaussian_walk": 830001, "garch_walk": 840001, "planted_walk": 850001}


def draw_levels(process, rng):
    n = N_SCORED + WIDTH - 1
    if process == "gaussian_walk":
        return simulate_random_walk(n, 3, rng)
    if process == "garch_walk":
        increments = simulate_garch(n, 3, ARCH, GARCH, rng)
    elif process == "planted_walk":
        increments = simulate_directed_pair(n, COUPLING, LAG, 0.0, rng)
    else:
        raise ValueError(f"Unknown process {process!r}")
    return increments.cumsum(axis=0)


def aligned_series(levels, method):
    if method == "fractional":
        return fractional_difference(levels, order=ORDER, width=WIDTH)
    if method == "first_difference":
        return np.diff(levels, axis=0)[-N_SCORED:]
    if method == "levels":
        return levels[-N_SCORED:]
    raise ValueError(f"Unknown method {method!r}")


def run(n_trials=400):
    settings = dict(
        n_trials=n_trials, max_lag=4, n_surrogates=99, alpha=0.05, surrogate_method="circular_shift"
    )
    rows = []
    for process, seed in SEEDS.items():
        for method in ("levels", "fractional", "first_difference"):
            # The study helpers restart the data generator and surrogate sequence
            # from the same seeds across methods. All methods score the same dates.
            def draw(rng, process=process, method=method):
                return aligned_series(draw_levels(process, rng), method)

            if process == "planted_walk":
                result = coupled_edge_recovery(draw, lag=LAG, seed=seed, **settings)
            else:
                result = null_false_alarms(draw, seed=seed, **settings)
            rows.append(dict(process=process, preprocessing=method, **result))
    return {
        "design": "Exploratory paired simulation, fixed settings, no market data",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "parameters": dict(
            **settings,
            scored_samples=N_SCORED,
            channels=3,
            fractional_width=WIDTH,
            fractional_order=ORDER,
            seeds=SEEDS,
            coupling=COUPLING,
            planted_lag=LAG,
            arch=ARCH,
            garch=GARCH,
            correction="max_statistic",
        ),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False, sort_keys=True))
