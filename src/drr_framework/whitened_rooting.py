"""DRR-WR-001: a paired comparison of whitened and lagged correlation rooting.

Lagged correlation is the default statistic of the rooting test. When the
series carry memory or rhythm, its null distribution widens: smooth series
correlate with each other's past by chance, and a driven series that inherits
its driver's memory can appear to lead it. Target-whitened lagged correlation
(``method="whitened_correlation"``) filters both series by the target's
autoregressive whitening filter before it measures the same correlation.

This study measures what that change buys and what it costs. Every trial
generates its data once and runs both statistics on it with the same
surrogate seed, so each comparison is paired: a trial where only one
statistic reports an event counts for that statistic, and the exact McNemar
test asks whether those discordant trials split evenly.

The sections cover false alarms on independent channels (including nulls the
pilot never tuned on), recovery of a planted edge as memory grows, power as
coupling shrinks, and the six presets of the landing-page lab. The hypotheses,
the rows each one reads, and its decision rule are fixed in ``DEFAULT_CONFIG``
before the run. ``evaluate_hypotheses`` reads only the rows, and
``tests/test_whitened_rooting_study.py`` recomputes every outcome from the
committed rows and replays a prefix of committed rows exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from .calibration import binomial_rate, simulate_ar1, simulate_directed_pair
from .dependent_noise import (
    simulate_fractional_gaussian_noise,
    simulate_garch,
    simulate_random_walk,
)
from .rooting import RootingAnalyzer

SCHEMA_VERSION = "drr-whitened-rooting-study-v1"

#: The two statistics compared, lagged correlation first.
METHODS: Tuple[str, str] = ("lagged_correlation", "whitened_correlation")

#: Section order. A section's position seeds its rows, so it must not change.
SECTIONS: Tuple[str, ...] = ("size", "memory", "power", "lab")

#: Constants of the landing-page generator in ``assets/web-demo/script.js``.
LAB_SAMPLING_RATE = 100.0
LAB_SOURCE_HZ = 7.0
LAB_DISTRACTOR_HZ = 11.0
LAB_PHASE_JITTER = 0.04

_STATISTIC_NAMES = {
    "lagged_correlation": "lagged correlation",
    "whitened_correlation": "whitened correlation",
}

_STATIONARY_SIZE_ROWS = [
    "white",
    "ar1_0.50",
    "ar1_0.90",
    "ar1_0.97",
    "fgn_0.90",
    "fgn_0.95",
    "garch",
]

DEFAULT_CONFIG: Dict[str, Any] = {
    "study_id": "DRR-WR-001",
    "seed": 20261208,
    "alpha": 0.05,
    "n_samples": 512,
    "n_surrogates": 99,
    "surrogate_method": "circular_shift",
    "correction": "max_statistic",
    "methods": list(METHODS),
    "sections": {
        "size": {
            "n_trials": 400,
            "max_lag": 4,
            "n_variables": 3,
            "processes": [
                {
                    "id": "white",
                    "label": "White noise",
                    "family": "ar1",
                    "coefficient": 0.0,
                    "stationary": True,
                },
                {
                    "id": "ar1_0.50",
                    "label": "AR(1) 0.50",
                    "family": "ar1",
                    "coefficient": 0.5,
                    "stationary": True,
                },
                {
                    "id": "ar1_0.90",
                    "label": "AR(1) 0.90",
                    "family": "ar1",
                    "coefficient": 0.9,
                    "stationary": True,
                },
                {
                    "id": "ar1_0.97",
                    "label": "AR(1) 0.97",
                    "family": "ar1",
                    "coefficient": 0.97,
                    "stationary": True,
                },
                {
                    "id": "fgn_0.90",
                    "label": "fGn H = 0.90",
                    "family": "fractional_gaussian_noise",
                    "hurst": 0.9,
                    "stationary": True,
                },
                {
                    "id": "fgn_0.95",
                    "label": "fGn H = 0.95",
                    "family": "fractional_gaussian_noise",
                    "hurst": 0.95,
                    "stationary": True,
                },
                {
                    "id": "garch",
                    "label": "GARCH(1,1) α = 0.10, β = 0.85",
                    "family": "garch",
                    "arch": 0.1,
                    "garch": 0.85,
                    "stationary": True,
                },
                {
                    "id": "random_walk",
                    "label": "Random walk",
                    "family": "random_walk",
                    "stationary": False,
                },
            ],
        },
        "memory": {
            "n_trials": 200,
            "max_lag": 4,
            "coupling": 0.3,
            "lag": 2,
            "ar": [0.0, 0.5, 0.8, 0.9, 0.95],
        },
        "power": {
            "n_trials": 200,
            "max_lag": 4,
            "ar": 0.5,
            "lag": 2,
            "coupling": [0.1, 0.15, 0.2, 0.3],
        },
        "lab": {
            "n_trials": 200,
            "max_lag": 6,
            "burn_in": 64,
            "presets": [
                {
                    "id": "default",
                    "label": "Default",
                    "coupling": 0.5,
                    "lag": 2,
                    "rhythm": 1.0,
                    "noise": 0.3,
                },
                {
                    "id": "weak",
                    "label": "Weak link",
                    "coupling": 0.15,
                    "lag": 2,
                    "rhythm": 1.0,
                    "noise": 0.3,
                },
                {
                    "id": "none",
                    "label": "Cut the link",
                    "coupling": 0.0,
                    "lag": 2,
                    "rhythm": 1.0,
                    "noise": 0.3,
                },
                {
                    "id": "rhythm",
                    "label": "Pure rhythm",
                    "coupling": 0.5,
                    "lag": 2,
                    "rhythm": 3.0,
                    "noise": 0.05,
                },
                {
                    "id": "noisy",
                    "label": "Noisy sensor",
                    "coupling": 0.5,
                    "lag": 2,
                    "rhythm": 1.0,
                    "noise": 1.2,
                },
                {
                    "id": "memory",
                    "label": "Long memory",
                    "coupling": 0.5,
                    "lag": 2,
                    "rhythm": 0.0,
                    "noise": 0.3,
                },
            ],
        },
    },
    "preregistration": {
        "decision_rule": (
            "A statistic is controlled on a process when the Wilson 95% lower bound of its "
            "family-wise error is at most alpha, and inflated when that bound exceeds alpha. "
            "In a paired comparison, b counts trials where only whitened correlation reports "
            "the event and c counts trials where only lagged correlation does. A paired "
            "difference is significant when the exact two-sided McNemar p-value, "
            "Holm-adjusted across the rows the hypothesis names, is below alpha. The rules, "
            "rows, seeds and trial counts were fixed before the confirmatory run and are not "
            "changed after the rows are seen."
        ),
        "hypotheses": [
            {
                "id": "H1",
                "statement": (
                    "Whitened correlation is controlled on every stationary process: white "
                    "noise, AR(1) 0.5, 0.9 and 0.97, fractional Gaussian noise at H = 0.9 "
                    "and 0.95, and GARCH(1,1) noise."
                ),
                "rule": "the whitened Wilson lower bound is at most alpha on every row named",
                "test": "controlled",
                "section": "size",
                "rows": _STATIONARY_SIZE_ROWS,
                "event": "any_edge",
            },
            {
                "id": "H2",
                "statement": (
                    "Whitened correlation is controlled on independent random walks; lagged "
                    "correlation is not."
                ),
                "rule": (
                    "the whitened Wilson lower bound is at most alpha and the lagged Wilson "
                    "lower bound exceeds alpha"
                ),
                "test": "controlled_where_lagged_is_inflated",
                "section": "size",
                "rows": ["random_walk"],
                "event": "any_edge",
            },
            {
                "id": "H3",
                "statement": (
                    "At channel memory 0.8, 0.9 and 0.95, whitened correlation recovers the "
                    "planted edge at its true lag in more paired trials than lagged "
                    "correlation."
                ),
                "rule": "b > c and the Holm-adjusted McNemar p < alpha on every row named",
                "test": "whitened_more",
                "section": "memory",
                "rows": ["ar_0.80", "ar_0.90", "ar_0.95"],
                "event": "exact",
            },
            {
                "id": "H4",
                "statement": (
                    "At every memory level, whitened correlation rarely reports the reverse "
                    "edge: its rate's Wilson upper bound is below 0.05."
                ),
                "rule": "the whitened reverse-edge Wilson upper bound is below 0.05 on every row",
                "test": "whitened_upper_bound_below",
                "bound": 0.05,
                "section": "memory",
                "rows": ["ar_0.00", "ar_0.50", "ar_0.80", "ar_0.90", "ar_0.95"],
                "event": "reverse",
            },
            {
                "id": "H5",
                "statement": (
                    "With AR(1) 0.5 memory and coupling 0.1, 0.15 and 0.2, whitened "
                    "correlation recovers the planted edge at its true lag in more paired "
                    "trials."
                ),
                "rule": "b > c and the Holm-adjusted McNemar p < alpha on every row named",
                "test": "whitened_more",
                "section": "power",
                "rows": ["coupling_0.10", "coupling_0.15", "coupling_0.20"],
                "event": "exact",
            },
            {
                "id": "H6",
                "statement": (
                    "In the Default, Pure rhythm and Long memory lab presets, whitened "
                    "correlation raises fewer false alarms."
                ),
                "rule": "c > b and the Holm-adjusted McNemar p < alpha on every row named",
                "test": "whitened_fewer",
                "section": "lab",
                "rows": ["default", "rhythm", "memory"],
                "event": "false_alarm",
            },
            {
                "id": "H7",
                "statement": (
                    "In the Weak link lab preset, whitened correlation's exact recovery is "
                    "not significantly lower than lagged correlation's."
                ),
                "rule": "the two-sided McNemar p is at least alpha, or b > c",
                "test": "whitened_not_lower",
                "section": "lab",
                "rows": ["weak"],
                "event": "exact",
            },
        ],
    },
}


# --------------------------------------------------------------------------- statistics


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs.

    Under the null each discordant pair falls on either side with probability
    one half, so the smaller count is binomial. The two-sided p-value doubles
    the smaller tail and is capped at 1. With no discordant pairs it is 1.
    """
    b, c = int(b), int(c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be nonnegative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, (2 * tail) / (2**n))


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order.

    The ``i``-th smallest p-value is multiplied by ``m - i`` (counting from
    zero), the products are made non-decreasing in that order, and every
    adjusted value is capped at 1.
    """
    values = [float(p) for p in p_values]
    m = len(values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(sorted(range(m), key=lambda i: values[i])):
        running = max(running, min(1.0, (m - rank) * values[index]))
        adjusted[index] = running
    return adjusted


# --------------------------------------------------------------------------- generators


def simulate_lab_window(
    rng: np.random.Generator,
    *,
    coupling: float,
    lag: int,
    rhythm: float,
    noise: float,
    n_samples: int = 512,
    burn_in: int = 64,
) -> np.ndarray:
    """One window of the landing-page lab, a port of ``System.step`` in ``script.js``.

    ``dim_0`` is a 7 Hz rhythm of amplitude ``rhythm`` plus unit-variance
    AR(0.8) broadband noise and white sensor noise. ``dim_1`` mixes ``dim_0``
    from ``lag`` samples earlier, with weight ``coupling``, with its own
    unit-variance AR(0.5) noise scaled to ``dim_0``'s spread, plus sensor
    noise. ``dim_2`` is an independent 11 Hz rhythm. Both rhythms drift with a
    small random phase jitter. The browser runs 64 steps before each fresh
    window; ``burn_in`` does the same here. Samples are at 100 Hz.
    """
    if not 0.0 <= coupling <= 1.0:
        raise ValueError("coupling must lie in [0, 1]")
    if lag < 1:
        raise ValueError("lag must be at least 1")
    total = int(burn_in) + int(n_samples)
    phase, phase2 = rng.uniform(0.0, 2.0 * np.pi, 2)
    draws = rng.standard_normal((7, total))
    step = 2.0 * np.pi / LAB_SAMPLING_RATE
    phase_path = phase + np.cumsum(step * LAB_SOURCE_HZ + LAB_PHASE_JITTER * draws[0])
    broadband = lfilter([0.6], [1.0, -0.8], draws[1])
    x0 = rhythm * np.sin(phase_path) + broadband + noise * draws[2]
    delayed = np.zeros(total)
    delayed[lag:] = x0[:-lag]
    own = lfilter([0.866], [1.0, -0.5], draws[3])
    scale = math.sqrt(rhythm * rhythm / 2.0 + 1.0 + noise * noise)
    x1 = coupling * delayed + math.sqrt(1.0 - coupling * coupling) * own * scale
    x1 = x1 + noise * draws[4]
    distractor_path = phase2 + np.cumsum(step * LAB_DISTRACTOR_HZ + LAB_PHASE_JITTER * draws[5])
    x2 = 0.7 * np.sin(distractor_path) + 0.6 * draws[6]
    return np.column_stack((x0, x1, x2))[burn_in:]


def _row_specs(cfg: Mapping[str, Any], section: str) -> List[Dict[str, Any]]:
    """The rows of one section, in order, as plain dictionaries."""
    spec = cfg["sections"][section]
    if section == "size":
        return [dict(process) for process in spec["processes"]]
    if section == "memory":
        return [
            {
                "id": f"ar_{float(ar):.2f}",
                "label": f"AR(1) {float(ar):.2f}",
                "ar": float(ar),
                "coupling": float(spec["coupling"]),
                "lag": int(spec["lag"]),
            }
            for ar in spec["ar"]
        ]
    if section == "power":
        return [
            {
                "id": f"coupling_{float(coupling):.2f}",
                "label": f"Coupling {float(coupling):.2f}",
                "ar": float(spec["ar"]),
                "coupling": float(coupling),
                "lag": int(spec["lag"]),
            }
            for coupling in spec["coupling"]
        ]
    if section == "lab":
        return [dict(preset) for preset in spec["presets"]]
    raise ValueError(f"unknown section {section!r}")


def _draw(
    cfg: Mapping[str, Any], section: str, row: Mapping[str, Any], rng: np.random.Generator
) -> np.ndarray:
    n_samples = int(cfg["n_samples"])
    if section == "size":
        n_variables = int(cfg["sections"]["size"]["n_variables"])
        family = row["family"]
        if family == "ar1":
            return simulate_ar1(n_samples, n_variables, float(row["coefficient"]), rng)
        if family == "fractional_gaussian_noise":
            return simulate_fractional_gaussian_noise(
                n_samples, n_variables, float(row["hurst"]), rng
            )
        if family == "garch":
            return simulate_garch(
                n_samples, n_variables, float(row["arch"]), float(row["garch"]), rng
            )
        if family == "random_walk":
            return simulate_random_walk(n_samples, n_variables, rng)
        raise ValueError(f"unknown process family {family!r}")
    if section in ("memory", "power"):
        return simulate_directed_pair(
            n_samples, float(row["coupling"]), int(row["lag"]), float(row["ar"]), rng
        )
    return simulate_lab_window(
        rng,
        coupling=float(row["coupling"]),
        lag=int(row["lag"]),
        rhythm=float(row["rhythm"]),
        noise=float(row["noise"]),
        n_samples=n_samples,
        burn_in=int(cfg["sections"]["lab"]["burn_in"]),
    )


def _edge_events(
    section: str, row: Mapping[str, Any], edges: Sequence[Mapping[str, Any]]
) -> Dict[str, bool]:
    """Which events one analysis produced, in the section's event order.

    ``exact`` is the planted edge ``dim_0 -> dim_1`` at its true lag and
    ``any_lag`` the same pair at any lag. ``reverse`` is ``dim_1 -> dim_0``.
    ``other`` (``false_alarm`` in the lab, as the browser tally counts it) is
    any edge off the planted pair; with no planted edge every edge is one.
    """
    if section == "size":
        return {"any_edge": bool(edges)}
    planted = float(row["coupling"]) > 0.0
    true_pair = (
        [e for e in edges if e["source"] == "dim_0" and e["target"] == "dim_1"] if planted else []
    )
    events: Dict[str, bool] = {}
    if planted:
        events["exact"] = any(int(e["lag"]) == int(row["lag"]) for e in true_pair)
        events["any_lag"] = bool(true_pair)
    events["reverse"] = any(e["source"] == "dim_1" and e["target"] == "dim_0" for e in edges)
    events["false_alarm" if section == "lab" else "other"] = len(edges) > len(true_pair)
    return events


# --------------------------------------------------------------------------- rows


def run_study_row(
    config: Mapping[str, Any],
    section: str,
    row_index: int,
    n_trials: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one row: every trial analyzed by both statistics on the same data.

    Data come from ``SeedSequence([seed, section_index, row_index])`` and trial
    ``t`` uses surrogate seed ``seed + 1000 * section_index + 100000 *
    row_index + t`` for both statistics, so any prefix of a row can be rerun
    alone and compared exactly with the full row.
    """
    sections = config["sections"]
    if section not in SECTIONS or section not in sections:
        raise ValueError(f"unknown section {section!r}")
    specs = _row_specs(config, section)
    row = specs[row_index]
    trials = int(sections[section]["n_trials"] if n_trials is None else n_trials)
    section_index = SECTIONS.index(section)
    root = int(config["seed"])
    rng = np.random.default_rng(np.random.SeedSequence([root, section_index, row_index]))
    # DRR-WR-001 predates the full-group sampler. Keep its recorded design.
    analyzer = RootingAnalyzer(circular_sampler="legacy_separated")
    events: Dict[str, Dict[str, List[int]]] = {method: {} for method in METHODS}
    for trial in range(trials):
        data = _draw(config, section, row, rng)
        seed = root + 1000 * section_index + 100_000 * row_index + trial
        for method in METHODS:
            result = analyzer.analyze(
                data,
                max_lag=int(sections[section]["max_lag"]),
                n_surrogates=int(config["n_surrogates"]),
                random_state=seed,
                alpha=float(config["alpha"]),
                method=method,
                surrogate_method=str(config["surrogate_method"]),
                correction=str(config["correction"]),
            )
            for name, happened in _edge_events(section, row, result["significant_edges"]).items():
                trial_list = events[method].setdefault(name, [])
                if happened:
                    trial_list.append(trial)

    methods: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        record: Dict[str, Any] = {
            name: binomial_rate(len(hits), trials) for name, hits in events[method].items()
        }
        # Trial indices let a reviewer rerun any prefix of the row and compare exactly.
        record["events"] = events[method]
        methods[method] = record
    paired: Dict[str, Dict[str, Any]] = {}
    for name in events["whitened_correlation"]:
        whitened = set(events["whitened_correlation"][name])
        lagged = set(events["lagged_correlation"][name])
        b, c = len(whitened - lagged), len(lagged - whitened)
        paired[name] = {"b": b, "c": c, "p_value": mcnemar_exact(b, c)}
    return {"section": section, **row, "methods": methods, "paired": paired}


def _run_row_task(task: Tuple[Mapping[str, Any], str, int]) -> Dict[str, Any]:
    config, section, row_index = task
    return run_study_row(config, section, row_index)


# --------------------------------------------------------------------------- decisions


def _controlled(rate: Mapping[str, Any], alpha: float) -> bool:
    return bool(rate["ci95"][0] <= alpha)


def _rows_by_id(artifact: Mapping[str, Any], section: str) -> Dict[str, Mapping[str, Any]]:
    return {row["id"]: row for row in artifact["sections"][section]}


def _rate_evidence(row: Mapping[str, Any], method: str, event: str) -> Dict[str, Any]:
    rate = row["methods"][method][event]
    return {
        "row": row["id"],
        "label": row["label"],
        "statistic": method,
        "count": rate["count"],
        "trials": rate["trials"],
        "ci95": rate["ci95"],
    }


def evaluate_hypotheses(artifact: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Apply each preregistered rule to the artifact's rows; record the outcome beside it."""
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    outcomes = []
    for hypothesis in cfg["preregistration"]["hypotheses"]:
        by_id = _rows_by_id(artifact, hypothesis["section"])
        rows = [by_id[row_id] for row_id in hypothesis["rows"] if row_id in by_id]
        event, test = hypothesis["event"], hypothesis["test"]
        complete = len(rows) == len(hypothesis["rows"]) and all(
            event in row["paired"] for row in rows
        )
        evidence: List[Dict[str, Any]] = []
        holds = False
        if complete and test == "controlled":
            evidence = [_rate_evidence(r, "whitened_correlation", event) for r in rows]
            holds = all(
                _controlled(r["methods"]["whitened_correlation"][event], alpha) for r in rows
            )
        elif complete and test == "controlled_where_lagged_is_inflated":
            evidence = [_rate_evidence(r, m, event) for r in rows for m in METHODS]
            holds = all(
                _controlled(r["methods"]["whitened_correlation"][event], alpha)
                and not _controlled(r["methods"]["lagged_correlation"][event], alpha)
                for r in rows
            )
        elif complete and test == "whitened_upper_bound_below":
            bound = float(hypothesis["bound"])
            evidence = [_rate_evidence(r, "whitened_correlation", event) for r in rows]
            holds = all(
                r["methods"]["whitened_correlation"][event]["ci95"][1] < bound for r in rows
            )
        elif complete and test in ("whitened_more", "whitened_fewer", "whitened_not_lower"):
            pairs = [r["paired"][event] for r in rows]
            adjusted = holm([p["p_value"] for p in pairs])
            evidence = [
                {
                    "row": r["id"],
                    "label": r["label"],
                    "b": p["b"],
                    "c": p["c"],
                    "p_value": p["p_value"],
                    "adjusted_p_value": adj,
                }
                for r, p, adj in zip(rows, pairs, adjusted)
            ]
            if test == "whitened_more":
                holds = all(p["b"] > p["c"] and adj < alpha for p, adj in zip(pairs, adjusted))
            elif test == "whitened_fewer":
                holds = all(p["c"] > p["b"] and adj < alpha for p, adj in zip(pairs, adjusted))
            else:
                holds = all(p["b"] > p["c"] or adj >= alpha for p, adj in zip(pairs, adjusted))
        elif complete:
            raise ValueError(f"unknown hypothesis test {test!r}")
        outcomes.append(
            {
                "id": hypothesis["id"],
                "statement": hypothesis["statement"],
                "rule": hypothesis["rule"],
                "evidence": evidence,
                "outcome": "supported" if bool(rows) and holds else "not_supported",
            }
        )
    return outcomes


def integrity_checks(artifact: Mapping[str, Any]) -> Dict[str, bool]:
    """Harness checks that must hold for the artifact to be trusted at all.

    These are not hypotheses. They confirm that every row ran to completion,
    that each paired count matches the trial lists beside it, that the
    white-noise anchor behaves like the calibration study for both statistics,
    and that both statistics find a planted edge when no channel has memory.
    """
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    sections = artifact["sections"]

    def complete(section: str) -> bool:
        trials = int(cfg["sections"][section]["n_trials"])
        rows = sections.get(section, [])
        return len(rows) == len(_row_specs(cfg, section)) and all(
            value["trials"] == trials
            for row in rows
            for method in METHODS
            for name, value in row["methods"][method].items()
            if name != "events"
        )

    def paired_counts_match(row: Mapping[str, Any]) -> bool:
        whitened = row["methods"]["whitened_correlation"]["events"]
        lagged = row["methods"]["lagged_correlation"]["events"]
        if set(row["paired"]) != set(whitened) or set(whitened) != set(lagged):
            return False
        for name, pair in row["paired"].items():
            only_whitened = set(whitened[name]) - set(lagged[name])
            only_lagged = set(lagged[name]) - set(whitened[name])
            if (pair["b"], pair["c"]) != (len(only_whitened), len(only_lagged)):
                return False
            if pair["p_value"] != mcnemar_exact(pair["b"], pair["c"]):
                return False
        return True

    white = [row for row in sections.get("size", []) if row["id"] == "white"]
    no_memory = [row for row in sections.get("memory", []) if row["ar"] == 0.0]
    return {
        "every_row_complete": all(complete(section) for section in SECTIONS),
        "paired_counts_match_trial_lists": all(
            paired_counts_match(row) for rows in sections.values() for row in rows
        ),
        "white_noise_anchor_controlled_for_both_statistics": bool(white)
        and all(
            _controlled(row["methods"][m]["any_edge"], alpha) for row in white for m in METHODS
        ),
        "planted_edge_recovered_without_memory_by_both_statistics": bool(no_memory)
        and all(row["methods"][m]["exact"]["rate"] >= 0.8 for row in no_memory for m in METHODS),
    }


# --------------------------------------------------------------------------- the study


def run_whitened_rooting_study(
    config: Optional[Mapping[str, Any]] = None, workers: int = 1
) -> Dict[str, Any]:
    """Run every row and return a JSON-ready artifact.

    ``workers`` > 1 runs rows in separate processes. Each row is seeded on its
    own, so the artifact does not depend on the number of workers.
    """
    cfg = json.loads(json.dumps(DEFAULT_CONFIG if config is None else config))
    tasks = [
        (cfg, section, index)
        for section in SECTIONS
        for index in range(len(_row_specs(cfg, section)))
    ]
    if workers > 1:
        # Spawned workers start clean, so the result cannot depend on the parent's state.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=context) as executor:
            rows = list(executor.map(_run_row_task, tasks))
    else:
        rows = [_run_row_task(task) for task in tasks]
    sections: Dict[str, List[Dict[str, Any]]] = {section: [] for section in SECTIONS}
    for row in rows:
        sections[row["section"]].append(row)

    config_json = json.dumps(cfg, sort_keys=True)
    artifact: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "study_id": cfg["study_id"],
        "config": cfg,
        "config_sha256": hashlib.sha256(config_json.encode("utf-8")).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "sections": sections,
    }
    # Round-trip through JSON so the returned artifact equals the committed file.
    artifact = json.loads(json.dumps(artifact))
    artifact["hypotheses"] = evaluate_hypotheses(artifact)
    artifact["checks"] = integrity_checks(artifact)
    return artifact


# --------------------------------------------------------------------------- report


def _count(rate: Mapping[str, Any], interval: bool = True) -> str:
    text = f"{rate['count']}/{rate['trials']}"
    if interval:
        text += f" ({rate['ci95'][0]:.3f}–{rate['ci95'][1]:.3f})"
    return text


def _p(value: float) -> str:
    return f"{value:.1e}" if value < 0.001 else f"{value:.3f}"


def _verdict(rate: Mapping[str, Any], alpha: float) -> str:
    return "controlled" if _controlled(rate, alpha) else "inflated"


def _paired_table(
    rows: Sequence[Mapping[str, Any]], header: str, event: str, title: str
) -> List[str]:
    lines = [
        f"| {header} | {title}, lagged | {title}, whitened | b / c | McNemar p |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if event not in row["paired"]:
            continue
        pair = row["paired"][event]
        lines.append(
            f"| {row['label']} | {_count(row['methods']['lagged_correlation'][event])} |"
            f" {_count(row['methods']['whitened_correlation'][event])} |"
            f" {pair['b']} / {pair['c']} | {_p(pair['p_value'])} |"
        )
    return lines


def _counts_table(
    rows: Sequence[Mapping[str, Any]], header: str, events: Sequence[Tuple[str, str]]
) -> List[str]:
    cells = [f"{title}, {short}" for _, title in events for short in ("lagged", "whitened")]
    lines = [
        f"| {header} | " + " | ".join(cells) + " |",
        "| --- |" + " ---: |" * len(cells),
    ]
    for row in rows:
        values = []
        for event, _ in events:
            for method in METHODS:
                rate = row["methods"][method].get(event)
                values.append(_count(rate, interval=False) if rate else "—")
        lines.append(f"| {row['label']} | " + " | ".join(values) + " |")
    return lines


def _evidence_text(hypothesis: Mapping[str, Any]) -> str:
    parts = []
    for item in hypothesis["evidence"]:
        if "b" in item:
            parts.append(
                f"{item['label']}: b {item['b']}, c {item['c']},"
                f" adjusted p {_p(item['adjusted_p_value'])}"
            )
        else:
            name = _STATISTIC_NAMES[item["statistic"]].split()[0]
            parts.append(
                f"{item['label']}, {name}: {item['count']}/{item['trials']}"
                f" ({item['ci95'][0]:.3f}–{item['ci95'][1]:.3f})"
            )
    return "; ".join(parts) if parts else "rows missing"


def render_whitened_rooting_report(artifact: Mapping[str, Any]) -> str:
    """Render the Markdown companion of a DRR-WR-001 artifact."""
    cfg = artifact["config"]
    alpha = float(cfg["alpha"])
    sections = artifact["sections"]
    size, memory, power, lab = (cfg["sections"][name] for name in SECTIONS)
    environment = artifact["environment"]
    lines = [
        f"# {artifact['study_id']}: whitened versus lagged correlation for directed rooting",
        "",
        "Generated by `python scripts/run_whitened_rooting_study.py --output-dir results/expected`",
        f"from `{artifact['schema_version']}` (config SHA-256 `{artifact['config_sha256'][:12]}…`,"
        f" Python {environment['python']}, NumPy {environment['numpy']}).",
        "Every value below is a Monte Carlo estimate on simulated channels with a known",
        "truth, and the JSON beside this file is the machine-readable record. Each trial",
        "generates its data once and runs both statistics on it with the same surrogate",
        "seed, so every comparison is paired.",
        "",
        "A pilot on development seeds 7, 1000 and 20260925 chose the statistic and the",
        "hypotheses (see `docs/superpowers/specs/2026-12-08-whitened-rooting-design.md`).",
        f"This confirmatory run uses root seed {cfg['seed']}, which the pilot never used, and",
        "its design, decision rules and trial counts were committed before it ran.",
        "",
        f"Shared settings: {cfg['n_samples']} samples, {cfg['n_surrogates']}"
        f" {cfg['surrogate_method'].replace('_', '-')} surrogates, alpha = {alpha},"
        " max-statistic correction over every ordered pair and lag.",
        "",
        "Scope: this compares two statistics on synthetic data. It is not evidence of",
        "performance on field data or of causation.",
        "",
        "In the paired columns, b counts trials where only whitened correlation reports",
        "the event and c counts trials where only lagged correlation does; the exact",
        "two-sided McNemar test asks whether those trials split evenly.",
        "",
        "## Size: false alarms on independent channels",
        "",
        f"{size['n_variables']} independent channels, lags 1–{size['max_lag']},"
        f" {size['n_trials']} trials per row. Any significant edge is a family-wise error."
        f" *Controlled* means the Wilson 95% lower bound is at most {alpha}; *inflated*"
        " means it is above.",
        "",
        "| Process | False alarms, lagged | Verdict | False alarms, whitened | Verdict |"
        " b / c | McNemar p |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for row in sections["size"]:
        lagged = row["methods"]["lagged_correlation"]["any_edge"]
        whitened = row["methods"]["whitened_correlation"]["any_edge"]
        pair = row["paired"]["any_edge"]
        lines.append(
            f"| {row['label']} | {_count(lagged)} | {_verdict(lagged, alpha)} |"
            f" {_count(whitened)} | {_verdict(whitened, alpha)} |"
            f" {pair['b']} / {pair['c']} | {_p(pair['p_value'])} |"
        )
    lines += [
        "",
        "## Memory: a planted edge as every channel gains memory",
        "",
        f"Channel 0 drives channel 1 at lag {memory['lag']} with coupling {memory['coupling']};"
        " channel 2 is an independent distractor. Every channel is AR(1) with the coefficient"
        f" shown. Lags 1–{memory['max_lag']}, {memory['n_trials']} trials per row.",
        "",
    ]
    lines += _paired_table(sections["memory"], "Channel memory", "exact", "Exact edge")
    lines += [""]
    lines += _paired_table(sections["memory"], "Channel memory", "reverse", "Reverse edge")
    lines += [""]
    lines += _counts_table(
        sections["memory"], "Channel memory", [("any_lag", "Any lag"), ("other", "Other edge")]
    )
    lines += [
        "",
        "## Power: a planted edge as the coupling weakens",
        "",
        f"As above with AR(1) {power['ar']} memory on every channel and the coupling shown."
        f" Lags 1–{power['max_lag']}, {power['n_trials']} trials per row.",
        "",
    ]
    lines += _paired_table(sections["power"], "Planted edge", "exact", "Exact edge")
    lines += [""]
    lines += _counts_table(
        sections["power"],
        "Planted edge",
        [("any_lag", "Any lag"), ("reverse", "Reverse"), ("other", "Other edge")],
    )
    lines += [
        "",
        "## Lab presets: the landing-page generator",
        "",
        "A Python port of the generator in `assets/web-demo/script.js`: a 7 Hz source with"
        " AR(0.8) broadband noise drives a response at lag 2; an 11 Hz distractor is"
        " independent. Long memory sets the rhythm to 0, so the source is red noise."
        f" Lags 1–{lab['max_lag']}, {lab['n_trials']} windows per preset. A false alarm is any"
        " edge off the planted pair, as the lab's tally counts it; with the link cut every"
        " edge is one.",
        "",
    ]
    lines += _paired_table(sections["lab"], "Preset", "exact", "Exact edge")
    lines += [""]
    lines += _paired_table(sections["lab"], "Preset", "false_alarm", "False alarms")
    lines += [""]
    lines += _counts_table(
        sections["lab"], "Preset", [("any_lag", "Any lag"), ("reverse", "Reverse")]
    )
    lines += [
        "",
        "## Preregistered hypotheses",
        "",
        cfg["preregistration"]["decision_rule"],
        "",
        "| Id | Statement | Rule | Evidence | Outcome |",
        "| --- | --- | --- | --- | --- |",
    ]
    for h in artifact["hypotheses"]:
        lines.append(
            f"| {h['id']} | {h['statement']} | {h['rule']} | {_evidence_text(h)} |"
            f" **{h['outcome']}** |"
        )
    supported = sum(h["outcome"] == "supported" for h in artifact["hypotheses"])
    lines += [
        "",
        f"{supported} of {len(artifact['hypotheses'])} hypotheses supported.",
        "",
        "## Integrity checks",
        "",
        "| Statement | Holds |",
        "| --- | --- |",
    ]
    for name, holds in sorted(artifact["checks"].items()):
        lines.append(f"| {name.replace('_', ' ')} | {'yes' if holds else 'no'} |")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_CONFIG",
    "METHODS",
    "SCHEMA_VERSION",
    "SECTIONS",
    "evaluate_hypotheses",
    "holm",
    "integrity_checks",
    "mcnemar_exact",
    "render_whitened_rooting_report",
    "run_study_row",
    "run_whitened_rooting_study",
    "simulate_lab_window",
]
