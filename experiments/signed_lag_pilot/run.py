"""Run the additive pilot with PYTHONPATH=src python experiments/signed_lag_pilot/run.py."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from drr_framework.finance.breakdown.detectors import fingerprint, first_alarm, threshold
from drr_framework.whitening import select_whitening_filter

N, FIT, CHANGE, WINDOW, STRIDE = 640, 256, 384, 64, 8
ARMS = ("archived_drr", "signed", "whitened_signed")
NULLS = ("stable", "variance")
CHANGES = ("reverse", "drop", "lag_shift", "gradual")
SCENARIOS = NULLS + CHANGES + ("common_driver",)


def simulate(seed, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(5, size=(N, 3)) / np.sqrt(5 / 3)
    memory = rng.uniform(0.1, 0.95, size=2)
    lag, beta = int(rng.integers(1, 4)), rng.uniform(0.4, 0.9)
    x, y = np.zeros((2, N))
    for t in range(3, N):
        b, k = beta, lag
        if t >= CHANGE:
            if scenario == "reverse":
                b = -b
            elif scenario == "drop":
                b = 0
            elif scenario == "lag_shift":
                k = 1 if lag != 1 else 3
            elif scenario == "gradual":
                b *= max(0, 1 - (t - CHANGE + 1) / 80)
        x[t] = memory[0] * x[t - 1] + noise[t, 0]
        y[t] = memory[1] * y[t - 1] + b * x[t - k] + noise[t, 1]
    out = np.column_stack([x, y])
    if scenario == "variance":
        out[CHANGE:] *= 2.5
    elif scenario == "common_driver":
        out[CHANGE:] += 2 * noise[CHANGE:, 2, None]
    return out


def signed_pair(source, target):
    values = []
    for k in (1, 2, 3):
        a, b = source[:-k], target[k:]
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            values.append(0.0)
            continue
        a, b = a - a.mean(), b - b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        values.append(float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom else 0.0)
    return values


def transformed_blocks(x):
    centered = x - x[:FIT].mean(axis=0)
    filters = [select_whitening_filter(centered[:FIT, j], 3) for j in (0, 1)]
    return [lfilter(f, [1.0], centered, axis=0) for f in filters]


def score(x):
    x = np.asarray(x, float)
    if x.shape != (N, 2) or not np.isfinite(x).all():
        raise ValueError("expected 640 finite rows with two channels")
    y, z = transformed_blocks(x)
    times = np.arange(WINDOW - 1, N, STRIDE)
    features = []
    for t in times:
        w = slice(t - WINDOW + 1, t + 1)
        archived, signed = fingerprint(x[w])
        whitened = signed_pair(z[w, 0], z[w, 1]) + signed_pair(y[w, 1], y[w, 0])
        features.append((archived, signed, whitened))
    result = {}
    for name, column in zip(ARMS, zip(*features)):
        v = np.asarray(column)
        ref = v[times < FIT]
        normalized = (v - ref.mean(0)) / ref.std(0, ddof=1).clip(0.05)
        distances = np.sqrt(np.mean(normalized**2, axis=1))
        result[name] = distances[times >= FIT]
    return times[times >= FIT], result


def run():
    maxima = {arm: [] for arm in ARMS}
    for j, scenario in enumerate(NULLS):
        for i in range(60):
            _, scores = score(simulate(822000 + j * 1000 + i, scenario))
            for arm, s in scores.items():
                maxima[arm].append(float(s.max()))
    cutoffs = {k: threshold(v) for k, v in maxima.items()}
    episodes = {}
    for j, scenario in enumerate(SCENARIOS):
        episodes[scenario] = []
        for i in range(80):
            seed = 946000 + j * 1000 + i
            times, scores = score(simulate(seed, scenario))
            verdict = {
                arm: first_alarm(times, s, cutoffs[arm], CHANGE, N) for arm, s in scores.items()
            }
            episodes[scenario].append({"seed": seed, "arms": verdict})
    summary = {}
    for scenario, rows in episodes.items():
        summary[scenario] = {}
        for arm in ARMS:
            derived = [row["arms"][arm] for row in rows]
            summary[scenario][arm] = {
                "alarms": sum(r["first_alarm"] is not None for r in derived),
                "pre_change": sum(r["pre_change_alarm"] for r in derived),
                "hits": sum(r["hit"] for r in derived),
                "penalized_delay": float(np.mean([r["penalized_delay"] for r in derived])),
            }
    mean = {a: float(np.mean([summary[c][a]["penalized_delay"] for c in CHANGES])) for a in ARMS}
    gain = mean["signed"] - mean["whitened_signed"]
    null_delta = {
        k: summary[k]["whitened_signed"]["alarms"] - summary[k]["signed"]["alarms"] for k in NULLS
    }
    reversal = summary["reverse"]
    reversal_delay = (
        reversal["whitened_signed"]["penalized_delay"] - reversal["signed"]["penalized_delay"]
    )
    gates = {
        "gain_at_least_8": gain >= 8,
        "each_null_at_most_four_extra": max(null_delta.values()) <= 4,
        "reversal_at_most_8_slower": reversal_delay <= 8,
    }
    return {
        "calibration_episodes": 120,
        "evaluation_episodes": 560,
        "cutoffs": cutoffs,
        "summary": summary,
        "pooled_change_delay": mean,
        "gain": gain,
        "null_alarm_count_delta": null_delta,
        "reversal_delay_delta": reversal_delay,
        "gates": gates,
        "passed": all(gates.values()),
        "episodes": episodes,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new JSON output file")
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists; use a new path")
    result = run()
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    overview = {k: v for k, v in result.items() if k not in ("episodes", "summary")}
    print(json.dumps(overview, indent=2))
