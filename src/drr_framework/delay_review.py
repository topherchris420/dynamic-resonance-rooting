"""Offline review of the apparent delay between two regularly sampled channels.

Use with a known broadband reference and synchronized sampling. An unresolved
window withholds the aggregate, including a short tail. No timing correction,
causality claim or forecast is made.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .delay_report import render
from .rooting import RootingAnalyzer

WINDOW = 128
MAX_LAG = 8
SURROGATES = 199
SEED = 1123
MIN_MARGIN = 0.05
ALPHA = 0.05
MAX_BYTES = 2 * 1024 * 1024
MAX_SAMPLES = 128 * WINDOW
HEADER = ["time_us", "reference", "response"]


def sample_trace(mode: str) -> bytes:
    """Four synthetic windows. The slipped response changes delay halfway through."""
    if mode not in ("steady", "slip"):
        raise ValueError("expected steady or slip")
    rng = random.Random(SEED)
    values = [int(rng.random() * 2000) - 1000 for _ in range(4 * WINDOW + MAX_LAG)]
    lines = [",".join(HEADER)]
    for i in range(4 * WINDOW):
        delay = 6 if mode == "slip" and i >= 2 * WINDOW else 2
        response = values[MAX_LAG + i - delay] + int(rng.random() * 41) - 20
        lines.append(f"{i * 1000},{values[MAX_LAG + i]},{response}")
    return ("\n".join(lines) + "\n").encode("ascii")


def _parse(raw: bytes) -> Tuple[int, np.ndarray]:
    if len(raw) > MAX_BYTES:
        raise ValueError(f"capture exceeds {MAX_BYTES} bytes")
    samples: List[Tuple[float, float]] = []
    times: List[int] = []
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, []) != HEADER:
            raise ValueError("expected header " + ",".join(HEADER))
        for i, row in enumerate(reader, 2):
            if len(samples) >= MAX_SAMPLES:
                raise ValueError(f"limit the capture to {MAX_SAMPLES} samples")
            if len(row) != 3 or not re.fullmatch(r"[0-9]{1,16}", row[0]):
                raise ValueError(f"row {i} needs an integer time and two signals")
            try:
                x, y = float(row[1]), float(row[2])
            except ValueError:
                raise ValueError(f"row {i} needs two numeric signals") from None
            if not all(math.isfinite(v) and abs(v) <= 1e12 for v in (x, y)):
                raise ValueError(f"row {i} needs finite signals within +/-1e12")
            samples.append((x, y))
            times.append(int(row[0]))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("expected a UTF-8 CSV capture") from exc
    if len(samples) < WINDOW:
        raise ValueError(f"need at least {WINDOW} paired samples")
    period = times[1] - times[0]
    if not 1 <= period <= 10**9 or any(t != times[0] + i * period for i, t in enumerate(times)):
        raise ValueError("timestamps must have one positive integer interval of at most 10^9 us")
    return period, np.asarray(samples, dtype=float)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute score for the zero-lag and competing forward-lag checks."""
    x = a - a.mean()
    y = b - b.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(abs(x @ y) / norm) if norm > 0 else 0.0


def _window(block: np.ndarray, start: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"first_sample": start, "samples": len(block), "delay_samples": None}
    if len(block) < WINDOW:
        return {**row, "status": "incomplete"}
    if np.any(np.ptp(block, axis=0) == 0):
        return {**row, "status": "flat"}

    # Rescaling before centering bounds intermediate arithmetic. The statistic
    # is invariant to each channel's offset and positive scale.
    block = (block - block[0]) / np.ptp(block, axis=0)
    result = RootingAnalyzer().analyze(
        block,
        max_lag=MAX_LAG,
        n_surrogates=SURROGATES,
        random_state=SEED + start,
        method="lagged_correlation",
        surrogate_method="circular_shift",
        correction="max_statistic",
    )
    delay = int(result["effective_lag"][0, 1])
    score = float(result["score_matrix"][0, 1])
    p = float(result["adjusted_p_values"][0, 1])
    reverse = float(result["score_matrix"][1, 0])
    same = _correlation(block[:, 0], block[:, 1])
    runner_up = max(
        _correlation(block[:-lag, 0], block[lag:, 1])
        for lag in range(1, MAX_LAG + 1)
        if lag != delay
    )
    if not all(map(math.isfinite, (p, score, reverse, same, runner_up))):
        return {**row, "status": "invalid_score"}
    margin = score - max(same, reverse, runner_up)
    if margin < MIN_MARGIN:
        status = "ambiguous"
    elif p > ALPHA:
        status = "weak"
    else:
        status = "resolved"
        row["delay_samples"] = delay
    return {
        **row,
        "status": status,
        "best_forward_lag": delay,
        "forward_score": round(score, 6),
        "max_reverse_score": round(reverse, 6),
        "zero_lag_score": round(same, 6),
        "other_forward_score": round(runner_up, 6),
        "adjusted_p": p,
    }


def measure(raw: bytes) -> Dict[str, Any]:
    """Score every window and withhold the delay range unless all can be resolved."""
    period, samples = _parse(raw)
    windows = [_window(samples[i : i + WINDOW], i) for i in range(0, len(samples), WINDOW)]
    delays = [w["delay_samples"] * period for w in windows if w["delay_samples"] is not None]
    complete = len(delays) == len(windows)
    return {
        "settings": {
            "sample_period_us": period,
            "window_samples": WINDOW,
            "max_lag_samples": MAX_LAG,
            "surrogates": SURROGATES,
            "base_seed": SEED,
            "min_margin_milli": int(MIN_MARGIN * 1000),
            "alpha_milli": int(ALPHA * 1000),
        },
        "metrics": {
            "samples": len(samples),
            "windows": len(windows),
            "unresolved_windows": len(windows) - len(delays),
            "peak_delay_us": max(delays) if complete else None,
            "delay_span_us": max(delays) - min(delays) if complete else None,
        },
        "windows": windows,
    }


def _dump(value: Dict[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="drr-delay", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=["steady", "slip"])
    source.add_argument("--input", type=Path, help="CSV with time_us,reference,response")
    parser.add_argument("--subject", required=True, help="non-sensitive build ID")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="new directory including private CSV")
    target.add_argument(
        "--verify", type=Path, help="recompute and compare an existing directory without writing"
    )
    parser.add_argument("--max-delay-us", type=int, help="fail if any apparent delay exceeds this")
    args = parser.parse_args(argv)
    try:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.subject):
            raise ValueError(
                "invalid subject, use 1-64 letters, digits, dots, underscores or hyphens"
            )
        if args.max_delay_us is not None and args.max_delay_us < 0:
            raise ValueError("delay budget cannot be negative")
        if args.demo:
            raw = sample_trace(args.demo)
        else:
            if not args.input.is_file():
                raise ValueError("input must be a regular file")
            with args.input.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        result = measure(raw)
        details = _dump(result)
        metrics = result["metrics"]
        receipt = {
            "schema": "vers3dynamics.measurements/v1",
            "producer": "drr.delay/v1",
            "subject": args.subject,
            "origin": "synthetic" if args.demo else "provided",
            "input_sha256": _digest(raw),
            "details_sha256": _digest(details),
            "settings": result["settings"],
            "metrics": metrics,
        }
        report = render(_parse(raw)[1], result["windows"], receipt)
        files = (
            ("input.csv", raw),
            ("details.json", details),
            ("index.html", report),
            ("receipt.json", _dump(receipt)),
        )
        if args.verify is not None:
            for name, expected in files:
                path = args.verify / name
                if args.verify.is_symlink() or path.is_symlink() or not path.is_file():
                    raise ValueError(f"expected a regular {name}")
                with path.open("rb") as handle:
                    if handle.read(len(expected) + 1) != expected:
                        raise ValueError(f"{name} differs from recomputed evidence")
            print("Replay matched input, diagnostics, receipt and interactive report.")
        else:
            args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name, data in files:
                with (args.out / name).open("xb") as handle:
                    handle.write(data)
            print(f"Private timing explorer: {args.out / 'index.html'}")
        peak = metrics["peak_delay_us"]
        print(
            f"{args.subject} ({receipt['origin']}) | {metrics['windows']} windows | "
            f"{metrics['unresolved_windows']} unresolved | "
            f"peak apparent delay {str(peak) + ' us' if peak is not None else 'unknown'}"
        )
        return int(peak is None or (args.max_delay_us is not None and peak > args.max_delay_us))
    except (OSError, ValueError) as exc:
        print(f"drr-delay: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
