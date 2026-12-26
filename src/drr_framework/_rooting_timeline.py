"""Descriptive lead-lag scores on complete, trailing windows of a validated CSV."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from .rooting import RootingAnalyzer
from .topology_dynamics import root_distribution, root_migration, topology_drift
from .whitening import default_whitening_order


def rooting_timeline(
    data: np.ndarray,
    *,
    columns: Sequence[str],
    sampling_rate: float,
    times: Optional[np.ndarray],
    offset: int,
    window_size: int,
    step: int,
    max_lag: int,
    method: str,
) -> Dict[str, Any]:
    """Compare adjacent local score matrices, without testing or selecting edges."""
    if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= window_size:
        raise ValueError("timeline_step must be an integer from 1 through window_size.")
    # Leave at least three pairs even if a local filter uses the highest allowed order.
    trim = default_whitening_order(window_size) if method == "whitened_correlation" else 0
    if max_lag > window_size - trim - 3:
        raise ValueError(
            f"max_lag must be at most {window_size - trim - 3} for this timeline. "
            "Reduce --max-lag or increase --window-size."
        )

    analyzer = RootingAnalyzer()
    previous = None
    windows = []
    for start in range(0, len(data) - window_size + 1, step):
        block = data[start : start + window_size]
        first = start + offset
        last = first + window_size - 1
        row: Dict[str, Any] = {
            "first_sample": first,
            "last_sample": last,
            "first_time_seconds": times[first] if times is not None else first / sampling_rate,
            "last_time_seconds": times[last] if times is not None else last / sampling_rate,
            "strongest_pair": None,
            "root_share": None,
            "topology_drift": None,
            "root_migration": None,
        }
        windows.append(row)
        flat = np.flatnonzero(np.all(block == block[0], axis=0))
        if flat.size:
            row["status"] = "constant_channel"
            row["constant_channels"] = [columns[int(i)] for i in flat]
            previous = None
            continue

        result = analyzer.analyze(block, max_lag=max_lag, method=method, n_surrogates=0)
        scores = result["score_matrix"]
        if "whitening" in result:
            row["whitening_orders"] = dict(zip(columns, result["whitening"]["orders"]))
        peak = float(scores.max())
        if peak == 0:
            # The uniform fallback for an empty graph would imply measured shares.
            row["status"] = "no_score"
            previous = None
            continue

        row["root_share"] = dict(zip(columns, root_distribution(scores)))
        if previous is not None:
            row["topology_drift"] = topology_drift(previous, scores)
            row["root_migration"] = root_migration(previous, scores)
        previous = scores

        # Do not decide direction by column order or floating-point roundoff.
        pairs = np.argwhere(np.isclose(scores, peak, rtol=1e-12, atol=0))
        if len(pairs) != 1:
            row["status"] = "tied"
            continue
        source, target = map(int, pairs[0])
        lag = int(result["effective_lag"][source, target])
        row["status"] = "scored"
        row["strongest_pair"] = {
            "source": columns[source],
            "target": columns[target],
            "score": peak,
            "lag": lag,
            "lag_seconds": lag / sampling_rate,
        }

    return {
        "inference_available": False,
        "trailing_samples": (len(data) - window_size) % step,
        "windows": windows,
    }
