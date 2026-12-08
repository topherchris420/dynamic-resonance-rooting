#!/usr/bin/env python3
"""Copy the landing page's evidence numbers out of the committed artifacts.

    python scripts/sync_site_evidence.py          # rewrite index.html in place
    python scripts/sync_site_evidence.py --check  # exit 1 if the page is stale

``index.html`` carries a ``<script type="application/json" id="evidence-data">``
block. Every number the page shows about calibration, the dependent-noise null
study, or external evidence is read from that block, and that block is
generated here from ``results/expected``, as are the paired comparison of
whitened and lagged correlation (DRR-WR-001). ``tests/test_site_evidence.py``
fails when they drift.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "index.html"
CALIBRATION = ROOT / "results" / "expected" / "rooting_calibration_study.json"
QBO = ROOT / "results" / "expected" / "qbo_structural_change_benchmark.json"
DEPENDENT = ROOT / "results" / "expected" / "dependent_noise_null_study.json"
WHITENED = ROOT / "results" / "expected" / "whitened_rooting_study.json"
STATISTICS = (("lagged_correlation", "lagged"), ("whitened_correlation", "whitened"))
BLOCK = re.compile(
    r'(<script type="application/json" id="evidence-data">)(.*?)(</script>)', re.DOTALL
)


def _round(value: float) -> float:
    return round(float(value), 4)


def _significant(value: float) -> float:
    """Three significant figures, for p-values far below the 4-decimal rounding."""
    return float(f"{float(value):.3g}")


def _by_statistic(row: Dict[str, Any], events: Sequence[str], counts_only: bool = False):
    """One entry per statistic: rate, Wilson interval and count of each event."""
    shown: Dict[str, Dict[str, Any]] = {}
    for method, key in STATISTICS:
        entry: Dict[str, Any] = {}
        for event in events:
            measured = row["methods"][method].get(event)
            if measured is None:  # e.g. no exact edge to recover with the link cut
                continue
            entry[event + "_count"] = measured["count"]
            if not counts_only:
                entry[event] = _round(measured["rate"])
                entry[event + "_ci"] = [_round(bound) for bound in measured["ci95"]]
        shown[key] = entry
    return shown


def _whitened_evidence() -> Dict[str, Any]:
    study = json.loads(WHITENED.read_text(encoding="utf-8"))
    config = study["config"]
    sections = study["sections"]

    def coupled(row: Dict[str, Any]) -> Dict[str, Any]:
        paired = row["paired"]["exact"]
        return {
            "ar": row["ar"],
            "coupling": row["coupling"],
            "label": row["label"],
            **_by_statistic(row, ("exact", "reverse")),
            "paired": {
                "b": paired["b"],
                "c": paired["c"],
                "p_value": _significant(paired["p_value"]),
            },
        }

    walk = next(row for row in sections["size"] if row["id"] == "random_walk")
    random_walk = {}
    for method, key in STATISTICS:
        measured = walk["methods"][method]["any_edge"]
        random_walk[key] = {
            "rate": _round(measured["rate"]),
            "ci": [_round(bound) for bound in measured["ci95"]],
            "count": measured["count"],
        }

    hypotheses = []
    for hypothesis in study["hypotheses"]:
        entry = {
            "id": hypothesis["id"],
            "outcome": hypothesis["outcome"],
            "statement": hypothesis["statement"],
        }
        if hypothesis["outcome"] != "supported":
            entry["evidence"] = [
                {
                    "label": item["label"],
                    "b": item["b"],
                    "c": item["c"],
                    "adjusted_p_value": _significant(item["adjusted_p_value"]),
                }
                for item in hypothesis["evidence"]
                if "adjusted_p_value" in item
            ]
        hypotheses.append(entry)

    memory_cfg = config["sections"]["memory"]
    power_cfg = config["sections"]["power"]
    return {
        "source": "results/expected/whitened_rooting_study.json",
        "study_id": study["study_id"],
        "alpha": config["alpha"],
        "n_samples": config["n_samples"],
        "n_surrogates": config["n_surrogates"],
        "n_trials": memory_cfg["n_trials"],
        "power_trials": power_cfg["n_trials"],
        "size_trials": config["sections"]["size"]["n_trials"],
        "lab_trials": config["sections"]["lab"]["n_trials"],
        "coupling": memory_cfg["coupling"],
        "lag": memory_cfg["lag"],
        "power_ar": power_cfg["ar"],
        "memory": [coupled(row) for row in sections["memory"]],
        "power": [coupled(row) for row in sections["power"]],
        "random_walk": random_walk,
        "lab": [
            {
                "id": row["id"],
                "label": row["label"],
                **_by_statistic(row, ("exact", "reverse", "false_alarm"), counts_only=True),
            }
            for row in sections["lab"]
        ],
        "hypotheses": hypotheses,
        "supported": sum(h["outcome"] == "supported" for h in study["hypotheses"]),
        "total": len(study["hypotheses"]),
    }


def build_evidence() -> Dict[str, Any]:
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    qbo = json.loads(QBO.read_text(encoding="utf-8"))
    config = calibration["config"]

    size: Dict[float, Dict[str, Any]] = {}
    for row in calibration["size"]:
        entry = size.setdefault(row["ar_coefficient"], {"ar": row["ar_coefficient"]})
        entry[row["surrogate_method"]] = _round(row["family_wise_error"]["rate"])
        entry[row["surrogate_method"] + "_ci"] = [
            _round(bound) for bound in row["family_wise_error"]["ci95"]
        ]

    depth = {}
    for row in calibration["depth"]:
        if row["signal"] == "ar1_noise":
            key = f"ar1_{row['ar_coefficient']:.2f}"
        else:
            key = f"tone_amp_{row['amplitude']:.2f}"
        depth[key] = {
            "median": _round(row["depth_median"]),
            "q05": _round(row["depth_q05"]),
            "q95": _round(row["depth_q95"]),
        }

    dependent = json.loads(DEPENDENT.read_text(encoding="utf-8"))
    dependent_cfg = dependent["config"]
    nulls: Dict[str, Dict[str, Any]] = {}
    for row in dependent["size"]:
        entry = nulls.setdefault(
            row["process"],
            {"process": row["process"], "label": row["label"], "stationary": row["stationary"]},
        )
        entry[row["surrogate_method"]] = _round(row["family_wise_error"]["rate"])
        entry[row["surrogate_method"] + "_ci"] = [
            _round(bound) for bound in row["family_wise_error"]["ci95"]
        ]
    process_order = [spec["id"] for spec in dependent_cfg["size"]["processes"]]

    drr = next(model for model in qbo["models"] if model["role"] == "drr")
    return {
        "calibration": {
            "source": "results/expected/rooting_calibration_study.json",
            "alpha": config["alpha"],
            "n_samples": config["n_samples"],
            "n_surrogates": config["n_surrogates"],
            "size_trials": config["size"]["n_trials"],
            "power_trials": config["power"]["n_trials"],
            "power_lag": config["power"]["lag"],
            "size": [size[key] for key in sorted(size)],
            "power": [
                {
                    "coupling": row["coupling"],
                    "rate": _round(row["true_edge_at_true_lag"]["rate"]),
                    "ci": [_round(bound) for bound in row["true_edge_at_true_lag"]["ci95"]],
                }
                for row in calibration["power"]
            ],
            "depth": depth,
        },
        "dependent_noise": {
            "source": "results/expected/dependent_noise_null_study.json",
            "alpha": dependent_cfg["alpha"],
            "n_samples": dependent_cfg["n_samples"],
            "n_surrogates": dependent_cfg["n_surrogates"],
            "size_trials": dependent_cfg["size"]["n_trials"],
            "coupled_trials": dependent_cfg["coupled"]["n_trials"],
            "coupling": dependent_cfg["coupled"]["coupling"],
            "lag": dependent_cfg["coupled"]["lag"],
            "methods": dependent_cfg["surrogate_methods"],
            "size": [nulls[key] for key in process_order],
            "coupled": [
                {
                    "hurst": row["hurst"],
                    "method": row["surrogate_method"],
                    "rate": _round(row["true_edge_at_true_lag"]["rate"]),
                    "ci": [_round(bound) for bound in row["true_edge_at_true_lag"]["ci95"]],
                }
                for row in dependent["coupled"]
            ],
            "hypotheses": [
                {"id": h["id"], "outcome": h["outcome"]} for h in dependent["hypotheses"]
            ],
        },
        "qbo": {
            "source": "results/expected/qbo_structural_change_benchmark.json",
            "status": qbo["claim"]["status"],
            "reason": qbo["claim"]["reason"],
            "domain": qbo["claim"]["domain"],
            "tolerance": qbo["analysis"]["false_alarm_tolerance"],
            "drr_holdout_false_alarm_rate": _round(drr["holdout_false_alarm_rate"]),
            "unique_event_ids": qbo["unique_event_ids"],
        },
        "whitened": _whitened_evidence(),
    }


def render_block(evidence: Dict[str, Any]) -> str:
    return "\n" + json.dumps(evidence, indent=2, sort_keys=True) + "\n    "


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail instead of rewriting")
    args = parser.parse_args(argv)

    page = PAGE.read_text(encoding="utf-8")
    match = BLOCK.search(page)
    if match is None:
        print("index.html has no evidence block", file=sys.stderr)
        return 1
    fresh = render_block(build_evidence())
    if match.group(2) == fresh:
        print("index.html evidence is current")
        return 0
    if args.check:
        print("index.html evidence is stale; run scripts/sync_site_evidence.py", file=sys.stderr)
        return 1
    PAGE.write_text(page[: match.start(2)] + fresh + page[match.end(2) :], encoding="utf-8")
    print("index.html evidence updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
