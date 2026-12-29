#!/usr/bin/env python3
"""Copy the site's evidence numbers out of the committed artifacts.

    python scripts/sync_site_evidence.py          # rewrite both pages in place
    python scripts/sync_site_evidence.py --check  # exit 1 if either page is stale

``evidence.html`` charts the calibration study, the dependent-noise null study and
the paired comparison of whitened and lagged correlation (DRR-WR-001) from a
``<script type="application/json" id="evidence-data">`` block. ``index.html`` holds
the smaller block that the live lab quotes, and the scoreboard of every test on
data DRR did not generate, wins and losses alike. All of it is generated here from
``results/expected`` and ``experiments``. ``tests/test_site_evidence.py`` fails when
they drift.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "index.html"
CHARTS = ROOT / "evidence.html"
REPOSITORY = "https://github.com/topherchris420/dynamic-resonance-rooting/blob/main/"
CALIBRATION = ROOT / "results" / "expected" / "rooting_calibration_study.json"
QBO = ROOT / "results" / "expected" / "qbo_structural_change_benchmark.json"
DEPENDENT = ROOT / "results" / "expected" / "dependent_noise_null_study.json"
WHITENED = ROOT / "results" / "expected" / "whitened_rooting_study.json"
STATISTICS = (("lagged_correlation", "lagged"), ("whitened_correlation", "whitened"))
BLOCK = re.compile(
    r'(<script type="application/json" id="evidence-data">)(.*?)(</script>)', re.DOTALL
)
SCOREBOARD = re.compile(
    r"(<!-- outside-tests:start -->)(.*?)(<!-- outside-tests:end -->)", re.DOTALL
)
#: Where each outside test keeps its verdict and numbers.
OUTSIDE = {
    "hydraulic": "experiments/hydraulic_holdout/expected/results.json",
    "hydraulic_controls": "experiments/hydraulic_depth_controls/expected/results.json",
    "wind": "results/expected/qbo_structural_change_benchmark.json",
    "daily_forecast": "results/expected/financial_holdout/summary.json",
    "breakdown": "results/expected/lead_lag_breakdown/summary.json",
    "industries": "experiments/alpha_validation/rehearsal.json",
    "perpetuals": "results/expected/perp_alpha/holdout.json",
    "quotes": "experiments/quote_imbalance/summary.json",
}
WORDS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")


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


def build_home_evidence() -> Dict[str, Any]:
    """Only what the live lab quotes, so the home page stays light."""
    evidence = build_evidence()
    calibration, whitened = evidence["calibration"], evidence["whitened"]
    return {
        "calibration": {
            "source": calibration["source"],
            "alpha": calibration["alpha"],
            "size": calibration["size"][:1],
        },
        "whitened": {key: whitened[key] for key in ("source", "study_id", "lab_trials", "lab")},
    }


def _status(verdict: str) -> str:
    """One spelling for the verdicts the studies record."""
    status = verdict.lower().replace(" ", "_")
    if status not in {"supported", "not_supported"}:
        raise ValueError(f"Unexpected verdict: {verdict}")
    return status


def _percent(value: float, digits: int = 1) -> str:
    return f"{abs(100 * value):.{digits}f}%"


def _signed(value: float) -> str:
    return ("+" if value > 0 else "\N{MINUS SIGN}") + _percent(value)


def outside_tests() -> List[Dict[str, str]]:
    """Every test on data DRR did not generate, with the verdict its study recorded."""
    data = {k: json.loads((ROOT / v).read_text(encoding="utf-8")) for k, v in OUTSIDE.items()}

    hydraulic = data["hydraulic"]["primary"]
    cycles = sum(map(sum, hydraulic["arms"]["drr"]["confusion_true_by_predicted"]))
    controls = data["hydraulic_controls"]["primary"]["cycle"]["arms"]
    wind = data["wind"]
    wind_drr = next(model for model in wind["models"] if model["role"] == "drr")
    daily = data["daily_forecast"]
    breakdown = data["breakdown"]
    warned = next(e for e in breakdown["market"]["effects"] if e["method"] == "drr")
    industries = data["industries"]
    adaptive = industries["models"]["adaptive"]
    perpetuals = data["perpetuals"]
    primary = perpetuals["primary"]
    quotes = data["quotes"]["pooled"]
    if quotes["drr"]["trades"] or quotes["baseline"]["trades"]:
        raise ValueError("The quote study now has trades; rewrite its sentence.")
    if perpetuals["h2_drr_contribution"]["ci95_high"] >= 0:
        raise ValueError("DRR no longer significantly lowers the futures result; rewrite it.")
    if any(breakdown["simulation"]["gates"].values()):
        raise ValueError("A breakdown gate now passes; rewrite its sentence.")

    return [
        {
            "id": "hydraulic",
            "status": _status(hydraulic["comparison"]["classification"]),
            "title": "Reading the state of a hydraulic valve",
            "text": (
                f"Adding DRR to standard features raised the macro-F1 score from "
                f"{hydraulic['arms']['combined']['macro_f1']:.2f} to "
                f"{hydraulic['arms']['augmented']['macro_f1']:.2f} (1 is perfect) on {cycles} held-out "
                f"cycles from one test rig. The catch: in a later check on the same data, a "
                f"stronger frequency-based method scored "
                f"{controls['spectral70/trees/8']['macro_f1']:.2f} and DRR\u2019s depth score "
                f"{controls['depth/trees/8']['macro_f1']:.2f}. It has not been repeated on new "
                f"recordings."
            ),
            "report": "experiments/hydraulic_holdout/README.md",
        },
        {
            "id": "wind",
            "status": _status(wind["claim"]["status"]),
            "title": "Spotting disruptions in high-altitude winds",
            "text": (
                f"On {wind['dataset']['finite_months']} months of NOAA records, DRR raised a "
                f"false alarm in {_percent(wind_drr['holdout_false_alarm_rate'])} of the held-out "
                f"months with no known disruption. The limit was "
                f"{_percent(wind['analysis']['false_alarm_tolerance'], 0)}."
            ),
            "report": "docs/external-evidence.md",
        },
        {
            "id": "daily_forecast",
            "status": _status(daily["verdict"]),
            "title": "Forecasting daily Bitcoin and Ether returns",
            "text": (
                f"DRR cut the forecast error by "
                f"{_percent(daily['relative_mse_improvements']['ridge'], 2)} over "
                f"{daily['test_days']:,} held-out days. The bar was 1%."
            ),
            "report": "docs/financial-holdout.md",
        },
        {
            "id": "breakdown",
            "status": _status(breakdown["simulation"]["verdict"]),
            "title": "Warning when Bitcoin and Ether stop leading each other",
            "text": (
                f"DRR failed all {WORDS[len(breakdown['simulation']['gates'])].lower()} of its "
                f"simulated checks. On real prices it warned at {warned['warnings']} of "
                f"{warned['eligible_timestamps']} moments, too few to judge."
            ),
            "report": "docs/lead-lag-breakdown.md",
        },
        {
            "id": "industries",
            "status": _status(industries["screen"]),
            "title": "Rotating between 30 U.S. industries",
            "text": (
                f"Over {industries['months']} months the portfolio grew "
                f"{_percent(adaptive['net_cagr'])} a year after costs. Once standard market "
                f"factors are accounted for, that is {_percent(adaptive['annual_alpha'])} a year "
                f"below par (95% interval {_signed(adaptive['ci95'][0])} to "
                f"{_signed(adaptive['ci95'][1])})."
            ),
            "report": "experiments/alpha_validation/README.md",
        },
        {
            "id": "perpetuals",
            "status": _status(perpetuals["screen"]),
            "title": "Trading perpetual futures",
            "text": (
                f"The chosen strategy lost {_percent(primary['annual_mean_net'])} a year after "
                f"costs over {primary['days']:,} held-out days. Adding DRR made it significantly "
                f"worse."
            ),
            "report": "experiments/perp_alpha/README.md",
        },
        {
            "id": "quotes",
            "status": _status(data["quotes"]["screen"]),
            "title": "Trading five Nasdaq stocks from their quotes",
            "text": (
                f"Across {quotes['drr']['opportunities']:,} held-out decisions from one day in "
                f"{data['quotes']['session'][:4]}, neither DRR nor "
                f"the standard model saw a move big enough to cover its costs, so neither traded."
            ),
            "report": "experiments/quote_imbalance/README.md",
        },
    ]


def render_scoreboard(tests: Sequence[Dict[str, str]]) -> str:
    passed = sum(test["status"] == "supported" for test in tests)
    failed = len(tests) - passed
    rows = []
    for test in tests:
        good = test["status"] == "supported"
        mark, label = (
            ("\N{CHECK MARK}", "Supported") if good else ("\N{MULTIPLICATION X}", "Not supported")
        )
        rows.append(f"""          <li id="test-{test['id']}" data-status="{test['status']}">
            <p class="outcome-mark"><i aria-hidden="true">{mark}</i>{label}</p>
            <div>
              <h3>{html.escape(test['title'])}</h3>
              <p>{html.escape(test['text'], quote=False)}</p>
            </div>
            <a href="{REPOSITORY}{test['report']}" aria-label="Report: {html.escape(test['title'])}">Report</a>
          </li>""")
    listed = "\n".join(rows)
    return f"""
        <div class="section-heading">
          <h2 id="evidence-title">{WORDS[passed]} outside test{'' if passed == 1 else 's'} passed. {WORDS[failed]} did not.</h2>
          <p class="lede">Every test of DRR on data it did not generate that set its pass mark in advance. Each report says how to rerun it.</p>
        </div>
        <ul class="outcomes">
{listed}
        </ul>
"""


def render_block(evidence: Dict[str, Any]) -> str:
    return "\n" + json.dumps(evidence, indent=2, sort_keys=True) + "\n    "


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail instead of rewriting")
    args = parser.parse_args(argv)

    wanted = [
        (CHARTS, [(BLOCK, render_block(build_evidence()))]),
        (
            HOME,
            [
                (BLOCK, render_block(build_home_evidence())),
                (SCOREBOARD, render_scoreboard(outside_tests())),
            ],
        ),
    ]
    stale = False
    for page, parts in wanted:
        current = fresh = page.read_text(encoding="utf-8")
        for pattern, content in parts:
            match = pattern.search(fresh)
            if match is None:
                print(f"{page.name} has lost a generated block", file=sys.stderr)
                return 1
            fresh = fresh[: match.start(2)] + content + fresh[match.end(2) :]
        if fresh == current:
            print(f"{page.name} evidence is current")
        elif args.check:
            stale = True
            print(
                f"{page.name} evidence is stale; run scripts/sync_site_evidence.py",
                file=sys.stderr,
            )
        else:
            page.write_text(fresh, encoding="utf-8")
            print(f"{page.name} evidence updated")
    return int(stale)


if __name__ == "__main__":
    raise SystemExit(main())
