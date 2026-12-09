#!/usr/bin/env python3
"""Select, evaluate and audit the power of DRR-PERP-ALPHA-001.

Stages
    power     Minimum detectable alpha of the DRR-ALPHA-VAL-001 forward record.
    calibrate Simulated false-claim rate and five-year power of the e-process.
    select    Run every candidate on development and validation (data through the
              end of validation only) and apply the registered selection rule.
    evaluate  Run the committed selection once on the holdout and apply the gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from drr_framework.finance import perp_alpha as pa
from drr_framework.finance.eprocess import betting_eprocess, crossing_distribution
from drr_framework.finance.holdout.statistics import block_inference

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/perp_alpha"
PROTOCOL = json.loads((STUDY / "protocol.json").read_text())
PRIOR_SD = pa.TARGET_VOL / math.sqrt(pa.PERIODS_PER_YEAR)
METHOD_FILES = [
    "experiments/perp_alpha/protocol.json",
    "src/drr_framework/finance/perp_alpha.py",
    "src/drr_framework/finance/eprocess.py",
    "src/drr_framework/finance/accounting.py",
    "src/drr_framework/whitening.py",
    "scripts/run_perp_alpha.py",
    "scripts/fetch_perp_alpha_data.py",
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def method_digest() -> dict:
    files = {f: sha((ROOT / f).read_bytes()) for f in METHOD_FILES}
    return {"files": files, "sha256": sha(json.dumps(files, sort_keys=True).encode())}


def data_manifest(data_dir: Path) -> dict:
    main = json.loads((data_dir / "manifest.json").read_text())
    premium = json.loads((data_dir / "premium_manifest.json").read_text())
    out = {k: main[k] for k in ("through", "bars", "funding", "sources_sha256")}
    out["premium"] = {k: premium[k] for k in ("rows", "sha256", "sources_sha256")}
    return out


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def power_audit() -> dict:
    """Minimum detectable six-factor alpha of a 60-month DRR-ALPHA-VAL-001 record."""
    from statistics import NormalDist

    normal = NormalDist()
    rehearsal = json.loads((ROOT / "experiments/alpha_validation/rehearsal.json").read_text())
    months = rehearsal["months"]
    z = normal.inv_cdf(0.95) + normal.inv_cdf(0.80)
    out = {}
    for name in ("adaptive", "ridge", "momentum", "equal_weight"):
        low, high = rehearsal["models"][name]["ci95"]
        se_rehearsal = (high - low) / (2 * normal.inv_cdf(0.975))
        residual_vol = se_rehearsal * math.sqrt(months / 12)
        se_forward = residual_vol / math.sqrt(5)
        out[name] = {
            "annual_residual_vol": residual_vol,
            "forward_60m_alpha_se": se_forward,
            "mde_80pct_one_sided_5pct": z * se_forward,
            "power_if_true_alpha_2pct": 1 - normal.cdf(normal.inv_cdf(0.95) - 0.02 / se_forward),
        }
    return {
        "source": "experiments/alpha_validation/rehearsal.json (312 months, HAC 95% intervals)",
        "assumption": "Forward residual volatility equals the rehearsal estimate; SE scales with 1/sqrt(years).",
        "models": out,
        "information_ratio_for_80pct_power_in_5_years": z / math.sqrt(5),
    }


def calibrate(replicates: int = 2000, horizon: int = 1826, seed: int = 20261209) -> dict:
    """False claims under martingale-difference nulls; crossings under fixed Sharpe ratios."""
    rng = np.random.default_rng(seed)
    sd = PRIOR_SD

    def heavy(n):
        return sd * rng.standard_t(3, n) / np.sqrt(3)

    def clustered(n):
        x, var = np.empty(n), sd * sd
        for i in range(n):
            x[i] = np.sqrt(var) * rng.standard_normal()
            var = 0.05 * sd * sd + 0.85 * var + 0.10 * x[i] ** 2
        return x

    def rate(draw):
        return float(
            np.mean(
                [betting_eprocess(draw(), sd).crossed_at is not None for _ in range(replicates)]
            )
        )

    out = {
        "horizon_days": horizon,
        "replicates": replicates,
        "seed": seed,
        "daily_sd": sd,
        "null_student_t3": rate(lambda: heavy(horizon)),
        "null_garch_1_1": rate(lambda: clustered(horizon)),
        "power_student_t3": {},
    }
    for sharpe in (0.5, 1.0, 1.5, 2.0):
        mu = sharpe * pa.TARGET_VOL / pa.PERIODS_PER_YEAR
        out["power_student_t3"][str(sharpe)] = rate(lambda mu=mu: heavy(horizon) + mu)
    return out


def run_candidate(book, panel, subset, kappa, first, last):
    targets = pa.target_path(book, subset, kappa, first, last)
    return {bps: pa.run_book(panel, targets, first, bps) for bps in (pa.BASE_BPS, pa.STRESS_BPS)}


def period_days(panel, name):
    start, end = PROTOCOL["periods"][name]
    return panel.index(start), panel.index(end)


def summarize(runs):
    base, stress = runs[pa.BASE_BPS], runs[pa.STRESS_BPS]
    out = pa.describe(base)
    out["stress"] = {k: pa.describe(stress)[k] for k in ("annual_mean_net", "sharpe", "net_cagr")}
    return out


def select(data_dir: Path, output_dir: Path) -> dict:
    panel = pa.load_panel(data_dir, through=PROTOCOL["periods"]["validation"][1])
    book = pa.SignalBook(panel)
    trials = []
    for subset, kappa in pa.candidates():
        row = {
            "candidate": pa.candidate_name(subset, kappa),
            "components": list(subset),
            "kappa": kappa,
        }
        for period in ("development", "validation"):
            first, last = period_days(panel, period)
            row[period] = summarize(run_candidate(book, panel, subset, kappa, first, last))
        trials.append(row)
        print(row["candidate"], round(row["validation"]["sharpe"], 3), flush=True)
    best = max(range(len(trials)), key=lambda i: (trials[i]["validation"]["sharpe"], -i))
    result = {
        "study": pa.STUDY,
        "rule": PROTOCOL["selection"],
        "selected": trials[best]["candidate"],
        "selected_components": trials[best]["components"],
        "selected_kappa": trials[best]["kappa"],
        "trials": trials,
        "method": method_digest(),
        "data_manifest": data_manifest(data_dir),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write(output_dir / "selection.json", result)
    return result


def drr_pair(components):
    """Candidate pair isolating the DRR component, as registered."""
    others = tuple(c for c in components if c != "drr")
    if not others:
        others = ("carry",)
    with_drr = tuple(c for c in pa.COMPONENTS if c in others or c == "drr")
    return with_drr, others


def evaluate(data_dir: Path, selection: dict, output_dir: Path) -> dict:
    panel = pa.load_panel(data_dir, through=PROTOCOL["periods"]["holdout"][1])
    book = pa.SignalBook(panel)
    first, last = period_days(panel, "holdout")
    factors = pa.factor_returns(book, first, last)
    selected = (tuple(selection["selected_components"]), selection["selected_kappa"])
    rows, base_paths = {}, {}
    for subset, kappa in pa.candidates():
        name = pa.candidate_name(subset, kappa)
        runs = run_candidate(book, panel, subset, kappa, first, last)
        base_paths[(subset, kappa)] = runs[pa.BASE_BPS].net
        rows[name] = summarize(runs)
        rows[name]["alpha_mkt_size_mom"] = pa.factor_alpha(
            runs[pa.BASE_BPS].net, factors, ["MKT", "SIZE", "MOM"]
        )
        rows[name]["alpha_btc"] = pa.factor_alpha(runs[pa.BASE_BPS].net, factors, ["BTC"])
        print(name, round(rows[name]["sharpe"], 3), flush=True)
    name = pa.candidate_name(*selected)
    primary = rows[name]
    net = base_paths[selected]
    half = len(net) // 2
    halves = [float(net[:half].mean() * 365), float(net[half:].mean() * 365)]
    gates = {
        "G1_alpha_positive_p_le_0.05": primary["alpha_mkt_size_mom"]["annual_alpha"] > 0
        and primary["alpha_mkt_size_mom"]["p_one_sided"] <= 0.05,
        "G2_stress_mean_and_growth_positive": primary["stress"]["annual_mean_net"] > 0
        and primary["stress"]["net_cagr"] > 0,
        "G3_both_halves_positive": all(h > 0 for h in halves),
    }
    with_drr, without = drr_pair(selected[0])
    diff = base_paths[(with_drr, selected[1])] - base_paths[(without, selected[1])]
    h2 = block_inference(diff[:, None], ["drr_increment"], 20, 9999, 20261209)[0]
    h2.update(
        with_drr=pa.candidate_name(with_drr, selected[1]),
        without=pa.candidate_name(without, selected[1]),
    )
    eproc = betting_eprocess(net, PRIOR_SD)
    plan = {
        "half_holdout_mean": crossing_distribution(
            net, 1826, PRIOR_SD, mean_shift=net.mean() / 2, replicates=2000, seed=20261209
        ),
        "full_holdout_mean": crossing_distribution(
            net, 1826, PRIOR_SD, replicates=2000, seed=20261209
        ),
        "zero_mean_size_check": crossing_distribution(
            net, 1826, PRIOR_SD, mean_shift=0.0, replicates=2000, seed=20261209
        ),
    }
    result = {
        "study": pa.STUDY,
        "holdout": PROTOCOL["periods"]["holdout"],
        "selected": name,
        "primary": primary,
        "halves_annual_mean_net": halves,
        "gates": gates,
        "screen": "SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED",
        "h2_drr_contribution": h2,
        "eprocess_rehearsal": eproc.summary(),
        "forward_planning_60_months": plan,
        "factor_means_annual": {k: float(v * 365) for k, v in factors.mean().items()},
        "all_candidates": rows,
        "method": method_digest(),
        "selection_sha256": sha(json.dumps(selection, sort_keys=True).encode()),
        "data_manifest": data_manifest(data_dir),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write(output_dir / "holdout.json", result)
    np.savetxt(output_dir / "selected_daily_net.csv", net, fmt="%.12f")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["power", "calibrate", "select", "evaluate"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--selection", type=Path, default=STUDY / "selection.json")
    args = parser.parse_args()
    if args.stage == "power":
        print(json.dumps(power_audit(), indent=2))
        return
    if args.stage == "calibrate":
        print(json.dumps(calibrate(), indent=2))
        return
    if args.data_dir is None or args.output_dir is None:
        parser.error("--data-dir and --output-dir are required")
    if args.stage == "select":
        result = select(args.data_dir, args.output_dir)
        print(json.dumps({"selected": result["selected"]}))
    else:
        selection = json.loads(args.selection.read_text())
        result = evaluate(args.data_dir, selection, args.output_dir)
        print(json.dumps({k: result[k] for k in ("selected", "gates", "screen")}, indent=2))


if __name__ == "__main__":
    main()
