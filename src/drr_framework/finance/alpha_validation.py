"""Prequential industry-rank forecasts and paired alpha/decay evaluation (DRR-ALPHA-VAL-001)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from drr_framework.finance.accounting import max_drawdown_from_returns, simulate_ledger
from drr_framework.finance.holdout.statistics import block_inference
from drr_framework.whitening import whiten_targets

MODELS = ("momentum", "ridge", "raw_peers", "whitened_peers", "adaptive")
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
LAG = 4
WINDOW = 120
TOP = 6


def rank_ic(scores, outcomes):
    """Rank correlation. A constant ranking conveys no directional information."""
    if not np.isfinite(scores).all() or not np.isfinite(outcomes).all():
        raise ValueError("Rank IC requires finite scores and outcomes")
    a, b = rankdata(scores), rankdata(outcomes)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def peer_score(block, target):
    """Signed direct lag-four lead from the three strongest other industries."""
    x, y = block[:-LAG], block[LAG:, target]
    centered = x - x.mean(axis=0)
    sd = centered.std(axis=0)
    scaled = centered / np.where(sd > 0, sd, 1)
    target_sd = y.std()
    if target_sd == 0:
        return 0.0
    corr = scaled.T @ ((y - y.mean()) / target_sd) / len(y)
    peers = np.arange(len(corr)) != target
    candidates = np.flatnonzero(peers)
    ids = candidates[np.argsort(-np.abs(corr[peers]), kind="stable")[:3]]
    current = (block[-1] - x.mean(axis=0)) / np.where(sd > 0, sd, 1)
    return float(target_sd * (current[ids] * corr[ids]).mean())


def base_scores(history):
    """The argument contains only 120 monthly rows available at the decision cutoff."""
    raw = np.asarray(history, float)
    if raw.shape != (WINDOW, 30) or not np.isfinite(raw).all() or (raw <= -1).any():
        raise ValueError("Require 120 complete months of decimal returns for 30 industries")
    rel = raw - raw.mean(axis=1, keepdims=True)
    scaler = StandardScaler().fit(rel[:-LAG])
    ridge = Ridge(alpha=10, solver="svd").fit(scaler.transform(rel[:-LAG]), rel[LAG:])
    blocks = whiten_targets(rel, max_order=3)
    paired = rel[-blocks.rows_used :]
    equal = raw.mean(axis=1)
    vol = np.array([equal[end - 12 : end].std(ddof=1) for end in range(12, WINDOW + 1)])
    regime = ("high" if vol[-1] > np.median(vol) else "low") + (
        "_up" if np.prod(1 + equal[-12:]) >= 1 else "_down"
    )
    return {
        "momentum": np.prod(1 + raw[-9:], axis=0) - 1,
        "ridge": ridge.predict(scaler.transform(rel[-1:]))[0],
        "raw_peers": np.array([peer_score(paired, j) for j in range(30)]),
        "whitened_peers": np.array([peer_score(blocks.blocks[j], j) for j in range(30)]),
    }, regime


def decay_state(edge):
    edge = np.asarray(edge, float)
    if edge.shape != (24,) or not np.isfinite(edge).all():
        raise ValueError("Need 24 matured monthly IC differences")
    prior, recent = float(edge[:12].mean()), float(edge[12:].mean())
    return {
        "prior_12_ic_edge": prior,
        "recent_12_ic_edge": recent,
        "decay_flag": prior > 0 and recent <= 0,
        "mix_whitened": bool(edge.mean() > 0 and recent > 0),
    }


def target_weights(scores):
    weights = np.zeros(len(scores))
    weights[np.argsort(-np.asarray(scores), kind="stable")[:TOP]] = 1 / TOP
    return weights


def forecast_record(available_returns, month, cache=None):
    """Use only rows through holding month minus four, including matured ICs.

    Share a cache only within a single immutable input vintage.
    """
    cutoff = month - LAG
    panel = available_returns.loc[:cutoff]
    if cache is None:
        cache = {}

    def scores(m):
        if m not in cache:
            end = m - LAG
            history = panel.loc[pd.period_range(end=end, periods=WINDOW, freq="M")]
            cache[m] = base_scores(history)
        return cache[m]

    past = pd.period_range(end=cutoff, periods=24, freq="M")
    edges = []
    for m in past:
        past_scores, _ = scores(m)
        outcome = panel.loc[m].to_numpy()
        edges.append(
            rank_ic(past_scores["whitened_peers"], outcome) - rank_ic(past_scores["ridge"], outcome)
        )
    state = decay_state(edges)
    base, regime = scores(month)
    ranked = {name: rankdata(vector).astype(float) for name, vector in base.items()}
    ranked["adaptive"] = (
        (ranked["ridge"] + ranked["whitened_peers"]) / 2
        if state["mix_whitened"]
        else ranked["ridge"]
    )
    return {
        "month": str(month),
        "information_through": str(cutoff),
        "industries": list(panel.columns),
        "regime": regime,
        **state,
        "scores": {k: v.tolist() for k, v in ranked.items()},
        "weights": {
            **{k: target_weights(v).tolist() for k, v in ranked.items()},
            "equal_weight": [1 / 30] * 30,
        },
    }


def six_factor_alpha(net_excess, factors):
    """Annual arithmetic intercept, HAC lag six with finite-sample correction."""
    import statsmodels.api as sm

    x = sm.add_constant(factors[FACTORS], has_constant="add")
    fit = sm.OLS(np.asarray(net_excess), x).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": True}, use_t=False
    )
    low, high = fit.conf_int().iloc[0]
    return {
        "annual_alpha": float(12 * fit.params.iloc[0]),
        "ci95": [float(12 * low), float(12 * high)],
    }


def evaluate_records(records, returns, factors):
    """Score exactly the supplied monthly records; never reconstruct or fit predictions."""
    months = pd.PeriodIndex([r["month"] for r in records], freq="M")
    if len(months) < 24 or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Evaluation requires at least 24 consecutive monthly forecasts")
    realized = returns.loc[months]
    factors = factors.loc[months]
    if not np.isfinite(realized).all().all() or not np.isfinite(factors).all().all():
        raise ValueError("Nonfinite evaluation returns or factors")
    y = realized.to_numpy()
    rf = factors.RF.to_numpy()
    paths, ic, ranks = {}, {}, {}
    for record in records:
        if record["industries"] != list(realized.columns):
            raise ValueError("Forecast industry order differs from evaluation data")
    summary = {}
    for name in (*MODELS, "equal_weight"):
        if name == "equal_weight":
            w = np.asarray([r["weights"][name] for r in records])
            if not np.array_equal(w, np.full(y.shape, 1 / y.shape[1])):
                raise ValueError("Invalid equal-weight comparator")
        else:
            s = np.asarray([r["scores"][name] for r in records])
            w = np.asarray([r["weights"][name] for r in records])
            if (
                s.shape != y.shape
                or not np.isfinite(s).all()
                or not np.array_equal(w, np.array([target_weights(row) for row in s]))
            ):
                raise ValueError(f"Invalid stored ranking or weights for {name}")
            ic[name] = np.array([rank_ic(a, b) for a, b in zip(s, y)])
            ranks[name] = s
        base, stress = [simulate_ledger(y, w, cost_bps=b, liquidate_at_end=True) for b in (10, 30)]
        paths[name] = base.net_returns
        summary[name] = {
            "net_cagr": float(base.nav[-1] ** (12 / len(y)) - 1),
            "stress_cagr": float(stress.nav[-1] ** (12 / len(y)) - 1),
            "stress_wealth_over_cash": float(stress.nav[-1] / np.prod(1 + rf)),
            "max_drawdown": max_drawdown_from_returns(base.net_returns),
            "total_turnover": float(base.turnover.sum()),
            **six_factor_alpha(base.net_returns - rf, factors),
        }
        if name in ic:
            summary[name]["mean_rank_ic"] = float(ic[name].mean())

    conventional = ("momentum", "ridge", "raw_peers")
    diffs = {"ic_vs_" + b: ic["adaptive"] - ic[b] for b in conventional}
    diffs.update(
        {"net_vs_" + b: paths["adaptive"] - paths[b] for b in (*conventional, "equal_weight")}
    )
    tests = block_inference(np.column_stack(list(diffs.values())), list(diffs), 6, 9999, 20261208)
    for t in tests:
        t["block_months"] = t.pop("block_days")
    regimes = np.array([r["regime"] for r in records])
    idx = np.arange(len(y))

    def subset(mask):
        return {
            "months": int(mask.sum()),
            "mean_adaptive_ic": float(ic["adaptive"][mask].mean()),
            "ic_gain_vs_ridge": float(diffs["ic_vs_ridge"][mask].mean()),
            "monthly_net_gain_vs_ridge": float(diffs["net_vs_ridge"][mask].mean()),
        }

    halves = [subset(idx < len(y) // 2), subset(idx >= len(y) // 2)]
    gates = {
        "seven_paired_comparisons": all(
            t["mean_improvement"] > 0 and t["p_holm"] <= 0.05 for t in tests
        ),
        "positive_lower_alpha_bound": summary["adaptive"]["ci95"][0] > 0,
        "positive_stress_growth_and_excess": summary["adaptive"]["stress_cagr"] > 0
        and summary["adaptive"]["stress_wealth_over_cash"] > 1,
        "both_halves_beat_ridge": all(
            h["ic_gain_vs_ridge"] > 0 and h["monthly_net_gain_vs_ridge"] > 0 for h in halves
        ),
    }
    # Test a frozen score against individual subsequent months, never against overlapping cumulative returns.
    persistence = {
        name: [
            float(np.mean([rank_ic(a, b) for a, b in zip(scores[: len(y) - lag], y[lag:])]))
            for lag in range(3)
        ]
        for name, scores in ranks.items()
    }
    outcome_ranks = np.array([rankdata(row) for row in y])
    whitened_edge = ic["whitened_peers"] - ic["ridge"]
    # Include the holding month in the twelve outcomes following the pre-month issue.
    forward_edges = np.convolve(whitened_edge, np.ones(12) / 12, mode="valid")
    alarm = np.array([r["decay_flag"] for r in records[: len(forward_edges)]])
    decay = {}
    for label, mask in (("flag", alarm), ("no_flag", ~alarm)):
        v = forward_edges[mask]
        decay[label] = {
            "eligible_months": len(v),
            "negative_next_12": int((v < 0).sum()),
            "mean_next_12_ic_edge": float(v.mean()) if len(v) else None,
        }
    return {
        "months": len(months),
        "from": str(months[0]),
        "through": str(months[-1]),
        "models": summary,
        "paired_six_factor_alpha_vs_ridge": six_factor_alpha(diffs["net_vs_ridge"], factors),
        "tests": tests,
        "gates": gates,
        "screen": "PASSED" if all(gates.values()) else "NOT_SUPPORTED",
        "halves": halves,
        "by_year": {str(year): subset(months.year == year) for year in sorted(set(months.year))},
        "by_regime": {v: subset(regimes == v) for v in sorted(set(regimes))},
        "industry_rank_ic": {
            industry: rank_ic(ranks["adaptive"][:, j], outcome_ranks[:, j])
            for j, industry in enumerate(realized.columns)
        },
        "persistence_ic_holding_plus_0_1_2": persistence,
        "months_blending_whitened": sum(bool(r["mix_whitened"]) for r in records),
        "decay_diagnostics": decay,
    }
