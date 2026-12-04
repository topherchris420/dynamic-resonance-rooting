"""Independent MIT-licensed accounting function for synthetic test cases."""

import numpy as np


def portfolio(returns, weights, cost_bps):
    """Weights are fractions of post-cost NAV, with residual cash earning zero."""
    r, w = np.asarray(returns, float), np.asarray(weights, float)
    if r.shape != w.shape or r.ndim != 2 or len(r) == 0:
        raise ValueError("Invalid portfolio shape")
    if not np.isfinite(r).all() or not np.isfinite(w).all() or (r <= -1).any():
        raise ValueError("Invalid returns or weights")
    if (w < 0).any() or (w.sum(axis=1) > 1 + 1e-12).any() or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid long/cash weights or costs")
    c = cost_bps / 10000.0
    drifted = np.zeros(r.shape[1])
    net, turnover, costs = [], [], []
    for daily, target in zip(r, w):
        fee = 0.0
        for _ in range(100):
            next_fee = c * float(np.abs((1 - fee) * target - drifted).sum())
            if abs(next_fee - fee) < 1e-14:
                fee = next_fee
                break
            fee = next_fee
        else:
            raise ValueError("Transaction-cost solver did not converge")
        traded = float(np.abs((1 - fee) * target - drifted).sum())
        gross = float(target @ daily)
        net.append((1 - fee) * (1 + gross) - 1)
        turnover.append(traded)
        costs.append(fee)
        drifted = target * (1 + daily) / (1 + gross)
    # Liquidate after the final holding return; fee is in terminal NAV units.
    exit_turnover = float(drifted.sum())
    exit_fee = c * exit_turnover
    terminal_before = 1 + net[-1]
    net[-1] = terminal_before * (1 - exit_fee) - 1
    turnover[-1] += terminal_before * exit_turnover
    costs[-1] += terminal_before * exit_fee
    return {
        "net": np.asarray(net),
        "turnover": np.asarray(turnover),
        "cost": np.asarray(costs),
        "gross": np.sum(r * w, axis=1),
    }
