"""Market-neutral perpetual-futures book with a prospective alpha test (DRR-PERP-ALPHA-001).

Timing. A signal for holding day ``h`` uses daily bars and funding through day
``h - 2`` (UTC). The provider publishes day ``d`` during day ``d + 1``, so an issuer
working from public archives can seal the day-``h`` target before ``h`` opens. The
position is traded at the open of ``h`` (the close of ``h - 1``) and held for the day.

Signals use only archives the provider publishes every day: daily bars and the
hourly premium index. Funding archives appear only after each month ends, so
funding enters the realized P&L but never a signal.

Returns. A perpetual has no cash leg, so its price return is already an excess
return. Holding weight ``w`` over day ``h`` earns ``w * (r_h - f_h)``, where ``f_h``
is the sum of funding rates settled while the position is open: events after the
opening of ``h`` up to and including the opening of ``h + 1``. Longs pay positive
funding; shorts receive it.

Costs. Every unit of traded notional pays ``cost_bps`` (taker fee plus spread and
slippage) through the repository's fixed-point commission convention. Targets are
fractions of post-cost NAV, and held weights drift with prices between trades.
"""

from __future__ import annotations

import gzip
import io
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from drr_framework.finance.accounting import _solve_fee, max_drawdown_from_returns
from drr_framework.whitening import whiten_targets

STUDY = "DRR-PERP-ALPHA-001"
UNIVERSE = 30
MIN_UNIVERSE = 15
CLOSES = 121
VOLUME_DAYS = 30
CARRY_DAYS = 7
MOMENTUM_DAYS = 28
RISK_DAYS = 60
LAG = 2
WHITEN_ORDER = 3
PEERS = 3
TARGET_VOL = 0.20
MAX_GROSS = 3.0
PERIODS_PER_YEAR = 365
BASE_BPS = 8.0
STRESS_BPS = 15.0
COMPONENTS = ("carry", "momentum", "drr")
KAPPAS = (0.5, 0.2)
WARMUP_DAYS = 30
HAC_LAGS = 10
FUNDING_TOLERANCE_MS = 300_000
PREMIUM_MIN_HOURS = 12
#: The provider's premium archive has exchange-wide gaps of up to four days.
PREMIUM_MIN_DAYS = 3
PREMIUM_SUPERSET = 60
DAY_MS = 86_400_000
#: Stablecoin and fiat bases: their perpetuals carry no directional risk to rank.
EXCLUDED_BASES = frozenset(
    {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "USDE", "PYUSD", "USD1", "EUR", "AEUR"}
)


def candidates() -> List[Tuple[Tuple[str, ...], float]]:
    """Registered order: every nonempty component subset, then each smoothing rate."""
    subsets = [c for k in (1, 2, 3) for c in combinations(COMPONENTS, k)]
    return [(subset, kappa) for subset in subsets for kappa in KAPPAS]


def candidate_name(subset: Sequence[str], kappa: float) -> str:
    return "+".join(subset) + f"@k{kappa:g}"


@dataclass(frozen=True)
class Panel:
    """Aligned daily arrays of shape ``(days, symbols)``; NaN marks no bar or no event."""

    dates: pd.DatetimeIndex
    symbols: Tuple[str, ...]
    close: np.ndarray
    volume: np.ndarray
    funding: np.ndarray
    premium: np.ndarray

    @property
    def price_returns(self) -> np.ndarray:
        r = np.full_like(self.close, np.nan)
        r[1:] = self.close[1:] / self.close[:-1] - 1.0
        return r

    @property
    def net_returns(self) -> np.ndarray:
        """Return of a long position after funding; missing funding counts as zero."""
        return self.price_returns - np.nan_to_num(self.funding)

    def index(self, date) -> int:
        position = self.dates.get_indexer([pd.Timestamp(date)])[0]
        if position < 0:
            raise KeyError(f"{date} is outside the panel")
        return int(position)


def funding_day(calc_time_ms: np.ndarray) -> np.ndarray:
    """Holding day (days since epoch) that pays a funding event.

    An event at the opening of day ``D + 1`` (allowing a few minutes of settlement
    lag) is paid by positions held over day ``D``.
    """
    return (np.asarray(calc_time_ms, dtype=np.int64) - FUNDING_TOLERANCE_MS) // DAY_MS


def _read(path):
    with gzip.open(path, "rb") as stream:
        return pd.read_csv(
            io.BytesIO(stream.read()),
            dtype={"symbol": str, "date": str},
            float_precision="round_trip",
        )


def close_eligible(close: np.ndarray) -> np.ndarray:
    """``(days, symbols)``: 121 consecutive closes end on each day."""
    counts = np.vstack([np.zeros(close.shape[1], np.int64), np.isfinite(close).cumsum(0)])
    ok = np.zeros(close.shape, bool)
    ok[CLOSES - 1 :] = (counts[CLOSES:] - counts[:-CLOSES]) == CLOSES
    return ok


def premium_superset(bars: pd.DataFrame) -> List[str]:
    """Symbols ever among the 60 most liquid close-eligible perpetuals.

    The universe takes 30 of these, so premium-index archives are needed only for
    this superset. :class:`SignalBook` checks that the superset sufficed.
    """
    bars = bars[~bars.symbol.str[:-4].isin(EXCLUDED_BASES)]
    close = bars.pivot(index="date", columns="symbol", values="close")
    volume = bars.pivot(index="date", columns="symbol", values="quote_volume")
    dates = pd.date_range(close.index.min(), close.index.max(), freq="D").strftime("%Y-%m-%d")
    close, volume = close.reindex(dates), volume.reindex(dates)
    ok = close_eligible(close.to_numpy(float))
    liquid = volume.rolling(VOLUME_DAYS, min_periods=VOLUME_DAYS).median().to_numpy()
    liquid = np.where(ok & np.isfinite(liquid), liquid, -np.inf)
    rank = (-liquid).argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
    chosen = (rank < PREMIUM_SUPERSET) & np.isfinite(liquid)
    return sorted(close.columns[chosen.any(axis=0)])


def load_panel(data_dir, through=None) -> Panel:
    """Build the panel from a fetched vintage (bars, funding and premium files)."""
    from pathlib import Path

    data_dir = Path(data_dir)
    bars = _read(data_dir / "bars.csv.gz")
    events = _read(data_dir / "funding.csv.gz")
    premium_rows = _read(data_dir / "premium.csv.gz")
    bars = bars[~bars.symbol.str[:-4].isin(EXCLUDED_BASES)]
    if through is not None:
        bars = bars[bars.date <= str(through)]
    dates = pd.date_range(bars.date.min(), bars.date.max(), freq="D")
    symbols = tuple(sorted(bars.symbol.unique()))
    close = bars.pivot(index="date", columns="symbol", values="close")
    close.index = pd.DatetimeIndex(close.index)
    close = close.reindex(index=dates, columns=symbols)
    volume = bars.pivot(index="date", columns="symbol", values="quote_volume")
    volume.index = pd.DatetimeIndex(volume.index)
    volume = volume.reindex(index=dates, columns=symbols)
    events = events[events.symbol.isin(symbols)]
    day = funding_day(events.calc_time_ms.to_numpy())
    epoch = (dates[0] - pd.Timestamp("1970-01-01")).days
    row = day - epoch
    keep = (row >= 0) & (row < len(dates))
    funding = np.full((len(dates), len(symbols)), np.nan)
    col = pd.Index(symbols).get_indexer(events.symbol.to_numpy())
    sums = (
        pd.DataFrame({"r": row[keep], "c": col[keep], "f": events.rate.to_numpy()[keep]})
        .groupby(["r", "c"])
        .f.sum()
    )
    funding[sums.index.get_level_values(0), sums.index.get_level_values(1)] = sums.to_numpy()
    premium_rows = premium_rows[premium_rows.hours >= PREMIUM_MIN_HOURS]
    premium = premium_rows.pivot(index="date", columns="symbol", values="mean_premium")
    premium.index = pd.DatetimeIndex(premium.index)
    premium = premium.reindex(index=dates, columns=symbols).to_numpy(float)
    values = close.to_numpy(float)
    if (values[np.isfinite(values)] <= 0).any():
        raise ValueError("Nonpositive close price")
    return Panel(dates, symbols, values, volume.to_numpy(float), funding, premium)


def normalized_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks mapped linearly onto [-1, 1]; ties share their average rank."""
    n = len(values)
    return (rankdata(values) - 1.0) / (n - 1.0) * 2.0 - 1.0


def peer_score(block: np.ndarray, target: int, lag: int = LAG) -> float:
    """Signed direct lag-``lag`` lead from the ``PEERS`` strongest other assets.

    The DRR-ALPHA-VAL-001 peer score with a daily lag: average signed correlation
    times each leader's latest standardized shock, in units of the target's SD.
    """
    x, y = block[:-lag], block[lag:, target]
    centered = x - x.mean(axis=0)
    sd = centered.std(axis=0)
    scaled = centered / np.where(sd > 0, sd, 1)
    target_sd = y.std()
    if target_sd == 0:
        return 0.0
    corr = scaled.T @ ((y - y.mean()) / target_sd) / len(y)
    others = np.flatnonzero(np.arange(len(corr)) != target)
    ids = others[np.argsort(-np.abs(corr[others]), kind="stable")[:PEERS]]
    current = (block[-1] - x.mean(axis=0)) / np.where(sd > 0, sd, 1)
    return float(target_sd * (current[ids] * corr[ids]).mean())


@dataclass(frozen=True)
class DaySignal:
    """Everything decided at the close of one signal day."""

    members: np.ndarray  # panel column indices of the universe
    ranks: Dict[str, np.ndarray]  # component -> normalized rank per member
    desired: Dict[Tuple[str, ...], np.ndarray]  # subset -> weights per member
    volume_rank: np.ndarray  # 0 = most liquid
    momentum: np.ndarray


class SignalBook:
    """Signals computed lazily per day from data through that day only."""

    def __init__(self, panel: Panel):
        self.panel = panel
        self._close_ok = close_eligible(panel.close)
        has_premium = np.isfinite(panel.premium).astype(np.int64)
        self._premium_count = np.vstack(
            [np.zeros(len(panel.symbols), np.int64), has_premium.cumsum(0)]
        )
        self._median_volume = (
            pd.DataFrame(panel.volume).rolling(VOLUME_DAYS, min_periods=VOLUME_DAYS).median()
        ).to_numpy()
        self._returns = panel.price_returns
        self._cache: Dict[int, DaySignal] = {}

    def _window_count(self, counts, t, days):
        return counts[t + 1] - counts[t + 1 - days]

    def eligible(self, t: int) -> np.ndarray:
        if t + 1 < CLOSES:
            return np.zeros(len(self.panel.symbols), bool)
        ok = self._close_ok[t] & np.isfinite(self._median_volume[t])
        return ok & (self._window_count(self._premium_count, t, CARRY_DAYS) >= PREMIUM_MIN_DAYS)

    def _superset_sufficed(self, t: int, members: np.ndarray) -> None:
        """Every close-eligible symbol more liquid than the last member has premium data."""
        liquid = np.where(self._close_ok[t], self._median_volume[t], np.nan)
        floor = liquid[members].min()
        richer = np.flatnonzero(np.nan_to_num(liquid, nan=-np.inf) >= floor)
        if len(richer) > PREMIUM_SUPERSET:
            raise ValueError("Premium superset too small for this universe")

    def signal(self, t: int) -> DaySignal:
        if t in self._cache:
            return self._cache[t]
        candidates_ = np.flatnonzero(self.eligible(t))
        if len(candidates_) < MIN_UNIVERSE:
            result = DaySignal(np.array([], int), {}, {}, np.array([], int), np.array([]))
            self._cache[t] = result
            return result
        liquidity = self._median_volume[t, candidates_]
        order = np.lexsort((candidates_, -liquidity))
        members = candidates_[order[:UNIVERSE]]
        self._superset_sufficed(t, members)
        n = len(members)
        returns = self._returns[t - CLOSES + 2 : t + 1, members]  # 120 daily price returns
        premium = self.panel.premium[t - CARRY_DAYS + 1 : t + 1, members]
        close = self.panel.close
        momentum = close[t, members] / close[t - MOMENTUM_DAYS, members] - 1.0
        relative = returns - returns.mean(axis=1, keepdims=True)
        whitened = whiten_targets(relative, max_order=WHITEN_ORDER)
        raw = {
            "carry": -np.nanmean(premium, axis=0),
            "momentum": momentum,
            "drr": np.array([peer_score(whitened.blocks[j], j) for j in range(n)]),
        }
        ranks = {name: normalized_ranks(value) for name, value in raw.items()}
        recent = returns[-RISK_DAYS:]
        market = recent.mean(axis=1)
        market_c = market - market.mean()
        beta = (recent - recent.mean(axis=0)).T @ market_c / (market_c @ market_c)
        desired = {}
        for subset in {c for c, _ in candidates()}:
            score = np.mean([ranks[name] for name in subset], axis=0)
            w = score - score.mean()
            gross = np.abs(w).sum()
            if gross == 0:
                desired[subset] = np.zeros(n)
                continue
            w = w / gross
            w = w - (w @ beta) / n
            vol = np.std(recent @ w, ddof=1) * np.sqrt(PERIODS_PER_YEAR)
            if not vol > 0:
                desired[subset] = np.zeros(n)
                continue
            scale = min(TARGET_VOL / vol, MAX_GROSS / np.abs(w).sum())
            desired[subset] = scale * w
        # Members are already in liquidity order, so position is the volume rank.
        result = DaySignal(members, ranks, desired, np.arange(n), momentum)
        self._cache[t] = result
        return result

    def desired_vector(self, t: int, subset: Tuple[str, ...]) -> np.ndarray:
        out = np.zeros(len(self.panel.symbols))
        day = self.signal(t)
        if len(day.members):
            out[day.members] = day.desired[subset]
        return out


def target_path(book: SignalBook, subset, kappa, first_day: int, last_day: int) -> np.ndarray:
    """Exponentially smoothed targets for holding days ``first_day..last_day``.

    Smoothing starts ``WARMUP_DAYS`` signal days earlier from zero. It uses
    signals only, so an issuer can reproduce any day's target before it opens.
    Bar availability on the holding day is applied later, by the ledger.
    """
    n_days = last_day - first_day + 1
    state = np.zeros(len(book.panel.symbols))
    out = np.empty((n_days, len(state)))
    for h in range(first_day - WARMUP_DAYS, last_day + 1):
        state = (1.0 - kappa) * state + kappa * book.desired_vector(h - LAG, subset)
        if h >= first_day:
            out[h - first_day] = state
    return out


@dataclass(frozen=True)
class BookResult:
    net: np.ndarray
    gross: np.ndarray
    funding: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    gross_exposure: np.ndarray
    net_exposure: np.ndarray
    forced_exits: int
    missing_funding_positions: int


def run_book(
    panel: Panel,
    targets: np.ndarray,
    first_day: int,
    cost_bps: float,
    liquidate_at_end: bool = True,
) -> BookResult:
    """Trade from drifted holdings to each day's target; start in cash, liquidate at end.

    A name with no bar on the holding day cannot be held: its target is set to
    zero and it is exited at the previous close. An all-NaN target row (a missed
    forward record) holds the drifted book.
    """
    rate = cost_bps / 10_000.0
    n_days, n_assets = targets.shape
    price = panel.price_returns[first_day : first_day + n_days]
    funding = panel.funding[first_day : first_day + n_days]
    held = np.zeros(n_assets)
    out = {
        k: np.zeros(n_days) for k in ("net", "gross", "funding", "turnover", "costs", "gx", "nx")
    }
    forced = missing = 0
    for day in range(n_days):
        tradable = np.isfinite(price[day])
        wanted = held if np.isnan(targets[day]).all() else targets[day]
        target = np.where(tradable, wanted, 0.0)
        forced += int(np.count_nonzero(~tradable & (held != 0)))
        missing += int(np.count_nonzero((target != 0) & ~np.isfinite(funding[day])))
        fee = _solve_fee(target, held, rate)
        traded = float(np.abs((1.0 - fee) * target - held).sum())
        fee = rate * traded
        r = np.where(tradable, price[day], 0.0)
        f = np.where(np.isfinite(funding[day]), funding[day], 0.0)
        pay = float(target @ f)
        day_gross = float(target @ r) - pay
        growth = 1.0 + day_gross
        if growth <= 0:
            raise ValueError(f"Book wiped out on {panel.dates[first_day + day].date()}")
        out["net"][day] = (1.0 - fee) * growth - 1.0
        out["gross"][day] = day_gross
        out["funding"][day] = -pay
        out["turnover"][day] = traded
        out["costs"][day] = fee
        out["gx"][day] = np.abs(target).sum()
        out["nx"][day] = target.sum()
        held = target * (1.0 + r) / growth
    exit_turnover = float(np.abs(held).sum()) if liquidate_at_end else 0.0
    terminal = 1.0 + out["net"][-1]
    out["net"][-1] = terminal * (1.0 - rate * exit_turnover) - 1.0
    out["turnover"][-1] += terminal * exit_turnover
    out["costs"][-1] += terminal * rate * exit_turnover
    return BookResult(
        out["net"],
        out["gross"],
        out["funding"],
        out["turnover"],
        out["costs"],
        out["gx"],
        out["nx"],
        forced,
        missing,
    )


def factor_returns(book: SignalBook, first_day: int, last_day: int) -> pd.DataFrame:
    """Gross daily crypto factors from the same universe and timing as the book.

    MKT is the equal-weight universe net return. SIZE is the less liquid half minus
    the more liquid half. MOM is the top third minus the bottom third by 28-day
    return. Members without a bar on the holding day are left out of that day.
    """
    net = book.panel.net_returns
    btc = book.panel.symbols.index("BTCUSDT")
    rows = []
    for h in range(first_day, last_day + 1):
        day = book.signal(h - LAG)
        if not len(day.members):
            raise ValueError("A factor day has no universe")
        r = net[h, day.members]
        ok = np.isfinite(r)
        n = len(day.members)
        small = day.volume_rank >= n // 2
        order = np.argsort(day.momentum, kind="stable")
        third = n // 3
        top = np.zeros(n, bool)
        bottom = np.zeros(n, bool)
        top[order[-third:]] = True
        bottom[order[:third]] = True
        rows.append(
            {
                "MKT": r[ok].mean(),
                "SIZE": r[ok & small].mean() - r[ok & ~small].mean(),
                "MOM": r[ok & top].mean() - r[ok & bottom].mean(),
                "BTC": net[h, btc],
            }
        )
    return pd.DataFrame(rows, index=book.panel.dates[first_day : last_day + 1])


def factor_alpha(net: np.ndarray, factors: pd.DataFrame, columns: Sequence[str]) -> dict:
    """Annualized intercept, HAC (Bartlett, 10 lags) normal interval and one-sided p."""
    import statsmodels.api as sm
    from scipy.stats import norm

    x = sm.add_constant(factors[list(columns)].to_numpy(), has_constant="add")
    fit = sm.OLS(np.asarray(net), x).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS, "use_correction": True}, use_t=False
    )
    low, high = fit.conf_int()[0]
    z = fit.params[0] / fit.bse[0]
    return {
        "annual_alpha": float(PERIODS_PER_YEAR * fit.params[0]),
        "ci95": [float(PERIODS_PER_YEAR * low), float(PERIODS_PER_YEAR * high)],
        "z": float(z),
        "p_one_sided": float(norm.sf(z)),
        "betas": {c: float(b) for c, b in zip(columns, fit.params[1:])},
    }


def describe(result: BookResult) -> dict:
    net = result.net
    mean, sd = net.mean(), net.std(ddof=1)
    years = len(net) / PERIODS_PER_YEAR
    wealth = float(np.prod(1.0 + net))
    return {
        "days": len(net),
        "annual_mean_net": float(PERIODS_PER_YEAR * mean),
        "annual_vol": float(np.sqrt(PERIODS_PER_YEAR) * sd),
        "sharpe": float(np.sqrt(PERIODS_PER_YEAR) * mean / sd) if sd > 0 else 0.0,
        "net_cagr": float(wealth ** (1 / years) - 1) if wealth > 0 else -1.0,
        "max_drawdown": max_drawdown_from_returns(net),
        "annual_funding": float(PERIODS_PER_YEAR * result.funding.mean()),
        "annual_costs": float(PERIODS_PER_YEAR * result.costs.mean()),
        "mean_daily_turnover": float(result.turnover.mean()),
        "mean_gross_exposure": float(result.gross_exposure.mean()),
        "mean_net_exposure": float(result.net_exposure.mean()),
        "worst_day": float(net.min()),
        "forced_exits": result.forced_exits,
        "position_days_missing_funding": result.missing_funding_positions,
    }
