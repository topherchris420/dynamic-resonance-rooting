import gzip
import io

import numpy as np
import pandas as pd
import pytest

from drr_framework.finance import perp_alpha as pa
from drr_framework.finance.accounting import simulate_ledger
from drr_framework.finance.eprocess import betting_eprocess, plugin_fractions

SD = 0.2 / np.sqrt(365)


def synthetic_panel(days=320, n=24, seed=0, late_listing=True):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    market = rng.normal(0, 0.03, days)
    returns = 0.8 * market[:, None] + rng.normal(0, 0.03, (days, n))
    close = 100 * np.cumprod(1 + returns, axis=0)
    volume = np.exp(rng.normal(20, 1, (days, n))) * np.linspace(2, 1, n)
    funding = rng.normal(1e-4, 3e-4, (days, n))
    premium = funding / 3 + rng.normal(0, 1e-4, (days, n))
    if late_listing:
        for array in (close, volume, funding, premium):
            array[:150, -1] = np.nan
    symbols = tuple(["BTCUSDT"] + [f"C{i:02d}USDT" for i in range(1, n)])
    return pa.Panel(dates, symbols, close, volume, funding, premium)


def write_vintage(panel, path):
    bars, events, premium = [], [], []
    for j, symbol in enumerate(panel.symbols):
        for t, date in enumerate(panel.dates):
            if np.isfinite(panel.close[t, j]):
                day = date.date().isoformat()
                bars.append((day, symbol, 1.0, panel.close[t, j], panel.volume[t, j]))
                premium.append((day, symbol, repr(float(panel.premium[t, j])), 24))
                # Three events whose settlement belongs to holding day t.
                day_ms = int(date.value // 1_000_000)
                for k, offset in enumerate((8, 16, 24)):
                    jitter = 2 if offset == 24 else 0
                    events.append(
                        (symbol, day_ms + offset * 3_600_000 + jitter, 8, panel.funding[t, j] / 3)
                    )
    for name, header, rows in (
        ("bars.csv.gz", "date,symbol,open,close,quote_volume", bars),
        ("funding.csv.gz", "symbol,calc_time_ms,interval_hours,rate", events),
        ("premium.csv.gz", "date,symbol,mean_premium,hours", premium),
    ):
        text = header + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n"
        with gzip.open(path / name, "wb") as stream:
            stream.write(text.encode())


def test_registered_candidates():
    names = [pa.candidate_name(s, k) for s, k in pa.candidates()]
    assert len(names) == 14 and len(set(names)) == 14
    assert names[0] == "carry@k0.5" and names[-1] == "carry+momentum+drr@k0.2"


def test_funding_settled_at_next_open_belongs_to_the_held_day():
    day = 18_000 * pa.DAY_MS
    times = np.array([day + 2, day + 8 * 3_600_000, day + 16 * 3_600_000, day + pa.DAY_MS + 1500])
    assert pa.funding_day(times).tolist() == [17_999, 18_000, 18_000, 18_000]


def test_load_panel_round_trip(tmp_path):
    panel = synthetic_panel(days=40, n=5, late_listing=False)
    write_vintage(panel, tmp_path)
    loaded = pa.load_panel(tmp_path)
    assert loaded.symbols == panel.symbols
    np.testing.assert_allclose(loaded.close, panel.close)
    np.testing.assert_allclose(loaded.funding, panel.funding, atol=1e-15)
    np.testing.assert_allclose(loaded.premium, panel.premium, rtol=1e-15)


def test_premium_superset_covers_the_most_liquid_eligible_symbols():
    panel = synthetic_panel(days=200, n=70, late_listing=False)
    panel.volume[:] = np.linspace(2e9, 1e9, 70)
    rows = [
        (d.date().isoformat(), s, panel.close[t, j], panel.volume[t, j])
        for j, s in enumerate(panel.symbols)
        for t, d in enumerate(panel.dates)
    ]
    bars = pd.DataFrame(rows, columns=["date", "symbol", "close", "quote_volume"])
    chosen = pa.premium_superset(bars)
    assert chosen == sorted(panel.symbols[: pa.PREMIUM_SUPERSET])
    book = pa.SignalBook(panel)
    assert set(np.asarray(panel.symbols)[book.signal(180).members]) <= set(chosen)


def test_carry_ranks_low_premium_highest():
    book = pa.SignalBook(synthetic_panel())
    t = 220
    day = book.signal(t)
    premium = book.panel.premium[t - pa.CARRY_DAYS + 1 : t + 1, day.members].mean(axis=0)
    assert np.argmax(day.ranks["carry"]) == np.argmin(premium)


def test_signals_never_read_funding():
    panel = synthetic_panel()
    other = synthetic_panel()
    other.funding[:] = np.random.default_rng(3).normal(0, 0.01, other.funding.shape)
    a = pa.target_path(pa.SignalBook(panel), ("carry", "momentum", "drr"), 0.5, 200, 240)
    b = pa.target_path(pa.SignalBook(other), ("carry", "momentum", "drr"), 0.5, 200, 240)
    np.testing.assert_array_equal(a, b)


def test_universe_is_point_in_time_and_requires_history():
    book = pa.SignalBook(synthetic_panel())
    assert not book.eligible(pa.CLOSES - 2).any()
    t = 200
    day = book.signal(t)
    assert len(day.members) == len(book.panel.symbols) - 1
    # The late listing has 51 closes by day 200, short of the 121 required.
    assert len(book.panel.symbols) - 1 not in day.members


def test_desired_book_is_beta_hedged_and_volatility_targeted():
    book = pa.SignalBook(synthetic_panel())
    t = 250
    day = book.signal(t)
    returns = book.panel.price_returns[t - pa.RISK_DAYS + 1 : t + 1, day.members]
    market = returns.mean(axis=1)
    for w in day.desired.values():
        assert np.abs(w).sum() <= pa.MAX_GROSS + 1e-12
        realized = returns @ w
        beta = np.cov(realized, market)[0, 1] / market.var(ddof=1)
        assert abs(beta) < 1e-10
        vol = realized.std(ddof=1) * np.sqrt(365)
        assert vol == pytest.approx(pa.TARGET_VOL) or np.abs(w).sum() == pytest.approx(pa.MAX_GROSS)


def test_future_data_cannot_change_past_targets_or_returns():
    panel = synthetic_panel()
    changed = synthetic_panel()
    cut = 260
    rng = np.random.default_rng(9)
    changed.close[cut + 1 :] *= np.exp(rng.normal(0, 0.2, changed.close[cut + 1 :].shape))
    changed.funding[cut + 1 :] += 0.01
    changed.premium[cut + 1 :] += 0.01
    changed.volume[cut + 1 :] *= 50
    first, last = 200, 300
    subset, kappa = ("carry", "momentum", "drr"), 0.5
    a = pa.target_path(pa.SignalBook(panel), subset, kappa, first, last)
    b = pa.target_path(pa.SignalBook(changed), subset, kappa, first, last)
    known = cut + pa.LAG - first + 1
    np.testing.assert_array_equal(a[:known], b[:known])
    assert not np.array_equal(a[known:], b[known:])
    ra = pa.run_book(panel, a, first, pa.BASE_BPS).net
    rb = pa.run_book(changed, b, first, pa.BASE_BPS).net
    np.testing.assert_array_equal(ra[: cut - first + 1], rb[: cut - first + 1])


def test_book_matches_repository_ledger_without_funding():
    panel = synthetic_panel(late_listing=False)
    panel.funding[:] = 0.0
    first, last = 200, 260
    targets = pa.target_path(pa.SignalBook(panel), ("carry", "drr"), 0.2, first, last)
    ours = pa.run_book(panel, targets, first, pa.BASE_BPS)
    reference = simulate_ledger(
        panel.price_returns[first : last + 1], targets, cost_bps=pa.BASE_BPS, liquidate_at_end=True
    )
    np.testing.assert_allclose(ours.net, reference.net_returns, rtol=0, atol=1e-14)
    np.testing.assert_allclose(ours.turnover, reference.turnover, rtol=0, atol=1e-12)


def test_funding_is_paid_by_longs_and_received_by_shorts():
    panel = synthetic_panel(days=10, n=2, late_listing=False)
    panel.close[:] = 100.0
    panel.funding[:] = 0.001
    targets = np.tile([0.5, -1.0], (5, 1))
    result = pa.run_book(panel, targets, 3, 0.0)
    np.testing.assert_allclose(result.funding, 0.0005)
    np.testing.assert_allclose(result.net, 0.0005)


def test_eprocess_has_no_evidence_at_zero_and_grows_with_profit():
    flat = betting_eprocess(np.zeros(500), SD)
    assert flat.final == pytest.approx(1.0) and flat.crossed_at is None
    rng = np.random.default_rng(4)
    good = betting_eprocess(rng.normal(3 * 0.2 / 365, SD, 3000), SD)
    assert good.crossed_at is not None and good.bound_violations == 0
    crash = betting_eprocess(np.array([0.01, -0.3, 0.01]), SD)
    assert crash.bound_violations == 1 and np.isfinite(crash.path).all()


def test_eprocess_plugin_bet_is_predictable():
    rng = np.random.default_rng(5)
    x = rng.normal(0, SD, 200)
    y = x.copy()
    y[120:] += 0.5
    np.testing.assert_array_equal(
        plugin_fractions(x, SD, 4.0, 90)[:121], plugin_fractions(y, SD, 4.0, 90)[:121]
    )


def test_eprocess_false_claims_stay_below_alpha():
    rng = np.random.default_rng(6)
    claims = sum(
        betting_eprocess(SD * rng.standard_t(3, 730) / np.sqrt(3), SD).crossed_at is not None
        for _ in range(400)
    )
    assert claims / 400 <= 0.05


def test_fetcher_requests_only_interior_archive_gaps():
    from concurrent.futures import ThreadPoolExecutor

    from scripts import fetch_perp_alpha_data as fetch

    rows = [
        ("2022-02-24", "AUSDT"),
        ("2022-02-25", "AUSDT"),
        ("2022-03-01", "AUSDT"),
        ("2020-01-01", "BUSDT"),
        ("2022-01-01", "BUSDT"),
    ]

    def parser(job):
        return [(job[1][-14:-4], job[0])], {"key": job[1]}

    with ThreadPoolExecutor(2) as pool:
        found, sources, requested = fetch.fill_gaps(rows, fetch.KLINES, "-1d-", parser, pool)
    assert requested == 3 and len(sources) == 3
    assert sorted(r[0] for r in found) == ["2022-02-26", "2022-02-27", "2022-02-28"]


def test_missed_record_holds_the_drifted_book_without_trading():
    panel = synthetic_panel(days=10, n=3, late_listing=False)
    panel.funding[:] = 0.0
    targets = np.array([[0.4, -0.4, 0.0], [np.nan] * 3, [0.4, -0.4, 0.0]])
    held = pa.run_book(panel, targets, 4, pa.BASE_BPS, liquidate_at_end=False)
    assert held.turnover[1] == 0.0 and held.costs[1] == 0.0
    assert held.turnover[2] > 0.0  # the next record trades away the drift


def truncated(panel, last):
    return pa.Panel(
        panel.dates[: last + 1],
        panel.symbols,
        panel.close[: last + 1],
        panel.volume[: last + 1],
        panel.funding[: last + 1],
        panel.premium[: last + 1],
    )


def test_chained_forward_records_reproduce_the_registered_path(tmp_path, monkeypatch):
    import json

    from scripts import issue_perp_alpha as issue

    panel = synthetic_panel()
    study = tmp_path / "study"
    study.mkdir()
    selection = {"selected": "carry+drr@k0.2", "selected_components": ["carry", "drr"]}
    selection["selected_kappa"] = 0.2
    (study / "selection.json").write_text(json.dumps(selection))
    first, last = 200, 230
    monkeypatch.setattr(issue, "STUDY", study)
    monkeypatch.setattr(issue, "forward_days", lambda: panel.dates[first:])
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    issued = []
    for h in range(first, last + 1):
        record = issue.forward_target(truncated(panel, h - pa.LAG), panel.dates[h], ledger)
        if h != 215:  # one missed record: the next issuer bridges the gap
            (ledger / f"{panel.dates[h].date()}.json").write_text(json.dumps({"forecast": record}))
        issued.append(issue.load_weights(record, panel.symbols))
    expected = pa.target_path(pa.SignalBook(panel), ("carry", "drr"), 0.2, first, last)
    np.testing.assert_allclose(np.array(issued), expected, rtol=0, atol=1e-15)
