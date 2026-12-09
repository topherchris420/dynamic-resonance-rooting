import numpy as np
import pandas as pd
import pytest

from drr_framework.finance.quote_signal import (
    asof_seconds,
    forecast_features,
    take_side,
    round_trip,
)
from scripts.run_quote_imbalance import split_masks, score_symbol


def test_asof_keeps_last_tie_and_never_looks_forward():
    events = np.array([0.1, 1.0, 1.0, 2.01, 3.2])
    books = np.array([[102 + i, 10, 100 + i, 20] for i in range(5)])
    sampled = asof_seconds(events, books, np.array([1, 2, 3]))
    np.testing.assert_array_equal(sampled, books[[2, 2, 3]])
    for times in (events[::-1], events + 3, events - 3):
        with pytest.raises(ValueError):
            asof_seconds(times, books, np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        asof_seconds(events, books[:-1], np.array([1, 2, 3]))


def make_book():
    rng = np.random.default_rng(19)
    imbalance = rng.choice([-0.5, 0.5], size=250)
    # A two-second lead with a known sign and strength.
    moves = np.r_[0, 0, imbalance[:-2]]
    mid = 10000 + np.cumsum(moves)
    return np.column_stack((mid + 0.5, 100 * (1 - imbalance), mid - 0.5, 100 * (1 + imbalance)))


def test_planted_root_and_prefix_invariance():
    book = make_book()
    endpoints = np.array([64, 80, 110])
    features = forecast_features(book, endpoints)
    np.testing.assert_allclose(features["rooted_imbalance"], features["imbalance"])
    np.testing.assert_allclose(features, forecast_features(book[:111], endpoints))
    with pytest.raises(ValueError):
        forecast_features(book, np.array([10]))


def test_bid_ask_fees_strict_threshold_and_symmetric_short():
    forecast = np.array([3.0, -3.0, 1.6, -1.6, 0.0])
    side = take_side(forecast, np.ones(5), fee_cents=0.3)
    np.testing.assert_array_equal(side, [1, -1, 0, 0, 0])
    entry = np.tile([101, 300, 100, 400], (5, 1))
    exit_quotes = np.array([[105, 10, 102, 10], [97, 10, 96, 10]] + [[101, 10, 100, 10]] * 3)
    ledger = round_trip(side, entry, exit_quotes, fee_cents=0.3)
    np.testing.assert_allclose(ledger.net_cents, [0.4, 2.4, 0, 0, 0])
    np.testing.assert_allclose(
        ledger.mid_cents - ledger.spread_cents - ledger.fees_cents, ledger.net_cents
    )


def test_training_purge_uses_exit_and_inference_cannot_see_future_labels():
    clock = np.arange(100, 431, 10)
    p = dict(
        split=300,
        purge_seconds=60,
        entry_delay=1,
        holding_seconds=5,
        ridge_alpha=10,
        one_way_fee_cents=0.3,
    )
    train, test = split_masks(clock, p)
    assert clock[train][-1] == 230 and clock[test][0] == 300
    rng = np.random.default_rng(74)
    features = pd.DataFrame(
        {
            "imbalance": rng.normal(size=len(clock)),
            "spread": np.ones(len(clock)),
            "rooted_imbalance": rng.normal(size=len(clock)),
        }
    )
    entry = np.tile([101, 10, 100, 10], (len(clock), 1)).astype(float)
    exit_quotes = entry.copy()
    exit_quotes[:, [0, 2]] += rng.normal(size=(len(clock), 1))
    first = score_symbol(clock, features, entry, exit_quotes, p)
    exit_quotes[test, 0] += 10
    exit_quotes[test, 2] += 10
    changed = score_symbol(clock, features, entry, exit_quotes, p)
    for key in ("zero", "baseline", "drr"):
        np.testing.assert_array_equal(first[key].forecast_cents, changed[key].forecast_cents)
        np.testing.assert_array_equal(first[key].side, changed[key].side)
        assert np.allclose(changed[key].target_cents - first[key].target_cents, 10)


def test_frozen_archive_hash_checked_before_parsing(tmp_path):
    import json
    from scripts.run_quote_imbalance import STUDY, load_book

    p = json.loads((STUDY / "protocol.json").read_text())
    name = p["source_template"].format(symbol="AAPL", session=p["session"]).rsplit("/", 1)[1]
    (tmp_path / name).write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="checksum"):
        load_book("AAPL", p, tmp_path, fetch=False)


@pytest.mark.parametrize("invalid", [[100, 1, 101, 1], [101, 0, 100, 1], [101, 1, np.nan, 1]])
def test_no_silent_imputation_or_crossed_fills(invalid):
    with pytest.raises(ValueError):
        round_trip([1], [invalid], [[102, 1, 101, 1]], 0.3)
