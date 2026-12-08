#!/usr/bin/env python3
"""Replay DRR-LOB-001 on the pinned public LOBSTER Level 1 research samples."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drr_framework.finance.holdout.statistics import block_inference
from drr_framework.finance.holdout.study import verify_replay
from drr_framework.finance.quote_signal import (
    asof_seconds,
    forecast_features,
    round_trip,
    take_side,
)

STUDY = Path(__file__).resolve().parents[1] / "experiments" / "quote_imbalance"


def load_book(symbol, protocol, data_dir, fetch):
    session = protocol["session"]
    url = protocol["source_template"].format(symbol=symbol, session=session)
    path = data_dir / url.rsplit("/", 1)[1]
    if path.is_file():
        raw = path.read_bytes()
    elif fetch:
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Supply the official ZIPs or add --fetch.")
    if hashlib.sha256(raw).hexdigest() != protocol["archive_sha256"][symbol]:
        raise ValueError(f"Archive checksum mismatch for {symbol}")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(raw)

    prefix = f"{symbol}_{session}_34200000_57600000"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        with archive.open(prefix + "_message_1.csv") as stream:
            messages = pd.read_csv(
                stream, header=None, usecols=[0, 1], float_precision="round_trip"
            )
        with archive.open(prefix + "_orderbook_1.csv") as stream:
            book = pd.read_csv(stream, header=None).to_numpy(dtype=float)
    grid = np.arange(protocol["warmup_start"], protocol["end_exclusive"])
    if ((messages[1] == 7) & (messages[0] <= grid[-1])).any():
        raise ValueError(f"Halt indicator before or during the replay for {symbol}")
    sampled = asof_seconds(messages[0], book, grid)
    sampled[:, [0, 2]] /= 100  # LOBSTER prices are dollars times 10,000.
    return sampled


def split_masks(clock, protocol):
    exit_at = clock + protocol["entry_delay"] + protocol["holding_seconds"]
    return exit_at < protocol["split"] - protocol["purge_seconds"], clock >= protocol["split"]


def score_symbol(clock, features, entry, exit_quotes, protocol):
    train, test = split_masks(clock, protocol)
    fee = protocol["one_way_fee_cents"]
    # Fit labels are built only from morning entry and exit quotes.
    target = (exit_quotes[train][:, [0, 2]] - entry[train][:, [0, 2]]).mean(axis=1)
    predictions = {"zero": np.zeros(test.sum())}
    for name, columns in (
        ("baseline", features.drop(columns="rooted_imbalance")),
        ("drr", features),
    ):
        model = make_pipeline(StandardScaler(), Ridge(alpha=protocol["ridge_alpha"], solver="svd"))
        model.fit(columns.loc[train], target)
        predictions[name] = model.predict(columns.loc[test])
    paths = {}
    for name, forecast in predictions.items():
        side = take_side(forecast, features.loc[test, "spread"], fee)
        path = round_trip(side, entry[test], exit_quotes[test], fee)
        path["forecast_cents"] = forecast
        path.index = pd.Index(clock[test], name="decision_second")
        paths[name] = path
    return paths


def metrics(rows, p):
    trades = int(rows.side.abs().sum())
    net = float(rows.net_cents.sum())
    return {
        "opportunities": len(rows),
        "trades": trades,
        "longs": int((rows.side == 1).sum()),
        "shorts": int((rows.side == -1).sum()),
        "mse_cents_squared": float(((rows.target_cents - rows.forecast_cents) ** 2).mean()),
        "signed_mid_cents": float(rows.mid_cents.sum()),
        "spread_paid_cents": float(rows.spread_cents.sum()),
        "base_fees_cents": float(rows.fees_cents.sum()),
        "net_cents": net,
        "stress_fees_cents": 2 * p["stress_one_way_fee_cents"] * trades,
        "stress_net_cents": net
        - 2 * (p["stress_one_way_fee_cents"] - p["one_way_fee_cents"]) * trades,
    }


def replay(p, data_dir, fetch):
    clock = np.arange(
        p["first_decision"],
        p["end_exclusive"] - p["entry_delay"] - p["holding_seconds"],
        p["decision_step"],
    )
    idx = clock - p["warmup_start"]
    entry = idx + p["entry_delay"]
    exit_at = entry + p["holding_seconds"]
    train, test = split_masks(clock, p)
    ledgers = {}
    for symbol in p["symbols"]:
        book = load_book(symbol, p, data_dir, fetch)
        features = forecast_features(book, idx, window=p["window"], max_lag=p["max_lag"])
        ledgers[symbol] = pd.concat(
            score_symbol(clock, features, book[entry], book[exit_at], p), names=["model"]
        )
    rows = pd.concat(ledgers, names=["symbol"])
    by_symbol = {
        symbol: {name: metrics(path, p) for name, path in group.groupby(level="model")}
        for symbol, group in rows.groupby(level="symbol")
    }
    pooled = {name: metrics(path, p) for name, path in rows.groupby(level="model")}
    by_time = rows.net_cents.groupby(level=["decision_second", "model"]).mean().unstack("model")
    tests = block_inference(
        np.column_stack((by_time.drr, by_time.drr - by_time.baseline)),
        ["net_vs_cash", "net_vs_baseline"],
        p["block_steps"],
        p["replicates"],
        p["seed"],
    )
    for result in tests:
        result["block_decisions"] = result.pop("block_days")
    drr = pooled["drr"]
    gates = {
        "lower_mse_than_zero_and_baseline": all(
            drr["mse_cents_squared"] < pooled[n]["mse_cents_squared"] for n in ("baseline", "zero")
        ),
        "positive_net_vs_cash_and_baseline_after_holm": all(
            t["mean_improvement"] > 0 and t["p_holm"] <= 0.05 for t in tests
        ),
        "positive_stress_net": drr["stress_net_cents"] > 0,
    }
    return {
        "study": p["study"],
        "session": p["session"],
        "train_decisions_per_name": int(train.sum()),
        "last_fit_exit_second": int(clock[train][-1] + p["entry_delay"] + p["holding_seconds"]),
        "first_test_second": int(clock[test][0]),
        "last_test_second": int(clock[test][-1]),
        "test_decisions_per_name": int(test.sum()),
        "per_symbol": by_symbol,
        "pooled": pooled,
        "within_session_tests_cents_per_opportunity": tests,
        "gates": gates,
        "screen": "PASSED_SINGLE_SESSION_SCREEN" if all(gates.values()) else "NOT_SUPPORTED",
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="download missing archives and check their SHA-256"
    )
    parser.add_argument("--audit-csv", type=Path, help="write a new local per-decision ledger")
    parser.add_argument(
        "--verify", action="store_true", help="compare to published aggregate results"
    )
    args = parser.parse_args()
    protocol = json.loads((STUDY / "protocol.json").read_text())
    summary, rows = replay(protocol, args.data_dir, args.fetch)
    if args.verify:
        verify_replay(summary, json.loads((STUDY / "summary.json").read_text()))
    if args.audit_csv:
        with args.audit_csv.open("x") as stream:
            rows.to_csv(stream)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
