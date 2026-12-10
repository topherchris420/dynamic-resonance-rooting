#!/usr/bin/env python3
"""Issue, timestamp, verify and grade DRR-PERP-ALPHA-001 forward records.

issue   Seal the selected candidate's target weights for one holding day from
        public archives through day - 2, timestamp the payload digest with an
        RFC 3161 authority, and add the record to a ledger directory.
verify  Check one record's receipt and issuance window.
grade   Score every stored record against later archives, without
        reconstructing any target. Report diagnostic crossings and loss-bound status.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import re
import ssl
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from drr_framework.finance import perp_alpha as pa
from drr_framework.finance.forward_evidence import bounded_evidence

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/perp_alpha"
PROTOCOL = json.loads((STUDY / "protocol.json").read_text())
TSA = "http://timestamp.digicert.com"
UTC = dt.timezone.utc
PRIOR_SD = pa.TARGET_VOL / math.sqrt(pa.PERIODS_PER_YEAR)
#: Files whose bytes define a forward record. Changing any of them needs a new study.
LOCKED = [
    "experiments/perp_alpha/protocol.json",
    "experiments/perp_alpha/selection.json",
    "src/drr_framework/finance/perp_alpha.py",
    "src/drr_framework/finance/accounting.py",
    "src/drr_framework/whitening.py",
]


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def method_sha256() -> str:
    return sha(canonical({f: sha((ROOT / f).read_bytes()) for f in LOCKED}))


def forward_days():
    return pd.date_range(*PROTOCOL["periods"]["prospective"], freq="D")


def openssl(*args) -> bytes:
    return subprocess.run(
        ["openssl", *args], capture_output=True, check=True, env=dict(os.environ, LC_ALL="C")
    ).stdout


def load_weights(record, symbols) -> np.ndarray:
    """Full weight vector of a stored record; names absent from the panel are dropped."""
    state = np.zeros(len(symbols))
    index = {s: i for i, s in enumerate(symbols)}
    for symbol, weight in zip(record["symbols"], record["weights"]):
        if symbol in index:
            state[index[symbol]] = weight
    return state


def forward_target(panel: pa.Panel, day: pd.Timestamp, ledger: Path) -> dict:
    """Smoothed target for ``day`` from a panel that ends exactly at ``day - 2``.

    The smoothing state continues from the latest stored record within the last
    60 days, applying each intervening day's desired weights. Without one (the
    first forward day, or a long outage) it restarts from zero with the
    registered 30-day warmup. The registered historical path is the special case
    in which every record exists.
    """
    if panel.dates[-1] != day - pd.Timedelta(days=pa.LAG):
        raise ValueError(f"Panel must end on {(day - pd.Timedelta(days=pa.LAG)).date()}")
    selection = json.loads((STUDY / "selection.json").read_text())
    subset, kappa = tuple(selection["selected_components"]), selection["selected_kappa"]
    origin, start = panel.dates[0], forward_days()[0]
    target_day = (day - origin).days
    book = pa.SignalBook(panel)
    state, resume, source = None, None, "restarted with the 30-day warmup"
    for back in range(1, 61):
        previous = day - pd.Timedelta(days=back)
        path = ledger / f"{previous.date()}.json"
        if previous < start:
            break
        if path.exists():
            state = load_weights(json.loads(path.read_text())["forecast"], panel.symbols)
            resume = target_day - back + 1
            source = f"continued from the {previous.date()} record"
            break
    if state is None:
        target = pa.target_path(book, subset, kappa, target_day, target_day)[-1]
    else:
        for h in range(resume, target_day + 1):
            state = (1.0 - kappa) * state + kappa * book.desired_vector(h - pa.LAG, subset)
        target = state
    keep = np.flatnonzero(target)
    return {
        "candidate": selection["selected"],
        "smoothing": source,
        "symbols": [panel.symbols[i] for i in keep],
        "weights": [float(target[i]) for i in keep],
    }


def check_receipt(record, ca_file=None) -> dt.datetime:
    payload = record["forecast"]
    if payload["study"] != pa.STUDY or payload["method_sha256"] != method_sha256():
        raise ValueError("Record method differs from this implementation")
    with tempfile.TemporaryDirectory() as temp:
        data, token = Path(temp) / "data", Path(temp) / "receipt"
        data.write_bytes(canonical(payload))
        token.write_bytes(base64.b64decode(record["rfc3161_der_base64"], validate=True))
        info = openssl("ts", "-reply", "-in", str(token), "-text").decode()
        match = re.search(r"^Time stamp: (.+?) GMT$", info, re.MULTILINE)
        if match is None:
            raise ValueError("Missing RFC 3161 UTC timestamp")
        stamped = dt.datetime.strptime(match[1].split(".")[0], "%b %d %H:%M:%S %Y").replace(
            tzinfo=UTC
        )
        ca = ca_file or ssl.get_default_verify_paths().cafile
        if not ca:
            raise ValueError("Supply --ca-file with a trusted CA bundle")
        openssl(
            "ts",
            "-verify",
            "-in",
            str(token),
            "-data",
            str(data),
            "-CAfile",
            str(ca),
            "-attime",
            str(int(stamped.timestamp())),
        )
    opening = pd.Timestamp(payload["holding_day"]).to_pydatetime().replace(tzinfo=UTC)
    if not opening - dt.timedelta(days=pa.LAG) <= stamped < opening:
        raise ValueError("Timestamp lies outside the two days before the holding day opens")
    expected = (pd.Timestamp(payload["holding_day"]) - pd.Timedelta(days=pa.LAG)).date()
    if payload["information_through"] != expected.isoformat():
        raise ValueError("Incorrect information cutoff")
    return stamped


def issue(day, data_dir: Path, ledger: Path, ca_file=None) -> dict:
    now = dt.datetime.now(UTC)
    opening = day.to_pydatetime().replace(tzinfo=UTC)
    if day not in forward_days() or not opening - dt.timedelta(days=pa.LAG) <= now < opening:
        raise ValueError("Issue a registered day only within the two days before it opens")
    path = ledger / f"{day.date()}.json"
    if path.exists():
        raise FileExistsError(f"Existing record: {path}")
    through = day - pd.Timedelta(days=pa.LAG)
    panel = pa.load_panel(data_dir, through=through.date().isoformat())
    manifest = json.loads((data_dir / "manifest.json").read_text())
    payload = {
        "study": pa.STUDY,
        "holding_day": day.date().isoformat(),
        "information_through": through.date().isoformat(),
        "method_sha256": method_sha256(),
        "data": {k: manifest[k] for k in ("through", "bars", "funding", "sources_sha256")},
        **forward_target(panel, day, ledger),
    }
    query = openssl("ts", "-query", "-digest", sha(canonical(payload)), "-sha256", "-cert")
    request = urllib.request.Request(
        TSA, data=query, headers={"Content-Type": "application/timestamp-query"}
    )
    with urllib.request.urlopen(request, timeout=45) as answer:
        token = answer.read()
    record = {"forecast": payload, "rfc3161_der_base64": base64.b64encode(token).decode("ascii")}
    stamped = check_receipt(record, ca_file)
    ledger.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ledger, delete=False) as tmp:
        pending = Path(tmp.name)
        tmp.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    try:
        os.link(pending, path)  # exclusive: a concurrent issuer cannot replace a receipt
    finally:
        pending.unlink()
    return {"holding_day": payload["holding_day"], "timestamp_utc": stamped.isoformat()}


def grade(ledger: Path, data_dir: Path, ca_file=None) -> dict:
    panel = pa.load_panel(data_dir)
    days = [d for d in forward_days() if d <= panel.dates[-1]]
    result = {"registered_days": len(forward_days()), "graded_through": None, "status": "PENDING"}
    if not days:
        return result
    first = panel.index(days[0])
    targets = np.full((len(days), len(panel.symbols)), np.nan)
    missed = []
    for i, day in enumerate(days):
        path = ledger / f"{day.date()}.json"
        if not path.exists():
            missed.append(day.date().isoformat())
            continue
        record = json.loads(path.read_text())
        check_receipt(record, ca_file)
        if record["forecast"]["holding_day"] != day.date().isoformat():
            raise ValueError(f"Record in the slot for {day.date()} names another day")
        targets[i] = 0.0
        for symbol, weight in zip(record["forecast"]["symbols"], record["forecast"]["weights"]):
            targets[i, panel.symbols.index(symbol)] = weight
    if np.isnan(targets[0]).all():
        targets[0] = 0.0  # no first record: start, and stay, in cash until one exists
    book = pa.run_book(panel, targets, first, pa.BASE_BPS, liquidate_at_end=False)
    # The registration assumes a 25% loss limit. Gross and volatility targets
    # do not enforce it on the book's daily net returns.
    eproc = bounded_evidence(book.net, PRIOR_SD, max_loss=0.25)
    result.update(
        graded_through=days[-1].date().isoformat(),
        missed_records=missed,
        net=pa.describe(book),
        eprocess=eproc.summary(),
        status=eproc.status,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["issue", "verify", "grade"])
    parser.add_argument("--day", type=pd.Timestamp)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ledger", type=Path, default=STUDY / "forecasts")
    parser.add_argument("--ca-file", type=Path)
    args = parser.parse_args()
    if args.stage == "verify":
        record = json.loads((args.ledger / f"{args.day.date()}.json").read_text())
        print(check_receipt(record, args.ca_file).isoformat())
        return
    if args.data_dir is None:
        parser.error("--data-dir is required")
    if args.stage == "issue":
        day = args.day or pd.Timestamp(dt.datetime.now(UTC).date()) + pd.Timedelta(days=1)
        print(json.dumps(issue(day, args.data_dir, args.ledger, args.ca_file)))
    else:
        print(json.dumps(grade(args.ledger, args.data_dir, args.ca_file), indent=2))


if __name__ == "__main__":
    main()
