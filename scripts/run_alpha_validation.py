#!/usr/bin/env python3
"""Rehearse, issue, timestamp, and grade fixed monthly alpha-validation forecasts."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from drr_framework.finance.alpha_validation import (
    LAG,
    MODELS,
    evaluate_records,
    forecast_record,
    rank_ic,
)
from drr_framework.finance.accounting import simulate_ledger
from drr_framework.finance.holdout.study import verify_replay

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/alpha_validation"
PROTOCOL = json.loads((STUDY / "protocol.json").read_text())
INDUSTRY, FIVE, MOM = PROTOCOL["archives"]
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
TSA = "http://timestamp.digicert.com"
UTC = dt.timezone.utc


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def version():
    files = [
        "experiments/alpha_validation/protocol.json",
        "src/drr_framework/finance/alpha_validation.py",
        "src/drr_framework/whitening.py",
        "src/drr_framework/finance/accounting.py",
        "src/drr_framework/finance/holdout/statistics.py",
        "scripts/run_alpha_validation.py",
    ]
    return sha(canonical({f: sha((ROOT / f).read_bytes()) for f in files}))


def monthly_table(raw, name):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        files = [f for f in archive.namelist() if f.lower().endswith(".csv")]
        if len(files) != 1:
            raise ValueError(f"Expected one data member in {name}")
        lines = archive.read(files[0]).decode("latin1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(","))
    if name == INDUSTRY and not any(
        "average value weighted returns -- monthly" in line.strip().lower()
        for line in lines[:start]
    ):
        raise ValueError("Expected the first monthly value-weighted industry table")
    end = start + 1
    while end < len(lines) and re.match(r"^\s*\d{6},", lines[end]):
        end += 1
    frame = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.PeriodIndex(pd.to_datetime(frame.index.astype(str), format="%Y%m"), freq="M")
    if (
        not frame.index.equals(pd.period_range(frame.index[0], frame.index[-1], freq="M"))
        or frame.columns.duplicated().any()
    ):
        raise ValueError(f"Duplicated or missing periods/columns in {name}")
    return frame.replace([-99.99, -999.0], np.nan) / 100


def read_data(data_dir, names, fetch, pinned):
    tables, hashes = {}, {}
    for name in names:
        path = data_dir / (name + "_CSV.zip")
        if path.exists():
            raw = path.read_bytes()
        elif fetch:
            with urllib.request.urlopen(URL + path.name, timeout=60) as r:
                raw = r.read()
        else:
            raise FileNotFoundError(f"Missing {path}. Supply the archive or use --fetch.")
        hashes[name] = sha(raw)
        tables[name] = monthly_table(raw, name)
        if (
            pinned
            and hashes[name] != PROTOCOL["archives"][name]
            and history_digest(tables[name], name)
            != json.loads((STUDY / "method.json").read_text())["history_sha256"][name]
        ):
            raise ValueError(
                f"{name} differs from the registered October 2026 vintage. Supply the pinned ZIP."
            )
        if not path.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    return tables, hashes


def history_digest(table, name):
    start, end = pd.period_range(PROTOCOL["rehearsal"][0], periods=1, freq="M")[0], pd.Period(
        PROTOCOL["rehearsal"][1], freq="M"
    )
    if name == INDUSTRY:
        start -= 4 + 23 + 4 + 119
    rows = table.loc[pd.period_range(start, end, freq="M")]
    return sha(rows.to_csv(float_format="%.12f", lineterminator="\n").encode())


def openssl(*args, data=None):
    return subprocess.run(
        ["openssl", *args],
        input=data,
        capture_output=True,
        check=True,
        env=dict(os.environ, LC_ALL="C"),
    ).stdout


def check_receipt(record, ca_file=None):
    payload = record["forecast"]
    if payload["method_sha256"] != version() or payload["study"] != PROTOCOL["id"]:
        raise ValueError("Forecast method digest differs from this implementation")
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
    month = pd.Period(payload["month"], freq="M")
    opening = month.start_time.to_pydatetime().replace(tzinfo=UTC)
    if stamped >= opening or stamped < (month - 1).start_time.to_pydatetime().replace(tzinfo=UTC):
        raise ValueError("Timestamp lies outside the designated pre-month issuance window")
    if payload["information_through"] != str(month - LAG):
        raise ValueError("Incorrect information cutoff")
    return stamped


def issue(month, panel, hashes, ledger, ca_file=None):
    observed = dt.datetime.now(UTC)
    if month != pd.Period(observed.date(), freq="M") + 1 or str(month) not in month_names():
        raise ValueError("Can only issue the next calendar month's registered forecast")
    path = ledger / (str(month) + ".json")
    if path.exists():
        raise FileExistsError(f"Existing issuance: {path}")
    lock = json.loads((STUDY / "method.json").read_text())["method_sha256"]
    if version() != lock:
        raise ValueError("Method differs from the registered implementation")
    payload = forecast_record(panel, month)
    payload.update(study=PROTOCOL["id"], method_sha256=lock, input_sha256=hashes)
    query = openssl("ts", "-query", "-digest", sha(canonical(payload)), "-sha256", "-cert")
    request = urllib.request.Request(
        TSA, data=query, headers={"Content-Type": "application/timestamp-query"}
    )
    with urllib.request.urlopen(request, timeout=45) as answer:
        token = answer.read()
    record = {"forecast": payload, "rfc3161_der_base64": base64.b64encode(token).decode("ascii")}
    stamped = check_receipt(record, ca_file)
    ledger.mkdir(parents=True, exist_ok=True)
    # Publish an entire verified record exclusively; concurrent issuers cannot replace a receipt.
    with tempfile.NamedTemporaryFile(dir=ledger, delete=False) as tmp:
        pending = Path(tmp.name)
        tmp.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    try:
        os.link(pending, path)
    finally:
        pending.unlink()
    return {
        "month": str(month),
        "timestamp_utc": stamped.isoformat(),
        "payload_sha256": sha(canonical(payload)),
    }


def month_names():
    return [str(m) for m in pd.period_range(*PROTOCOL["prospective"], freq="M")]


def forward(ledger, tables, ca_file=None):
    verified = {}
    for name in month_names():
        path = ledger / (name + ".json")
        if path.exists():
            record = json.loads(path.read_text())
            check_receipt(record, ca_file)
            if record["forecast"]["month"] != name:
                raise ValueError("Forecast month differs from slot")
            verified[name] = record["forecast"]
    end = min(t.index[-1] for t in tables.values())
    now = pd.Period(dt.datetime.now(UTC).date(), freq="M")
    matured = [
        m for m in verified if pd.Period(m, freq="M") <= end and pd.Period(m, freq="M") < now
    ]
    result = {
        "registered_months": len(month_names()),
        "verified_receipts": list(verified),
        "matured_months": matured,
        "missing_past_deadline": [
            m for m in month_names() if pd.Period(m, freq="M") <= now and m not in verified
        ],
        "status": "PENDING",
        "latest_outcome_month": str(end),
    }
    if result["missing_past_deadline"]:
        result["status"] = "INCOMPLETE"
    prefix = []
    for m in month_names():
        if m not in matured:
            break
        prefix.append(verified[m])
    if prefix:
        dates = pd.PeriodIndex([r["month"] for r in prefix], freq="M")
        returns = tables[INDUSTRY].loc[dates]
        if any(r["industries"] != list(returns.columns) for r in prefix):
            raise ValueError("Industry mapping changed")
        result["interim_through"] = str(dates[-1])
        result["interim"] = {}
        for model in (*MODELS, "equal_weight"):
            weights = np.array([r["weights"][model] for r in prefix])
            ledger_path = simulate_ledger(
                returns.to_numpy(),
                weights,
                cost_bps=10,
                liquidate_at_end=len(prefix) == len(month_names()),
            )
            row = {"net_growth": float(ledger_path.nav[-1] - 1)}
            if model in MODELS:
                row["monthly_rank_ic"] = [
                    rank_ic(r["scores"][model], y) for r, y in zip(prefix, returns.to_numpy())
                ]
            result["interim"][model] = row
    if len(matured) == len(month_names()):
        result["results"] = evaluate_records(
            [verified[n] for n in month_names()], tables[INDUSTRY], tables[FIVE].join(tables[MOM])
        )
        result["status"] = "COMPLETE_AWAITING_INDEPENDENT_PUBLICATION_AUDIT"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rehearse", "issue", "verify", "forward"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ledger", type=Path, default=STUDY / "forecasts")
    parser.add_argument(
        "--fetch", action="store_true", help="download missing files into a new vintage directory"
    )
    parser.add_argument("--month", type=lambda s: pd.Period(s, freq="M"))
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--verify-results", action="store_true")
    args = parser.parse_args()
    if args.stage == "verify":
        if args.month is None:
            parser.error("--month is required for verify")
        record = json.loads((args.ledger / (str(args.month) + ".json")).read_text())
        if record["forecast"]["month"] != str(args.month):
            raise ValueError("Receipt belongs to another month")
        print(check_receipt(record, args.ca_file).isoformat())
        return
    if args.data_dir is None:
        parser.error("--data-dir is required")
    tables, hashes = read_data(
        args.data_dir,
        [INDUSTRY] if args.stage == "issue" else [INDUSTRY, FIVE, MOM],
        args.fetch,
        args.stage == "rehearse",
    )
    if args.stage == "issue":
        month = args.month or pd.Period(dt.datetime.now(UTC).date(), freq="M") + 1
        result = issue(month, tables[INDUSTRY], hashes, args.ledger, args.ca_file)
    elif args.stage == "rehearse":
        cache = {}
        months = pd.period_range(*PROTOCOL["rehearsal"], freq="M")
        records = [forecast_record(tables[INDUSTRY], m, cache) for m in months]
        result = evaluate_records(records, tables[INDUSTRY], tables[FIVE].join(tables[MOM]))
        if args.verify_results:
            verify_replay(result, json.loads((STUDY / "rehearsal.json").read_text()))
    else:
        result = forward(args.ledger, tables, args.ca_file)
        result["outcome_archive_sha256"] = hashes
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
