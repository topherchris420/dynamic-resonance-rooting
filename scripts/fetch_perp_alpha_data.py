#!/usr/bin/env python3
"""Fetch Binance USD-M perpetual daily bars and funding events for DRR-PERP-ALPHA-001.

Every archive is checked against the provider's published SHA-256 before it is
parsed. Delisted contracts stay in the provider's archive under their original
symbol, so the panel is free of survivorship by listing. A vintage is written once:
the output directory must not exist.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
KLINES = "data/futures/um/{period}/klines/{symbol}/1d/"
FUNDING = "data/futures/um/monthly/fundingRate/{symbol}/"
FIRST_MONTH = "2020-01"
UTC = dt.timezone.utc


def get(url, attempts=6):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except Exception:  # noqa: BLE001 - transient network failures are retried
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * 2**attempt)


def listing(prefix, delimiter=True):
    """All keys (or common prefixes) under an S3 prefix, following pagination."""
    out, marker = [], ""
    while True:
        query = {"prefix": prefix}
        if delimiter:
            query["delimiter"] = "/"
        if marker:
            query["marker"] = marker
        page = get(BUCKET + "?" + urllib.parse.urlencode(query)).decode()
        found = re.findall(r"<Prefix>([^<]+)</Prefix></CommonPrefixes>", page)
        found += re.findall(r"<Key>([^<]+)</Key>", page)
        out += found
        if "<IsTruncated>true</IsTruncated>" not in page:
            return out
        nxt = re.search(r"<NextMarker>([^<]+)</NextMarker>", page)
        marker = nxt.group(1) if nxt else found[-1]


def eligible_symbol(symbol):
    """USDT-margined perpetuals only: no dated futures and no settlement stubs."""
    return symbol.endswith("USDT") and "_" not in symbol and symbol.isascii() and symbol.isalnum()


def verified(key):
    payload = get(FILES + key)
    expected = get(FILES + key + ".CHECKSUM").decode().split()[0]
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"Upstream checksum mismatch: {key}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"Expected one CSV in {key}")
        text = archive.read(names[0]).decode()
    return text, {"key": key, "sha256": actual, "bytes": len(payload)}


def parse_bars(job):
    symbol, key = job
    text, source = verified(key)
    rows = []
    for fields in csv.reader(io.StringIO(text)):
        if fields and fields[0] == "open_time":
            continue
        if len(fields) != 12:
            raise ValueError(f"Bad kline schema in {key}")
        start, end = int(fields[0]), int(fields[6])
        unit = 1_000_000 if start >= 10**15 else 1000
        if start % (86400 * unit) or end != start + 86400 * unit - 1:
            raise ValueError(f"Not a complete UTC daily bar in {key}")
        date = dt.datetime.fromtimestamp(start // unit, UTC).date().isoformat()
        # date, symbol, open, close, quote volume (original decimal strings)
        rows.append((date, symbol, fields[1], fields[4], fields[7]))
    dates = [r[0] for r in rows]
    if dates != sorted(set(dates)):
        raise ValueError(f"Unsorted or duplicate dates in {key}")
    return rows, source


def parse_funding(job):
    symbol, key = job
    text, source = verified(key)
    rows = []
    for fields in csv.reader(io.StringIO(text)):
        if not fields or fields[0] == "calc_time":
            continue
        if len(fields) != 3:
            raise ValueError(f"Bad funding schema in {key}")
        rows.append((symbol, int(fields[0]), fields[1], fields[2]))
    return rows, source


def month_range(first, last):
    year, month = map(int, first.split("-"))
    out = []
    while f"{year:04d}-{month:02d}" <= last:
        out.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def plan(symbols, through, pool):
    """Monthly archives for complete months; daily archives for a partial final month."""
    last_day = dt.date.fromisoformat(through)
    month_end = calendar.monthrange(last_day.year, last_day.month)[1] == last_day.day
    full_through = through[:7] if month_end else month_range(FIRST_MONTH, through[:7])[-2]
    wanted = set(month_range(FIRST_MONTH, full_through))
    partial = (
        []
        if month_end
        else [(last_day.replace(day=d)).isoformat() for d in range(1, last_day.day + 1)]
    )

    def keys_for(symbol):
        monthly = listing(KLINES.format(period="monthly", symbol=symbol), delimiter=False)
        bars = [k for k in monthly if k.endswith(".zip") and k.rsplit("-1d-", 1)[1][:7] in wanted]
        funding = [
            k
            for k in listing(FUNDING.format(symbol=symbol), delimiter=False)
            if k.endswith(".zip") and k.rsplit("-fundingRate-", 1)[1][:7] in wanted
        ]
        if partial:
            daily = listing(KLINES.format(period="daily", symbol=symbol), delimiter=False)
            have = {k.rsplit("-1d-", 1)[1][:10] for k in daily if k.endswith(".zip")}
            bars += [
                KLINES.format(period="daily", symbol=symbol) + f"{symbol}-1d-{d}.zip"
                for d in partial
                if d in have
            ]
        return symbol, sorted(bars), sorted(funding)

    return list(pool.map(keys_for, symbols)), partial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--through", required=True, help="Last UTC date to include, YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit("Output already exists; use a new directory, never overwrite a vintage.")
    dt.date.fromisoformat(args.through)
    retrieved = dt.datetime.now(UTC).isoformat(timespec="seconds")
    symbols = sorted(
        s
        for s in (
            p.rstrip("/").rsplit("/", 1)[1]
            for p in listing(KLINES.split("{symbol}")[0].format(period="monthly"))
        )
        if eligible_symbol(s)
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        keys, partial = plan(symbols, args.through, pool)
        bar_jobs = [(s, k) for s, bars, _ in keys for k in bars]
        funding_jobs = [(s, k) for s, _, funding in keys for k in funding]
        bars, bar_sources = [], []
        for rows, source in pool.map(parse_bars, bar_jobs):
            bars.extend(r for r in rows if r[0] <= args.through)
            bar_sources.append(source)
        funding, funding_sources = [], []
        for rows, source in pool.map(parse_funding, funding_jobs):
            funding.extend(rows)
            funding_sources.append(source)
    bars.sort(key=lambda r: (r[1], r[0]))
    funding.sort(key=lambda r: (r[0], r[1]))
    if len({(r[1], r[0]) for r in bars}) != len(bars):
        raise ValueError("Duplicate symbol-date bars across archives")

    def encode(header, rows):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        return stream.getvalue().encode()

    bar_bytes = encode(["date", "symbol", "open", "close", "quote_volume"], bars)
    funding_bytes = encode(["symbol", "calc_time_ms", "interval_hours", "rate"], funding)
    args.output_dir.mkdir(parents=True)
    for name, payload in (("bars.csv.gz", bar_bytes), ("funding.csv.gz", funding_bytes)):
        with gzip.GzipFile(args.output_dir / name, "wb", mtime=0) as stream:
            stream.write(payload)
    sources = sorted(bar_sources + funding_sources, key=lambda s: s["key"])
    manifest = {
        "provider": "Binance public data archive (data.binance.vision), USD-M futures",
        "retrieved_utc": retrieved,
        "through": args.through,
        "daily_archives_for": partial,
        "symbols_listed": len(symbols),
        "bars": {"rows": len(bars), "sha256": hashlib.sha256(bar_bytes).hexdigest()},
        "funding": {"rows": len(funding), "sha256": hashlib.sha256(funding_bytes).hexdigest()},
        "sources_sha256": hashlib.sha256(
            json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "normalization": "Bars: UTC date, symbol, original open/close/quote-volume strings, "
        "sorted by symbol then date. Funding: symbol, calc_time in ms, interval hours, rate, "
        "sorted by symbol then time. LF CSV, gzip with mtime 0; digests are of the CSV bytes.",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output_dir / "sources.json").write_text(json.dumps(sources, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("through", "symbols_listed", "bars", "funding")}))


if __name__ == "__main__":
    main()
