#!/usr/bin/env python3
"""Reconstruct a sealed monthly forecast from its original industry-return vintage."""

import argparse
import json
from pathlib import Path

import pandas as pd

from run_alpha_validation import (
    INDUSTRY,
    PROTOCOL,
    STUDY,
    canonical,
    check_receipt,
    forecast_record,
    read_data,
    sha,
    version,
)
from drr_framework.finance.holdout.study import verify_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", type=lambda s: pd.Period(s, freq="M"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=STUDY / "forecasts")
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="download the current archive if absent"
    )
    args = parser.parse_args()
    record = json.loads((args.ledger / (str(args.month) + ".json")).read_text())
    sealed = record["forecast"]
    issued = check_receipt(record, args.ca_file)
    if sealed["month"] != str(args.month):
        raise ValueError("Receipt belongs to a different holding month")
    data, sources = read_data(args.data_dir, [INDUSTRY], args.fetch, pinned=False)
    if sources != sealed["input_sha256"]:
        raise ValueError("Replay needs the market data vintage named in the forecast")
    reconstructed = forecast_record(data[INDUSTRY], args.month)
    reconstructed.update(study=PROTOCOL["id"], method_sha256=version(), input_sha256=sources)
    verify_replay(reconstructed, sealed)
    print(
        json.dumps(
            {
                "month": str(args.month),
                "reproduced": True,
                "issued_utc": issued.isoformat(),
                "sealed_sha256": sha(canonical(sealed)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
