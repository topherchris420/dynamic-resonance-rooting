#!/usr/bin/env python3
"""Run the paired whitened rooting study DRR-WR-001 and write its artifacts.

    python scripts/run_whitened_rooting_study.py --output-dir results/expected --workers 4

Every trial generates its data once and runs lagged correlation and
target-whitened lagged correlation on it with the same surrogate seed. The
study measures false alarms on independent channels, recovery of a planted
edge as memory grows and as coupling weakens, and the six presets of the
landing-page lab. It writes ``whitened_rooting_study.json`` and a rendered
``.md`` companion. The exit code reports the integrity checks only; the
preregistered hypotheses are recorded with their outcomes, whatever they are.
For a byte-identical rerun, set ``OMP_NUM_THREADS=1`` (and the OpenBLAS and
MKL equivalents) so that linear algebra sums in a fixed order.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from drr_framework.whitened_rooting import (  # noqa: E402
    DEFAULT_CONFIG,
    render_whitened_rooting_report,
    run_whitened_rooting_study,
)

ARTIFACT_STEM = "whitened_rooting_study"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "expected")
    parser.add_argument(
        "--trials-scale",
        type=float,
        default=1.0,
        help="Multiply every trial count (use < 1 for a quick look; the committed run uses 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Rows to run in parallel processes. The artifact does not depend on it.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.trials_scale != 1.0:
        for section in config["sections"].values():
            section["n_trials"] = max(10, int(round(section["n_trials"] * args.trials_scale)))

    started = time.perf_counter()
    artifact = run_whitened_rooting_study(config, workers=args.workers)
    elapsed = time.perf_counter() - started

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{ARTIFACT_STEM}.json"
    md_path = args.output_dir / f"{ARTIFACT_STEM}.md"
    json_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_whitened_rooting_report(artifact), encoding="utf-8")

    print(f"Wrote {json_path} and {md_path} in {elapsed:.0f}s")
    for hypothesis in artifact["hypotheses"]:
        print(f"  {hypothesis['outcome']:>13}  {hypothesis['id']}: {hypothesis['statement']}")
    for name, holds in artifact["checks"].items():
        print(f"  {'PASS' if holds else 'FAIL'}  {name}")
    return 0 if all(artifact["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
