#!/usr/bin/env python3
"""Run the null-calibration study of the Quant Lab's dependence-aware tests.

    python scripts/run_null_calibration_study.py calibrate --workers 4
    python scripts/run_null_calibration_study.py evaluate --workers 4
    python scripts/run_null_calibration_study.py report

``calibrate`` tunes the three methods that have a parameter on calibration
seeds and writes ``null_calibration_tuning.json``. ``evaluate`` reads that
file, freezes the tuned parameters and runs every reported cell on evaluation
seeds, writing ``null_calibration_study.json``. ``report`` renders the
Markdown report and figures from the two committed artifacts without running
anything. ``--trials-scale`` below 1 is for a quick look only: it changes the
configuration hash, so its output can never pass for the committed study.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from drr_framework.finance.validation.null_calibration import (  # noqa: E402
    DEFAULT_CONFIG,
    dumps,
    render_report,
    run_calibration,
    run_evaluation,
)

EXPECTED = ROOT / "results" / "expected"
TUNING = "null_calibration_tuning.json"
STUDY = "null_calibration_study.json"
REPORT = "null_calibration_study.md"
FIGURES = ROOT / "docs" / "assets" / "null-calibration"


def scaled_config(scale: float) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if scale == 1.0:
        return cfg
    for section, keys in (
        ("calibration", ("null_trials", "power_trials")),
        ("evaluation", ("null_trials", "replica_trials", "power_trials")),
    ):
        for key in keys:
            cfg[section][key] = max(20, int(round(cfg[section][key] * scale)))
    return cfg


def write(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(artifact) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["calibrate", "evaluate", "report"])
    parser.add_argument("--output-dir", type=Path, default=EXPECTED)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trials-scale", type=float, default=1.0)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    if args.command == "calibrate":
        artifact = run_calibration(scaled_config(args.trials_scale), workers=args.workers)
        write(args.output_dir / TUNING, artifact)
        for method, choice in artifact["tuning"].items():
            print(f"  {method}: {choice['param']} = {choice['value']} ({choice['rule']})")
    elif args.command == "evaluate":
        calibration = json.loads((args.output_dir / TUNING).read_text(encoding="utf-8"))
        artifact = run_evaluation(calibration, workers=args.workers)
        write(args.output_dir / STUDY, artifact)
        for hypothesis in artifact["hypotheses"]:
            print(f"  {hypothesis['outcome']:>13}  {hypothesis['id']}: {hypothesis['statement']}")
        rec = artifact["recommendation"]
        print(f"  recommendation: {rec['method']} ({rec['rule']})")
        for name, holds in artifact["checks"].items():
            print(f"  {'PASS' if holds else 'FAIL'}  {name}")
        if not all(artifact["checks"].values()):
            return 1
    else:
        from plot_null_calibration_study import plot_all  # noqa: E402

        calibration = json.loads((args.output_dir / TUNING).read_text(encoding="utf-8"))
        study = json.loads((args.output_dir / STUDY).read_text(encoding="utf-8"))
        (args.output_dir / REPORT).write_text(render_report(study, calibration), encoding="utf-8")
        for path in plot_all(study, args.figures_dir):
            print(f"  wrote {path}")
    print(f"{args.command} finished in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
