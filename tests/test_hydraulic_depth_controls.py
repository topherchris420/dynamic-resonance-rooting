"""Run small hydraulic-control fixtures in isolation; CI does not fetch UCI data."""

import subprocess
import sys
from pathlib import Path


def test_hydraulic_depth_controls():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(root / "experiments" / "hydraulic_depth_controls"),
            "-v",
        ],
        cwd=root,
        check=True,
    )
