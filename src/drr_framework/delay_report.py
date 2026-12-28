"""Standalone offline window explorer. Derived waveform samples are private."""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _scale(samples: np.ndarray) -> List[float]:
    # Use display coordinates only. Do not feed these rounded values back into scoring.
    span = float(np.ptp(samples))
    if span == 0:
        return [0.0] * len(samples)
    return [float(round(v, 5)) for v in ((samples - samples.min()) / span * 2 - 1)]


def render(samples: np.ndarray, windows: List[Dict[str, Any]], receipt: Dict[str, Any]) -> bytes:
    traces = []
    for window in windows:
        start = window["first_sample"]
        block = samples[start : start + window["samples"]]
        traces.append([_scale(block[:, 0]), _scale(block[:, 1])])

    data = {"receipt": receipt, "windows": windows, "traces": traces}
    raw_data = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
    template = Path(__file__).with_name("delay_report.html").read_text(encoding="utf-8")
    placeholder = "/*DATA*/ null"
    if template.count(placeholder) != 1:
        raise ValueError("expected one trace placeholder in the report")
    page = template.replace(placeholder, raw_data.replace("<", r"\u003c"))
    for name in ("style", "script"):
        content = page.split("<" + name + ">", 1)[1].split("</" + name + ">", 1)[0]
        digest = base64.b64encode(hashlib.sha256(content.encode("utf-8")).digest()).decode("ascii")
        page = page.replace(name.upper() + "_HASH", "sha256-" + digest, 1)
    return page.encode("utf-8")
