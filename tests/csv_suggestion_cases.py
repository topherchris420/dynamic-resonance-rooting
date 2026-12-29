"""Recordings the browser lab and drr-analyze must read the same way.

Each case is ``(name, csv_text, expected)``. ``expected`` lists the signals, the
clock and the sampling rate, plus the columns that must be skipped and a phrase
the rate note must contain when the rate cannot be read.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

ROWS = 64


def _a(i: int) -> float:
    return round(math.sin(0.7 * i) + 0.3 * math.cos(2.1 * i), 6)


def _b(i: int) -> float:
    return round(math.cos(0.4 * i) - 0.2 * math.sin(1.7 * i), 6)


def table(header: str, row, rows: int = ROWS) -> str:
    lines = [header] + [",".join(str(cell) for cell in row(i)) for i in range(rows)]
    return "\n".join(lines) + "\n"


def _gap(i: int) -> float:
    return i / 100 if i < 10 else (i + 5) / 100


CASES: List[Tuple[str, str, Dict[str, Any]]] = [
    (
        "seconds in the name",
        table("time_seconds,a,b", lambda i: (i / 200, _a(i), _b(i))),
        {"columns": ["a", "b"], "time_column": "time_seconds", "sampling_rate": 200.0},
    ),
    (
        "seconds in brackets, slower than 1 Hz",
        table("Time (s),a,b", lambda i: (60 * i, _a(i), _b(i))),
        {"columns": ["a", "b"], "time_column": "Time (s)", "sampling_rate": 0.01666666667},
    ),
    (
        "plain name with a step under one",
        table("t,a,b", lambda i: (round(5 + i * 0.01, 2), _a(i), _b(i))),
        {"columns": ["a", "b"], "time_column": "t", "sampling_rate": 100.0},
    ),
    (
        "milliseconds under a plain name",
        table("time,a,b", lambda i: (10 * i, _a(i), _b(i))),
        {"columns": ["a", "b"], "time_column": None, "sampling_rate": None, "note": "100 Hz"},
    ),
    (
        "milliseconds in the name",
        table("time_ms,a,b", lambda i: (10 * i, _a(i), _b(i))),
        {
            "columns": ["a", "b"],
            "time_column": None,
            "sampling_rate": None,
            "skipped": ["time_ms"],
            "note": "No clock",
        },
    ),
    (
        "row counter and nothing else",
        table("row,a,b", lambda i: (i, _a(i), _b(i))),
        {
            "columns": ["a", "b"],
            "time_column": None,
            "sampling_rate": None,
            "skipped": ["row"],
            "note": "No clock",
        },
    ),
    (
        "gap in the clock",
        table("time_s,a,b", lambda i: (_gap(i), _a(i), _b(i))),
        {
            "columns": ["a", "b"],
            "time_column": None,
            "sampling_rate": None,
            "note": "line 11 to 12",
        },
    ),
    (
        "dates, words, blanks and a stuck sensor",
        table(
            "timestamp,a,label,b,stuck,holes",
            lambda i: (f"2026-01-01 00:00:{i:02d}", _a(i), "ok", _b(i), 3, "" if i == 4 else _a(i)),
        ),
        {
            "columns": ["a", "b"],
            "time_column": None,
            "sampling_rate": None,
            "skipped": ["timestamp", "label", "stuck", "holes"],
            "note": "not a finite number",
        },
    ),
    (
        "t that is a temperature",
        table("t,a", lambda i: (_b(i), _a(i))),
        {"columns": ["t", "a"], "time_column": None, "sampling_rate": None, "note": "No clock"},
    ),
    (
        "tiny signals are still signals",
        table("time_s,a,b", lambda i: (i / 50, f"{_a(i) * 1e-12:.6e}", f"{_b(i) * 1e-12:.6e}")),
        {"columns": ["a", "b"], "time_column": "time_s", "sampling_rate": 50.0},
    ),
    (
        "epoch seconds",
        table("timestamp_s,a,b", lambda i: (f"{1767000000 + i * 0.02:.2f}", _a(i), _b(i))),
        {"columns": ["a", "b"], "time_column": "timestamp_s", "sampling_rate": 50.0},
    ),
]
