"""Validated, reproducible analysis of user-supplied, regularly sampled CSV data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import platform
import re
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .modules import DepthCalculator, ResonanceDetector
from .rooting import RootingAnalyzer
from .preprocessing import fractional_difference
from ._rooting_timeline import rooting_timeline

NULL_ASSUMPTIONS = {
    "circular_shift": "Joint invariance under independent circular shifts of the analyzed columns (after filtering for whitened scores). Stationarity alone is insufficient.",
    "phase_randomization": "Stationary linear Gaussian processes; each channel's periodogram is preserved.",
    "permutation": "Serial independence; permutation destroys within-channel temporal dependence.",
}

#: Lead-lag statistics drr-analyze offers, with the name reports use for each.
ROOTING_STATISTICS = {
    "lagged_correlation": "lagged correlation",
    "whitened_correlation": "whitened lagged correlation",
}


#: Clock names that state seconds: ``time_s``, ``Time (s)``, ``elapsed seconds``, ``sec``.
_SECONDS_CLOCK = re.compile(
    r"(?:t|times?|timestamps?|elapsed(?: time)?)(?:[ _.\-]*[(\[]|[ _.\-]+)(?:s|secs?|seconds?)[)\]]?"
    r"|secs?|seconds?",
    re.IGNORECASE,
)
#: Clock names that leave the unit open.
_PLAIN_CLOCK = re.compile(r"t|times?|timestamps?|elapsed(?: time)?", re.IGNORECASE)


def _json_safe(value: Any) -> Any:
    """Use JSON null for unavailable numerical values (never NaN/Infinity)."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("drr-framework", "numpy", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _delimiter_hint(header: Sequence[str]) -> str:
    """Name the separator when a one-column header shows the file is not comma-separated."""
    if len(header) != 1:
        return ""
    delimiter = next((d for d in (";", "\t", "|") if d in header[0]), None)
    if delimiter is None:
        return ""
    shown = "tab" if delimiter == "\t" else repr(delimiter)
    return (
        f" The header appears to be separated by {shown}; "
        "drr-analyze reads comma-separated files only."
    )


def _read_header(reader: Any) -> List[str]:
    header: List[str] = next(reader, [])
    if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError("CSV must have nonempty, unique column headers.")
    return header


def _clean_rate(step: float) -> float:
    """Undo the rounding a clock picks up in text: 199.99999998 Hz is 200 Hz."""
    rate = 1.0 / step
    short = float(f"{rate:.6g}")
    return short if abs(short - rate) <= 1e-6 * rate else float(f"{rate:.10g}")


def _read_clock(
    name: str, values: Optional[np.ndarray], problem: str, lines: Sequence[int], *, trusted: bool
) -> Tuple[Optional[float], Optional[str]]:
    """Return ``(rate, None)`` for a regular clock in seconds, or ``(None, reason)``."""
    if values is None:
        return None, f"{name!r} looks like a clock, but it is {problem}."
    intervals = np.diff(values)
    step = float(values[-1] - values[0]) / len(intervals)
    typical = float(np.median(intervals))
    even = np.isclose(intervals, typical, rtol=1e-4, atol=1e-9) & (intervals > 0)
    if not np.all(even):
        first = int(np.argmin(even))
        return None, (
            f"{name!r} is not evenly spaced (first at line {lines[first]} to {lines[first + 1]}). "
            "DRR needs regular sampling."
        )
    if not trusted and not _SECONDS_CLOCK.fullmatch(name.strip()) and step >= 1:
        return None, (
            f"{name!r} goes up by {step:g} each row, and its name does not say in which unit. "
            f"If it counts milliseconds, the rate is {1000.0 / step:.6g} Hz; "
            f"if it counts seconds, {1.0 / step:.6g} Hz."
        )
    return _clean_rate(step), None


def suggest_settings(path: Path, time_column: Optional[str] = None) -> Dict[str, Any]:
    """Read which columns are signals, and the sampling rate when the file states it.

    A signal is a column of finite numbers that vary and are not a straight line,
    which would be a counter or a clock. The rate comes from an evenly spaced clock
    whose name says seconds, or whose plain name (``t``, ``time``) steps by less
    than one; anything else could be another unit, so ``rate_note`` says what is
    missing instead. Naming ``time_column`` states that it is in seconds.

    Nothing in the file is changed. ``skipped`` maps every other column to the
    reason it was left out. The browser lab applies the same rules
    (``DRRCSV.suggest``), and the tests hold the two together.
    """
    if not Path(path).is_file():
        raise ValueError(f"Input file not found: {path}")
    reader = csv.reader(io.StringIO(Path(path).read_bytes().decode("utf-8-sig")), strict=True)
    header = _read_header(reader)
    if len(header) < 2:
        raise ValueError("At least two columns are needed." + _delimiter_hint(header))
    if time_column is not None and time_column not in header:
        raise ValueError(
            f"Columns not found: {time_column}. Available columns: {', '.join(header)}."
        )
    parsed: List[List[float]] = [[] for _ in header]
    problems = [""] * len(header)
    lines: List[int] = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError(
                f"CSV row ending at line {reader.line_num} has the wrong number of fields."
            )
        lines.append(reader.line_num)
        for index, text in enumerate(row):
            if problems[index]:
                continue
            try:
                value = float(text)
            except ValueError:
                value = float("nan")
            if np.isfinite(value):
                parsed[index].append(value)
            elif text.strip():
                problems[index] = f"not a finite number at line {reader.line_num}"
            else:
                problems[index] = f"empty at line {reader.line_num}"
    if len(lines) < 32:
        raise ValueError("At least 32 observations are required.")

    columns: List[str] = []
    skipped: Dict[str, str] = {}
    clocks: List[Tuple[bool, str, Optional[np.ndarray], str]] = []
    for index, name in enumerate(header):
        values = None if problems[index] else np.asarray(parsed[index], dtype=float)
        label = name.strip()
        stated = bool(_SECONDS_CLOCK.fullmatch(label))
        clock = stated or bool(_PLAIN_CLOCK.fullmatch(label))
        # A bare "t" is as likely to be a temperature unless it only ever goes up.
        if label.lower() == "t" and (values is None or np.any(np.diff(values) < 0)):
            clock = False
        if time_column is not None:
            clock = name == time_column
        if clock:
            clocks.append((not stated, name, values, problems[index]))
            skipped[name] = problems[index] or "a clock, not a signal"
        elif values is None:
            skipped[name] = problems[index]
        elif np.all(values == values[0]):
            skipped[name] = "never changes"
        else:
            line = np.linspace(values[0], values[-1], len(values))
            if np.max(np.abs(values - line)) <= 1e-5 * abs(values[-1] - values[0]):
                skipped[name] = "changes in equal steps, like a counter"
            else:
                columns.append(name)

    rate, note, chosen = None, None, None
    for _, name, values, problem in sorted(clocks, key=lambda clock: clock[0]):
        rate, reason = _read_clock(name, values, problem, lines, trusted=time_column is not None)
        if rate is not None:
            chosen, note = name, None
            break
        note = note or reason
    if rate is None and note is None:
        note = "No clock column in seconds was found."
    return {
        "columns": columns,
        "time_column": chosen,
        "sampling_rate": rate,
        "skipped": skipped,
        "rate_note": note,
        "rows": len(lines),
    }


def default_output_dir(path: Path) -> Path:
    """A new directory under ``drr-results`` named after the input, never an existing one."""
    stem = Path(path).stem or "analysis"
    candidate = Path("drr-results") / stem
    suffix = 2
    while candidate.exists():
        candidate = Path("drr-results") / f"{stem}-{suffix}"
        suffix += 1
    return candidate


def analyze_csv(
    path: Path,
    *,
    columns: Sequence[str],
    sampling_rate: float,
    time_column: Optional[str] = None,
    window_size: int = 256,
    max_lag: int = 4,
    n_surrogates: int = 99,
    random_state: int = 42,
    alpha: float = 0.05,
    surrogate_method: str = "circular_shift",
    rooting_method: str = "lagged_correlation",
    difference: bool = False,
    mathematical_features: bool = False,
    fractional_order: Optional[float] = None,
    fractional_width: Optional[int] = None,
    timeline_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Analyze explicit signal columns without dropping, imputing, or sorting rows.

    Optional timestamps must be numeric seconds, strictly increasing, and agree
    with the declared sample rate to relative tolerance 1e-4 (absolute 1e-9 s).
    Optional first or fixed-width fractional differencing is recorded in provenance.
    Fractional differencing uses a trailing filter of 64 observations by default.
    ``mathematical_features`` adds the experimental data-quality checks, phase
    synchronization tests, and evidence record of
    :func:`drr_framework.math_features.analyze_mathematical_features`; without
    it the output is unchanged. ``rooting_method="whitened_correlation"`` scores
    lead-lag after filtering each target and its sources by the target's
    autoregressive whitening filter; the default is ``"lagged_correlation"``.
    Set ``timeline_step`` to advance by that many samples between complete
    windows of length ``window_size``. The timeline is descriptive only.
    """
    if fractional_width is not None and fractional_order is None:
        raise ValueError("fractional_width requires fractional_order.")
    if difference and fractional_order is not None:
        raise ValueError("First and fractional differencing cannot be used together.")
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ValueError("Select at least two distinct signal columns with --columns.")
    if time_column in columns:
        raise ValueError("The time column cannot also be a signal column.")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be finite and positive.")
    for name, integer_value, minimum in (
        ("window_size", window_size, 8),
        ("max_lag", max_lag, 1),
        ("n_surrogates", n_surrogates, 0),
        ("random_state", random_state, 0),
    ):
        if (
            isinstance(integer_value, bool)
            or not isinstance(integer_value, int)
            or integer_value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if surrogate_method not in NULL_ASSUMPTIONS:
        raise ValueError(f"surrogate_method must be one of {', '.join(NULL_ASSUMPTIONS)}.")
    if rooting_method not in ROOTING_STATISTICS:
        raise ValueError(f"rooting_method must be one of {', '.join(ROOTING_STATISTICS)}.")

    # Read once: the checksum describes exactly the bytes used in this run.
    if not Path(path).is_file():
        raise ValueError(f"Input file not found: {path}")
    raw = Path(path).read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = _read_header(reader)
    requested = list(columns) + ([time_column] if time_column else [])
    missing = [name for name in requested if name not in header]
    if missing:
        raise ValueError(
            f"Columns not found: {', '.join(missing)}. "
            f"Available columns: {', '.join(header)}." + _delimiter_hint(header)
        )
    indices = [header.index(name) for name in requested]
    rows = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError(
                f"CSV row ending at line {reader.line_num} has the wrong number of fields."
            )
        values = []
        for name, index in zip(requested, indices):
            try:
                value = float(row[index])
            except ValueError as exc:
                raise ValueError(
                    f"Column {name!r}, line {reader.line_num}: expected a finite number."
                ) from exc
            if not np.isfinite(value):
                raise ValueError(f"Column {name!r}, line {reader.line_num}: non-finite value.")
            values.append(value)
        rows.append(values)
    if len(rows) < 32:
        raise ValueError("At least 32 observations are required.")
    values_array = np.asarray(rows, dtype=float)
    if time_column:
        intervals = np.diff(values_array[:, -1])
        expected = 1.0 / sampling_rate
        bad = ~np.isclose(intervals, expected, rtol=1e-4, atol=1e-9) | (intervals <= 0)
        if np.any(bad):
            first = int(np.argmax(bad))
            # Header is line 1, so data row i (0-based) is on line i + 2.
            detail = (
                f"First irregular step: line {first + 2} to {first + 3}, "
                f"{intervals[first]:.6g} s (expected {expected:.6g} s)."
            )
            median = float(np.median(intervals))
            if median > 0 and not np.isclose(median, expected, rtol=1e-4, atol=1e-9):
                detail += (
                    f" The typical step is {median:.6g} s, i.e. about {1.0 / median:.6g} Hz; "
                    "check --sampling-rate."
                )
            raise ValueError(
                "Timestamps must increase uniformly and match --sampling-rate; "
                "resolve gaps, duplicates, or rate mismatches before analysis. " + detail
            )
    data = values_array[:, : len(columns)]
    if difference:
        data = np.diff(data, axis=0)
    elif fractional_order is not None:
        if fractional_width is None:
            fractional_width = 64
        data = fractional_difference(data, order=fractional_order, width=fractional_width)
    if window_size > len(data):
        suggestion = max(8, 2 ** int(np.floor(np.log2(len(data))))) if len(data) >= 8 else None
        raise ValueError(
            f"window_size ({window_size}) exceeds the {len(data)} observations available "
            "after preprocessing." + (f" Try --window-size {suggestion}." if suggestion else "")
        )
    if max_lag > len(data) - 3:
        raise ValueError(
            f"max_lag ({max_lag}) must leave at least three paired observations; "
            f"use --max-lag {len(data) - 3} or less."
        )
    if not np.isfinite(data).all():
        raise ValueError("Preprocessing produced non-finite values; rescale the input.")
    for index, name in enumerate(columns):
        if np.all(data[:, index] == data[0, index]):
            raise ValueError(f"Signal column {name!r} is constant after preprocessing.")

    timeline = None
    if timeline_step is not None:
        timeline = rooting_timeline(
            data,
            columns=columns,
            sampling_rate=sampling_rate,
            times=values_array[:, -1] if time_column else None,
            offset=len(rows) - len(data),
            window_size=window_size,
            step=timeline_step,
            max_lag=max_lag,
            method=rooting_method,
        )

    channels = {}
    for index, name in enumerate(columns):
        series = data[:, index]
        spectrum = ResonanceDetector().detect(series, method="fft", sampling_rate=sampling_rate)
        frequencies = spectrum["dominant_freq"]
        channels[name] = {
            "dominant_frequency_hz": float(frequencies[0]) if len(frequencies) else None,
            "spectrum": spectrum,
            "depth": DepthCalculator().calculate(
                series, window_size, sampling_rate=sampling_rate, resonance_frequencies=frequencies
            ),
        }
    rooting = RootingAnalyzer().analyze(
        data,
        max_lag=max_lag,
        n_surrogates=n_surrogates,
        random_state=random_state,
        alpha=alpha,
        surrogate_method=surrogate_method,
        correction="max_statistic",
        method=rooting_method,
    )
    # Preserve matrix order while presenting original names on edges.
    dimension_names = {f"dim_{index}": name for index, name in enumerate(columns)}
    for collection in ("candidate_edges", "significant_edges"):
        for edge in rooting[collection]:
            edge["source"] = dimension_names[edge["source"]]
            edge["target"] = dimension_names[edge["target"]]
            edge["lag_seconds"] = edge["lag"] / sampling_rate
    rooting["matrix_columns"] = list(columns)
    if "whitening" in rooting:
        rooting["whitening"]["columns"] = list(columns)
    warnings = [
        "Statistical lead-lag relationships do not establish causation.",
        "Resonance depth is descriptive, not a significance test or a calibrated probability.",
        "Null assumptions are not automatically verified; nonstationary data can inflate false alarms.",
    ]
    if not time_column:
        warnings.append("Sampling regularity was not checked: no time column was supplied.")
    if difference:
        warnings.append("Results describe first differences, not original signal levels.")
    if n_surrogates == 0:
        warnings.append(
            "Inference is disabled. Candidate edges are exploratory; no significance claim is available."
        )
    elif 1.0 / (n_surrogates + 1) > alpha:
        warnings.append(
            "Too few surrogates to reach alpha; increase --n-surrogates before interpreting absent edges."
        )
    parameters = {
        "columns": list(columns),
        "sampling_rate": sampling_rate,
        "time_column": time_column,
        "window_size": window_size,
        "max_lag": max_lag,
        "n_surrogates": n_surrogates,
        "random_state": random_state,
        "alpha": alpha,
        "surrogate_method": surrogate_method,
        "difference": difference,
        "spectral_method": "fft",
        "rooting_method": rooting_method,
        "correction": "max_statistic",
    }
    if "circular_sampler" in rooting:
        parameters["circular_sampler"] = rooting["circular_sampler"]
    if fractional_order is not None and fractional_width is not None:
        parameters["fractional_order"] = float(fractional_order)
        parameters["fractional_width"] = int(fractional_width)
        warnings.append(
            f"Fractional differencing used order {fractional_order:g} and width {fractional_width}. "
            f"The first {fractional_width - 1} rows supply warm-up history. "
            "The truncated filter can retain a stochastic trend."
        )
    if timeline_step is not None:
        parameters["timeline_step"] = timeline_step
        warnings.append(
            "The timeline is descriptive. There are no window-level significance tests. "
            "Overlapping windows share samples and even noise can have a strongest pair."
        )
    features = None
    if mathematical_features:
        from .math_features import analyze_mathematical_features

        parameters["mathematical_features"] = True
        features = analyze_mathematical_features(
            data,
            sampling_rate,
            column_names=list(columns),
            random_state=random_state,
            data_source=Path(path).name,
        )
        warnings.append(
            "Mathematical features are experimental; their measured behavior on synthetic data "
            "is in results/expected/resonance_math_benchmark.json."
        )
    provenance = {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "input_rows": len(rows),
        "analyzed_rows": len(data),
        "versions": _versions(),
        "parameters": parameters,
    }
    run_id = hashlib.sha256(
        json.dumps(provenance, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "provenance": provenance,
        "null_assumption": NULL_ASSUMPTIONS[surrogate_method],
        "warnings": warnings,
        "channels": channels,
        "rooting": rooting,
    }
    if features is not None:
        payload["mathematical_features"] = features
    if timeline is not None:
        payload["timeline"] = timeline
    return _json_safe(payload)


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, (int, float)) else "n/a"


def _feature_lines(features: Dict[str, Any], cell: Callable[[Any], str]) -> List[str]:
    """Report section for the experimental mathematical features."""
    quality = features["data_quality"]
    record = features["evidence_record"]
    lines = [
        "",
        "## Experimental mathematical features",
        "",
        f"Evidence record `{record['record_id']}`: **{record['conclusion']['status']}**.",
        "",
        *[f"- {cell(reason)}" for reason in record["conclusion"]["reasons"]],
        "",
        "Data-quality gate: "
        + (
            "**abstains**: relationship tests are not interpretable here."
            if quality["abstain"]
            else "passes."
        ),
        "",
        *[f"- {cell(item)}" for item in quality["reasons"] + quality["warnings"]],
    ]
    phase = features.get("phase_synchrony")
    if phase:
        lines += [
            "",
            "| Channel pair | Status | Ratio n:m | PLV | Holm-adjusted p | Effective phase samples |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
        for pair in phase["pairs"]:
            ratio = pair["selected_ratio"]
            lines.append(
                f"| {cell(pair['channels'][0])} – {cell(pair['channels'][1])} | {pair['status']} |"
                f" {f'{ratio[0]}:{ratio[1]}' if ratio else 'n/a'} | {_number(pair['plv'])} |"
                f" {_number(pair['adjusted_p_value'])} | {_number(pair['effective_samples'])} |"
            )
        lines += [
            "",
            "Phase synchronization is undirected. An inconclusive pair is not evidence of no "
            "relationship.",
        ]
    return lines


def _timeline_lines(timeline: Dict[str, Any], cell: Callable[[Any], str]) -> List[str]:
    windows = timeline["windows"]
    lines = [
        "",
        "## Lead-lag timeline (descriptive)",
        "",
        f"{len(windows)} complete windows. Samples are zero-based and inclusive. "
        f"Trailing samples outside the last window: {timeline['trailing_samples']}.",
        "",
        "Each row ranks absolute scores. Drift compares the full directed score matrix "
        "with the preceding window. Migration compares the outgoing shares. "
        "Both range from 0 to 1. A constant channel or zero scores break the comparison.",
        "",
        "| Samples | End (s) | Strongest pair or status | Lag (samples) | Score | Drift | Migration |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in windows:
        pair = row["strongest_pair"]
        label = (
            f"{cell(pair['source'])} → {cell(pair['target'])}"
            if pair
            else row["status"].replace("_", " ")
        )
        lag = pair["lag"] if pair else "n/a"
        score = _number(pair["score"]) if pair else "n/a"
        lines.append(
            f"| {row['first_sample']}–{row['last_sample']} | {row['last_time_seconds']:.10g} | "
            f"{label} | {lag} | {score} | {_number(row['topology_drift'])} | "
            f"{_number(row['root_migration'])} |"
        )
    return lines


def render_report(payload: Dict[str, Any]) -> str:
    """Render a compact review report alongside the complete machine-readable output."""

    def cell(value: Any) -> str:
        return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")

    provenance = payload["provenance"]
    rooting = payload["rooting"]
    lines = [
        "# DRR analysis report",
        "",
        f"Run: `{payload['run_id']}`",
        "",
        f"Input SHA-256: `{provenance['input_sha256']}`",
        "",
        f"Analyzed **{provenance['analyzed_rows']} observations** across **{len(payload['channels'])} channels**.",
        "",
        "## Interpretation boundaries",
        "",
        *[f"- {warning}" for warning in payload["warnings"]],
        "",
        "## Channel diagnostics",
        "",
        "| Channel | Dominant frequency (Hz) | Resonance depth |",
        "| --- | ---: | ---: |",
    ]
    for name, result in payload["channels"].items():
        frequency = result["dominant_frequency_hz"]
        frequency_label = f"{frequency:.6g}" if frequency is not None else "No detected peak"
        depth = result["depth"]["resonance_depth"]
        lines.append(f"| {cell(name)} | {frequency_label} | {depth:.6g} |")
    lines.extend(
        [
            "",
            "## Lead-lag inference",
            "",
            f"Null assumption: {payload['null_assumption']}",
            "",
        ]
    )
    if "whitening" in rooting:
        orders = ", ".join(
            f"{cell(name)} {order}"
            for name, order in zip(rooting["whitening"]["columns"], rooting["whitening"]["orders"])
        )
        lines.extend(
            [
                f"Statistic: {ROOTING_STATISTICS['whitened_correlation']}; "
                f"target AR orders: {orders}.",
                "",
            ]
        )
    lines.extend(
        [
            f"Max-statistic correction; alpha = {rooting['alpha']}; surrogates = {rooting['n_surrogates']}.",
            "",
            f"Minimum attainable p-value: {rooting['minimum_attainable_p_value']:.6g}.",
            "",
        ]
    )
    if not rooting["inference_available"]:
        lines.append(
            "**Inference disabled.** Inspect candidate edges in analysis.json for exploration only."
        )
    elif not rooting["significant_edges"]:
        lines.append(
            "No candidate edge passed the selected test. This does not demonstrate absence of a relationship."
        )
    else:
        lines.extend(
            [
                "| Source | Target | Lag (samples) | Lag (seconds) | Adjusted p-value |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for edge in rooting["significant_edges"]:
            lines.append(
                f"| {cell(edge['source'])} | {cell(edge['target'])} | {edge['lag']} | "
                f"{edge['lag_seconds']:.6g} | {edge['adjusted_p_value']:.6g} |"
            )
    if "timeline" in payload:
        lines.extend(_timeline_lines(payload["timeline"], cell))
    if "mathematical_features" in payload:
        lines.extend(_feature_lines(payload["mathematical_features"], cell))
    lines.extend(
        [
            "",
            "## Reproduction settings",
            "",
            "```json",
            json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False),
            "```",
            "",
            "Full spectra, depth components, candidate edges, test matrices, and versions are in analysis.json.",
            "",
            "Before interpreting a result, check the null assumptions, compare an appropriate baseline, "
            "and validate on a separate dataset. These diagnostics do not transfer evidence between domains.",
            "",
        ]
    )
    return "\n".join(lines)


def write_bundle(payload: Dict[str, Any], output_dir: Path) -> None:
    """Publish both files together; refuse existing destinations rather than overwrite evidence."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. Choose a new directory."
        )
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    report = render_report(payload)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".drr-", dir=output_dir.parent) as staging:
        staged = Path(staging) / "bundle"
        staged.mkdir()
        (staged / "analysis.json").write_text(encoded, encoding="utf-8")
        (staged / "report.md").write_text(report, encoding="utf-8")
        staged.rename(output_dir)


def summarize(payload: Dict[str, Any], destination: Path) -> List[str]:
    """Short terminal summary of the findings, so a run is useful without opening files."""
    rooting = payload["rooting"]
    parameters = payload["provenance"]["parameters"]
    lines = [f"Analyzed {payload['provenance']['analyzed_rows']} rows.", "", "Dominant frequency:"]
    width = max(len(name) for name in payload["channels"])
    for name, result in payload["channels"].items():
        frequency = result["dominant_frequency_hz"]
        label = f"{frequency:.6g} Hz" if frequency is not None else "no detected peak"
        depth = result["depth"]["resonance_depth"]
        lines.append(f"  {name:<{width}}  {label}  (resonance depth {_number(depth)})")
    lines.append("")
    if rooting.get("method") == "whitened_correlation":
        lines.append(f"Lead-lag statistic: {ROOTING_STATISTICS['whitened_correlation']}")
    if not rooting["inference_available"]:
        lines.append(
            "Lead-lag: inference disabled (--n-surrogates 0); see candidate edges in analysis.json."
        )
    elif not rooting["significant_edges"]:
        lines.append(
            f"Lead-lag: no edge passed the test at alpha = {rooting['alpha']} "
            "(this does not show that no relationship exists)."
        )
        lag = parameters["max_lag"]
        lines.append(
            f"  Searched delays up to {lag} sample{'' if lag == 1 else 's'} "
            f"({lag / parameters['sampling_rate']:.6g} s). Use --max-lag to look further."
        )
    else:
        lines.append(f"Lead-lag edges passing the test at alpha = {rooting['alpha']}:")
        for edge in rooting["significant_edges"]:
            lines.append(
                f"  {edge['source']} -> {edge['target']}  lag {edge['lag']} samples "
                f"({edge['lag_seconds']:.6g} s), adjusted p = {edge['adjusted_p_value']:.4g}"
            )
        lines.append(
            "  DRR searches delays of one sample or more, so slow signals that move at the same "
            "moment can also pass with a short lag."
        )
        if any(edge["lag"] == parameters["max_lag"] for edge in rooting["significant_edges"]):
            lines.append(
                "  A lag at the end of the search range may really be longer. "
                "Use --max-lag to look further."
            )
    if "timeline" in payload:
        timeline = payload["timeline"]
        lines.append(
            f"Descriptive timeline: {len(timeline['windows'])} windows, "
            f"{timeline['trailing_samples']} trailing samples outside the last window."
        )
    lines += [
        "",
        f"Report:       {destination / 'report.md'}",
        f"Full results: {destination / 'analysis.json'}",
        "",
    ]
    lines += [f"Note: {warning}" for warning in payload["warnings"]]
    return lines


EPILOG = """\
examples:
  drr-analyze recording.csv

  drr-analyze data/raw/coupled_oscillator_sample.csv \\
    --columns dim_0 dim_1 dim_2 --sampling-rate 200 \\
    --time-column time_seconds --output-dir results/my-first-analysis

With only a file name, DRR uses every numeric column that varies, reads the
sampling rate from an evenly spaced clock in seconds, and says what it chose.

The CSV must be comma-separated with a header row, regularly sampled, and
contain only finite numbers in the selected columns. Rows are never dropped,
sorted, or imputed. Guide: docs/user-guide.md#analyze-a-csv
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drr-analyze",
        description="Analyze regularly sampled CSV signals and export a reproducible DRR report.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="UTF-8 CSV with a header row.")
    parser.add_argument(
        "--columns",
        nargs="+",
        help="At least two signal column names (default: every numeric column that varies).",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        help="Samples per second (default: read from an evenly spaced clock in seconds).",
    )
    parser.add_argument("--time-column", help="Numeric time column in seconds.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for JSON and Markdown (default: drr-results/<file name>).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        help="Samples per window for resonance depth (default 256, or the largest power of two "
        "that fits a shorter recording; at least 8).",
    )
    parser.add_argument(
        "--timeline-step",
        type=int,
        help="Add a descriptive lead-lag timeline. Advance 1 to --window-size samples per window.",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=4,
        help="Largest lead-lag, in samples, to test (default 4).",
    )
    parser.add_argument(
        "--n-surrogates",
        type=int,
        default=99,
        help="Surrogate draws for the significance test (default 99); 0 disables inference.",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="Seed for surrogate draws (default 42)."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Family-wise significance level for lead-lag edges (default 0.05).",
    )
    parser.add_argument(
        "--surrogate-method",
        choices=list(NULL_ASSUMPTIONS),
        default="circular_shift",
        help="Null model for the significance test (default circular_shift).",
    )
    parser.add_argument(
        "--rooting-method",
        choices=list(ROOTING_STATISTICS),
        default="lagged_correlation",
        help=(
            "Lead-lag statistic (default lagged_correlation). whitened_correlation first "
            "removes each target's own rhythm and memory; see docs/whitened-rooting.md."
        ),
    )
    preprocessing = parser.add_mutually_exclusive_group()
    preprocessing.add_argument(
        "--difference",
        action="store_true",
        help="Analyze first differences; recorded in provenance.",
    )
    preprocessing.add_argument(
        "--fractional-order",
        type=float,
        help="Causal fractional-difference order, strictly between 0 and 1.",
    )
    parser.add_argument(
        "--fractional-width",
        type=int,
        help="Number of trailing weights with --fractional-order (default 64).",
    )
    parser.add_argument(
        "--mathematical-features",
        action="store_true",
        help="Add experimental data-quality checks, phase-synchronization tests, and an evidence record.",
    )
    args = parser.parse_args(argv)
    options = vars(args).copy()
    path = options.pop("input")
    destination = options.pop("output_dir") or default_output_dir(path)
    notes: List[str] = []
    try:
        if None in (options["columns"], options["sampling_rate"], options["window_size"]):
            notes = _fill_from_file(path, options)
        if destination.exists():
            raise FileExistsError(
                f"Output directory already exists: {destination}. Choose a new directory."
            )
        payload = analyze_csv(path, **options)
        write_bundle(payload, destination)
    except UnicodeError:
        _fail(parser, f"{path} is not valid UTF-8 text; re-save it as a UTF-8 CSV.")
    except csv.Error as exc:
        _fail(parser, f"Could not parse {path} as CSV: {exc}")
    except (ValueError, OSError) as exc:
        _fail(parser, str(exc))
    print("\n".join(notes + summarize(payload, destination)))
    return 0


def _fill_from_file(path: Path, options: Dict[str, Any]) -> List[str]:
    """Fill the settings the person left out, and describe each one that was read."""
    found = suggest_settings(path, options["time_column"])
    notes = []
    if options["columns"] is None:
        if len(found["columns"]) < 2:
            reasons = "; ".join(f"{name}: {why}" for name, why in found["skipped"].items())
            raise ValueError(
                f"DRR needs at least two signal columns and found {len(found['columns'])}. "
                f"Skipped: {reasons or 'none'}."
            )
        options["columns"] = found["columns"]
        notes.append(f"  Signals: {', '.join(found['columns'])}")
        skipped = {k: v for k, v in found["skipped"].items() if k != found["time_column"]}
        if skipped:
            notes.append("  Skipped: " + "; ".join(f"{k} ({v})" for k, v in skipped.items()))
    if options["sampling_rate"] is None:
        if found["sampling_rate"] is None:
            raise ValueError(
                f"{found['rate_note']} Add --sampling-rate with the number of samples per second."
            )
        options["sampling_rate"] = found["sampling_rate"]
        options["time_column"] = found["time_column"]
        notes.append(f"  Clock:   {found['time_column']}, {found['sampling_rate']:g} Hz")
    if options["window_size"] is None:
        rows = found["rows"] - int(options["difference"])
        if options["fractional_order"] is not None:
            rows -= (options["fractional_width"] or 64) - 1
        window = min(256, 2 ** int(np.log2(max(rows, 8))))
        options["window_size"] = window
        if window < 256:
            notes.append(f"  Window:  {window} samples, to fit the recording")
    return ["Read from the file:", *notes, ""] if notes else []


def _fail(parser: argparse.ArgumentParser, message: str) -> None:
    """Report a data or file problem without repeating the usage block."""
    parser.exit(2, f"{parser.prog}: error: {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
