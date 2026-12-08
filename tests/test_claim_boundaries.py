"""The README's performance language stays tied to the external artifact."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "expected" / "qbo_structural_change_benchmark.json"
NULL_STUDY = ROOT / "results" / "expected" / "dependent_noise_null_study.json"
WHITENED_STUDY = ROOT / "results" / "expected" / "whitened_rooting_study.json"


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_architecture_names_core_substrate_and_adapters():
    readme = _read("README.md")
    architecture = _read("docs/architecture.md")
    assert "DRR core → validation substrate → domain adapters" in architecture
    for layer in ("validation substrate", "Domain adapters"):
        assert layer.lower() in readme.lower()
        assert layer.lower() in architecture.lower()
    assert "A domain claim stays in its adapter." in architecture


def test_benchmark_documents_point_at_every_artifact():
    for name in ("DRR_BENCHMARKS.md", "DRR_VALIDATION_REPORT.md"):
        text = _read(name)
        assert "qbo_structural_change_benchmark.json" in text, name
        assert "rooting_calibration_study.json" in text, name
        assert "dependent_noise_null_study.json" in text, name
        assert "whitened_rooting_study.json" in text, name


def test_withdrawn_figures_do_not_return():
    """These figures had no generating code or data in the repository."""
    withdrawn = (
        "**0.842**",
        "**0.891**",
        "**18.5**",
        "+185 bps",
        "+6 to +10 days",
        "12 to 18 days",
        "D_R < 0.25$) with 0",
    )
    for name in ("DRR_BENCHMARKS.md", "README.md", "docs/faq.md"):
        text = _read(name)
        for figure in withdrawn:
            assert figure not in text, (name, figure)
    assert "Empirical Answer" not in _read("DRR_BENCHMARKS.md")


def test_benchmark_calibration_rows_are_the_artifact_rows():
    from drr_framework.calibration import render_calibration_report

    calibration = json.loads(
        (ROOT / "results" / "expected" / "rooting_calibration_study.json").read_text(
            encoding="utf-8"
        )
    )
    rendered = set(render_calibration_report(calibration).splitlines())
    benchmarks = _read("DRR_BENCHMARKS.md")
    rows = [
        line
        for line in benchmarks.splitlines()
        if line.startswith("| 0.")
        or line.startswith("| 1.")
        or line.startswith("| ar1_")
        or line.startswith("| tone_")
    ]
    calibration_rows = [row for row in rows if "conventional" not in row and "ablation" not in row]
    assert len(calibration_rows) >= 20
    for row in calibration_rows:
        assert row in rendered, row


def test_benchmark_null_study_rows_are_the_artifact_rows():
    from drr_framework.dependent_noise import render_dependent_noise_report

    artifact = json.loads(NULL_STUDY.read_text(encoding="utf-8"))
    rendered = set(render_dependent_noise_report(artifact).splitlines())
    methods = {"circular_shift", "phase_randomization", "permutation"}
    for name in ("DRR_BENCHMARKS.md", "docs/MATH_RESEARCH.md"):
        rows = [
            line
            for line in _read(name).splitlines()
            if line.startswith(("| fGn", "| GARCH", "| Random walk"))
            and line.split("|")[2].strip() in methods
        ]
        assert len(rows) >= 26, name
        for row in rows:
            assert row in rendered, (name, row)


def test_hypothesis_outcomes_in_the_docs_are_the_artifact_outcomes():
    """Each preregistered hypothesis is named with its recorded outcome, not a softer word."""
    artifact = json.loads(NULL_STUDY.read_text(encoding="utf-8"))
    research = _read("docs/MATH_RESEARCH.md")
    for hypothesis in artifact["hypotheses"]:
        line = next(
            (line for line in research.splitlines() if line.startswith(f"| {hypothesis['id']} |")),
            None,
        )
        assert line is not None, hypothesis["id"]
        assert hypothesis["outcome"] in line, (hypothesis["id"], line)
    assert "NOT TESTED" not in research


def test_reviewed_claim_status_is_the_status_named_in_the_docs():
    status = json.loads(ARTIFACT.read_text(encoding="utf-8"))["claim"]["status"]
    assert status == "not_supported"
    assert "not supported" in _read("README.md").lower()
    for name in (
        "docs/external-evidence.md",
        "docs/faq.md",
        "docs/architecture.md",
        "DRR_BENCHMARKS.md",
        "DRR_VALIDATION_REPORT.md",
        "DRR_LIMITATIONS.md",
    ):
        assert status in _read(name)


def _section(text: str, heading: str) -> str:
    """The lines under ``heading`` up to the next heading of the same level."""
    level = heading.split(" ", 1)[0] + " "
    lines = text.splitlines()
    start = lines.index(heading) + 1
    end = next(
        (i for i in range(start, len(lines)) if lines[i].startswith(level)),
        len(lines),
    )
    return "\n".join(lines[start:end])


def test_whitened_study_rows_and_outcomes_in_the_docs_are_the_artifacts():
    """Rows copied from DRR-WR-001 match its rendered report; outcomes keep their words."""
    from drr_framework.whitened_rooting import render_whitened_rooting_report

    artifact = json.loads(WHITENED_STUDY.read_text(encoding="utf-8"))
    rendered = set(render_whitened_rooting_report(artifact).splitlines())
    labels = tuple(f"| {row['label']} |" for rows in artifact["sections"].values() for row in rows)
    copies = (
        ("docs/whitened-rooting.md", _read("docs/whitened-rooting.md"), 28),
        (
            "DRR_BENCHMARKS.md",
            _section(
                _read("DRR_BENCHMARKS.md"),
                "## 7. Does whitening each target fix rooting under memory?",
            ),
            10,
        ),
    )
    for name, text, minimum in copies:
        rows = [line for line in text.splitlines() if line.startswith(labels)]
        assert len(rows) >= minimum, name
        for row in rows:
            assert row in rendered, (name, row)

    doc = _read("docs/whitened-rooting.md")
    for hypothesis in artifact["hypotheses"]:
        line = next(
            (line for line in doc.splitlines() if line.startswith(f"| {hypothesis['id']} |")),
            None,
        )
        assert line is not None, hypothesis["id"]
        assert f"**{hypothesis['outcome'].replace('_', ' ')}**" in line, (hypothesis["id"], line)


def test_readme_quotes_the_whitened_study_from_its_artifact():
    artifact = json.loads(WHITENED_STUDY.read_text(encoding="utf-8"))
    sections = artifact["sections"]
    deepest = sections["memory"][-1]
    walk = next(row for row in sections["size"] if row["id"] == "random_walk")

    def count(row, method, event):
        measured = row["methods"][method][event]
        return f"{measured['count']}/{measured['trials']}"

    supported = sum(h["outcome"] == "supported" for h in artifact["hypotheses"])
    expected = (
        f"AR(1) {deepest['ar']:.2f}",
        count(deepest, "whitened_correlation", "exact"),
        count(deepest, "lagged_correlation", "exact"),
        count(deepest, "lagged_correlation", "reverse"),
        count(walk, "lagged_correlation", "any_edge"),
        count(walk, "whitened_correlation", "any_edge"),
        f"{supported} of {len(artifact['hypotheses'])}",
    )
    rows = [
        line
        for line in _read("README.md").splitlines()
        if line.startswith("| ") and "docs/whitened-rooting.md" in line
    ]
    assert any(all(text in row for text in expected) for row in rows), expected
