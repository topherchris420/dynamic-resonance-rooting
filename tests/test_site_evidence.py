"""The site shows computed numbers, and its evidence matches the artifacts."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "index.html"
CHARTS = ROOT / "evidence.html"
SCRIPTS = ROOT / "assets" / "web-demo"

sys.path.insert(0, str(ROOT / "scripts"))
import sync_site_evidence  # noqa: E402


def _embedded(page: Path) -> dict:
    match = sync_site_evidence.BLOCK.search(page.read_text(encoding="utf-8"))
    assert match, f"{page.name} lost its evidence block"
    return json.loads(match.group(2))


def test_page_evidence_matches_the_committed_artifacts():
    assert _embedded(CHARTS) == sync_site_evidence.build_evidence()
    assert _embedded(HOME) == sync_site_evidence.build_home_evidence()
    assert sync_site_evidence.main(["--check"]) == 0


def test_scoreboard_lists_every_outside_test_with_its_recorded_verdict():
    recorded = {}
    for name, path in sync_site_evidence.OUTSIDE.items():
        data = json.loads((ROOT / path).read_text(encoding="utf-8"))
        recorded[name] = data
    verdicts = {
        "hydraulic": recorded["hydraulic"]["primary"]["comparison"]["classification"],
        "wind": recorded["wind"]["claim"]["status"],
        "daily_forecast": recorded["daily_forecast"]["verdict"],
        "breakdown": recorded["breakdown"]["simulation"]["verdict"],
        "industries": recorded["industries"]["screen"],
        "perpetuals": recorded["perpetuals"]["screen"],
        "quotes": recorded["quotes"]["screen"],
    }
    page = HOME.read_text(encoding="utf-8")
    shown = dict(re.findall(r'<li id="test-(\w+)" data-status="(\w+)">', page))
    assert shown == {k: v.lower().replace(" ", "_") for k, v in verdicts.items()}
    assert sorted(shown.values()) == ["not_supported"] * 6 + ["supported"]
    assert "One outside test passed. Six did not." in page
    board = sync_site_evidence.SCOREBOARD.search(page).group(2)
    assert board.count("Not supported</p>") == 6
    # The one win carries its own caveat, and every line leads to a report that exists.
    assert "stronger frequency-based method scored 0.99" in board
    reports = re.findall(re.escape(sync_site_evidence.REPOSITORY) + r'([^"]+)"', board)
    assert len(reports) == 7
    assert all((ROOT / report).is_file() for report in reports)


def test_pages_run_the_tested_engine_and_no_hardcoded_readings():
    page = HOME.read_text(encoding="utf-8")
    order = [page.index(f"assets/web-demo/{x}.js") for x in ("drr-engine", "first-move", "script")]
    assert order == sorted(order)
    for source in (HOME, CHARTS):
        # The v4.3 page printed readings such as 0.847 and 84.7% that no computation produced.
        visible = sync_site_evidence.BLOCK.sub("", source.read_text(encoding="utf-8"))
        # Slider <output> elements echo their input's value; everything else must be computed.
        visible = re.sub(r"<output[^>]*>.*?</output>", "", visible, flags=re.S)
        assert not re.search(r">\s*\d+\.\d{2,}\s*%?\s*<", visible), source.name
    for script in ("script.js", "first-move.js"):
        assert "DRR.rooting(" in (SCRIPTS / script).read_text(encoding="utf-8")
    assert "DRR.depth(" in (SCRIPTS / "script.js").read_text(encoding="utf-8")


def test_page_shows_the_whitened_study_from_its_artifact():
    whitened = _embedded(CHARTS)["whitened"]
    artifact = json.loads(sync_site_evidence.WHITENED.read_text(encoding="utf-8"))
    assert whitened["study_id"] == artifact["study_id"] == "DRR-WR-001"
    memory = artifact["sections"]["memory"]
    assert [row["ar"] for row in whitened["memory"]] == [row["ar"] for row in memory]
    for shown, row in zip(whitened["memory"], memory):
        for method, key in (("lagged_correlation", "lagged"), ("whitened_correlation", "whitened")):
            assert shown[key]["exact_count"] == row["methods"][method]["exact"]["count"]
            assert shown[key]["reverse_count"] == row["methods"][method]["reverse"]["count"]
    outcomes = [h["outcome"] for h in artifact["hypotheses"]]
    assert whitened["supported"] == outcomes.count("supported")
    assert whitened["total"] == len(outcomes)

    page = CHARTS.read_text(encoding="utf-8")
    card = re.search(
        r'<figure class="evidence-card wide" id="whitened-card">(.*?)</figure>', page, re.S
    )
    assert card, "evidence.html lost the whitened study card"
    assert "DRR-WR-001" in card.group(1)
    assert "docs/whitened-rooting.md" in card.group(1)
    assert 'id="whitened-chart"' in card.group(1) and 'id="whitened-table"' in card.group(1)
    script = (SCRIPTS / "evidence.js").read_text(encoding="utf-8")
    assert "#whitened-chart" in script and "evidence.whitened" in script
