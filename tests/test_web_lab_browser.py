"""The opening experiment, the live lab and the calibration charts in a real browser.

Real Chromium against the real page and engine; required in the browser CI job.
"""

from __future__ import annotations

import functools
import importlib
import json
import os
import shutil
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
MEMORY_PRESET = {"coupling": 0.5, "lag": 2, "rhythm": 0, "noise": 0.3}


def missing_browser_requirement(reason):
    if os.environ.get("DRR_REQUIRE_BROWSER_TESTS") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def playwright():
    try:
        return importlib.import_module("playwright.sync_api")
    except ImportError:
        missing_browser_requirement("Install Playwright to run the real browser integration tests")


@pytest.fixture(scope="module")
def browser(playwright):
    with playwright.sync_playwright() as p:
        bundled = p.chromium.executable_path
        exe = os.environ.get("DRR_TEST_CHROMIUM") or (
            bundled if Path(bundled).exists() else shutil.which("chromium")
        )
        if not exe or not Path(exe).exists():
            missing_browser_requirement(
                "Install Playwright Chromium or set DRR_TEST_CHROMIUM to a working executable"
            )
        instance = p.chromium.launch(executable_path=exe, headless=True)
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def origin():
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(ROOT)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def _query(page):
    return parse_qs(urlsplit(page.url).query)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
@pytest.mark.parametrize("width", [1280, 390], ids=["desktop", "mobile"])
def test_lab_compares_both_statistics_and_exports_them(
    origin, browser, playwright, width, tmp_path
):
    expect = playwright.expect
    context = browser.new_context(viewport={"width": width, "height": 900}, accept_downloads=True)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(f"{origin}/index.html?rhythm=0&statistic=whitened#lab")
        page.wait_for_function(
            "Number(document.querySelector('#tally-runs').textContent) >= 2", timeout=30_000
        )

        expect(page.locator('[data-preset="memory"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator('[data-statistic="whitened"]')).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(page.locator('[data-statistic="lagged"]')).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#edge-graph")).to_have_attribute("data-shown", "whitened")
        for finding in ("#verdict-found", "#verdict-found-whitened"):
            assert page.locator(finding).inner_text().strip() not in ("", "—"), finding
        for cell in ("hit", "miss", "false"):
            assert page.locator(f"#tally-whitened-{cell}").inner_text().strip().isdigit(), cell
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

        with page.expect_download() as info:
            page.locator("#save-window").click()
        path = tmp_path / "window.json"
        info.value.save_as(path)
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["parameters"] == MEMORY_PRESET
        analysis = record["analysis"]
        whitened = analysis["whitened"]
        assert whitened["rooting_options"] == {
            **analysis["rooting_options"],
            "method": "whitened_correlation",
        }
        assert len(whitened["whitening"]["orders"]) == 3
        assert {"candidate_edges", "significant_edges", "verdict"} <= set(whitened)
        replayed = subprocess.run(
            [NODE, str(ROOT / "scripts/replay_browser_window.cjs"), str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert replayed.returncode == 0, replayed.stderr
        result = json.loads(replayed.stdout)
        assert result["reproduced"] is True and result["differences"] == []

        # The toggle redraws the graph from the same window and records itself in the link.
        runs = page.locator("#tally-runs").inner_text()
        page.locator('[data-statistic="lagged"]').click()
        expect(page.locator('[data-statistic="lagged"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#edge-graph")).to_have_attribute("data-shown", "lagged")
        assert "statistic" not in _query(page)
        page.locator('[data-statistic="whitened"]').click()
        expect(page.locator("#edge-graph")).to_have_attribute("data-shown", "whitened")
        assert _query(page)["statistic"] == ["whitened"]
        assert _query(page)["rhythm"] == ["0"]
        assert int(page.locator("#tally-runs").inner_text()) >= int(runs)
        assert errors == []
    finally:
        context.close()


@pytest.mark.parametrize("width", [1280, 390], ids=["desktop", "mobile"])
def test_whitened_card_quotes_the_study(browser, origin, width):
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{origin}/evidence.html")
    page.wait_for_function("document.querySelectorAll('#whitened-table tr').length > 1")
    study = json.loads(page.locator("#evidence-data").text_content())["whitened"]

    # The table holds a header, one heading per panel, and one line per condition.
    rows = page.locator("#whitened-table tr")
    assert rows.count() == 3 + len(study["memory"]) + len(study["power"])
    assert page.locator("#whitened-chart [data-tip]").count() == len(study["memory"]) + len(
        study["power"]
    )
    verdict = page.locator("#whitened-verdict").text_content()
    assert verdict.startswith(f"{study['supported']} of {study['total']} hypotheses")
    for hypothesis in study["hypotheses"]:
        assert (f"Not supported: {hypothesis['id']}." in verdict) == (
            hypothesis["outcome"] != "supported"
        )

    # Hovering a mark names its numbers.
    page.locator("#whitened-chart [data-tip]").first.hover()
    assert page.locator("#chart-tooltip").is_visible()
    assert (
        page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        <= 0
    )
    assert errors == []
    page.close()


@pytest.mark.parametrize("width", [1280, 390], ids=["desktop", "mobile"])
def test_preset_notes_quote_the_study(browser, origin, width):
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{origin}/index.html#lab")
    page.wait_for_function("document.querySelector('#verdict-status').dataset.state !== 'idle'")
    study = json.loads(page.locator("#evidence-data").text_content())["whitened"]
    trials = study["lab_trials"]
    for row in study["lab"]:
        page.locator(f'[data-preset="{row["id"]}"]').click()
        note = page.locator("#verdict-note").text_content()
        lagged, whitened = row["lagged"], row["whitened"]
        if "exact_count" in lagged:
            expected = (
                f"lagged correlation recovered the link in {lagged['exact_count']} and raised "
                f"{lagged['false_alarm_count']} false alarms; whitened correlation recovered it "
                f"in {whitened['exact_count']} and raised {whitened['false_alarm_count']}."
            )
        else:
            expected = (
                f"lagged correlation raised {lagged['false_alarm_count']} false alarms and "
                f"whitened correlation {whitened['false_alarm_count']}."
            )
        assert f"Over {trials} windows of this preset in {study['study_id']}, {expected}" in note

    # Off-preset settings were never measured, so the note quotes nothing.
    page.locator("#coupling").fill("0.4")
    assert study["study_id"] not in page.locator("#verdict-note").text_content()
    assert (
        page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        <= 0
    )
    assert errors == []
    page.close()


@pytest.mark.parametrize("width", [1280, 390], ids=["desktop", "mobile"])
def test_opening_experiment_answers_and_moves_on(browser, playwright, origin, width):
    expect = playwright.expect
    context = browser.new_context(viewport={"width": width, "height": 844}, reduced_motion="reduce")
    page = context.new_page()
    errors, outside = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: r.url.startswith(origin) or outside.append(r.url))
    try:
        page.goto(f"{origin}/index.html")
        question, answer = page.locator("#first-move-question"), page.locator("#first-move-answer")
        expect(answer).to_be_hidden()
        page.get_by_role("button", name="A moves first").click()
        headline = page.locator("#first-move-headline")
        expect(headline).to_have_text("B moves first. A follows 100 ms later.")
        expect(headline).to_be_focused()
        expect(page.locator("#first-move-guess")).to_have_text("You said A moves first.")
        expect(page.locator("#first-move-truth")).to_contain_text("so DRR is right.")
        expect(page.locator("#first-move-canvas")).to_have_attribute(
            "aria-label", "Signals A and B. B moves first. A follows 100 ms later."
        )
        expect(question).to_be_hidden()
        page.get_by_role("button", name="Try another pair").click()
        expect(question).to_be_visible()
        expect(page.get_by_role("button", name="A moves first")).to_be_focused()
        page.get_by_role("button", name="A moves first").click()
        expect(page.locator("#first-move-score")).to_have_text("You: 1 of 2. DRR: 2 of 2.")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert errors == [] and outside == []
    finally:
        context.close()


@pytest.mark.parametrize(
    "path", ["index.html", "evidence.html", "two-signals.html", "assets/web-demo/csv-lab.html"]
)
def test_phone_menu_opens_and_closes(browser, playwright, origin, path):
    expect = playwright.expect
    page = browser.new_page(viewport={"width": 390, "height": 844})
    try:
        page.goto(f"{origin}/{path}")
        nav = page.locator("#site-nav")
        expect(nav).to_be_hidden()
        page.get_by_role("button", name="Menu").click()
        expect(nav.get_by_role("link")).to_have_count(5)
        expect(nav).to_be_visible()
        page.keyboard.press("Escape")
        expect(nav).to_be_hidden()
        page.get_by_role("button", name="Menu").click()
        nav.get_by_role("link", name="Live lab").click()
        page.wait_for_url("**/*#lab")
        expect(nav).to_be_hidden()
        expect(page.locator("#lab")).to_be_in_viewport()
        page.set_viewport_size({"width": 1280, "height": 800})
        expect(nav).to_be_visible()
        expect(page.get_by_role("button", name="Menu")).to_be_hidden()
    finally:
        page.close()
