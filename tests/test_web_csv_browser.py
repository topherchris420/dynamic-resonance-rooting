"""Real Chromium integration checks; required in the dedicated browser CI job."""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import random
import shutil
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = "/assets/web-demo/csv-lab.html"
WORKER_PATH = "/assets/web-demo/csv-worker.js"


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
        # Prefer Playwright's matching browser over an unrelated system installation.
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
def server():
    requests = []
    headers = {
        entry["source"]: entry["headers"]
        for entry in json.loads((ROOT / "vercel.json").read_text())["headers"]
    }

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def do_POST(self):
            requests.append("POST " + self.path)
            self.send_error(405)

        def end_headers(self):
            for header in headers.get(self.path.split("?", 1)[0], []):
                self.send_header(header["key"], header["value"])
            super().end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(ROOT)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def csv_bytes(header="t,a,b,<img src=x onerror=alert(1)>"):
    text = (
        header
        + "\n"
        + "\n".join(f"{i / 100},{(i * 13) % 17},{((i - 3) * 13) % 17},{i % 7}" for i in range(301))
        + "\n"
    )
    return text.encode()


def select_signals(page):
    """Compare a and b only. The page has already found the clock, the rate and all three."""
    page.locator("#expert").evaluate("details => { details.open = true; }")
    page.locator('#channels input[value="3"]').uncheck()
    page.locator("#window-size").select_option("128")


def upload_csv(page, raw, name="PRIVATE_FILENAME.csv"):
    with page.expect_worker() as event:
        page.locator("#csv-file").set_input_files(
            {"name": name, "mimeType": "text/csv", "buffer": raw}
        )
    return event.value


@pytest.mark.parametrize("width", [1100, 390], ids=["desktop", "mobile"])
def test_local_csv_browser(server, browser, playwright, width):
    origin, requests = server
    raw = csv_bytes()
    context = browser.new_context(accept_downloads=True, viewport={"width": width, "height": 900})
    try:
        page = context.new_page()
        errors = []
        network = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        context.on("request", lambda r: network.append((r.method, r.url)))
        response = page.goto(origin + CSV_PATH)
        assert "connect-src 'none'" in response.headers["content-security-policy"]
        worker = upload_csv(page, raw)
        playwright.expect(page.locator("#status")).to_contain_text("File loaded locally")
        playwright.expect(page.locator("#channels input")).to_have_count(4)
        playwright.expect(page.locator("#channels img")).to_have_count(0)
        assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")
        playwright.expect(page.locator("#channels input:checked")).to_have_count(3)
        playwright.expect(page.locator("#time-column")).to_have_value("0")
        playwright.expect(page.locator("#sampling-rate")).to_have_value("100")
        playwright.expect(page.locator("#surrogates")).to_have_value("99")
        select_signals(page)
        playwright.expect(page.locator('#channels input[value="0"]')).to_be_disabled()
        page.locator("#surrogates").fill("49")
        # A worker has its own policy. Check it while the network is still available.
        assert worker.evaluate("fetch('/csv-worker-data-probe').then(()=>false,()=>true)")
        assert "/csv-worker-data-probe" not in requests
        # Loaded worker and assets suffice: computation/export works offline.
        context.set_offline(True)
        before = list(network)
        page.locator("#run").click()
        playwright.expect(page.locator("#status")).to_contain_text(
            "Local analysis complete", timeout=15000
        )
        playwright.expect(page.locator("#waveforms canvas")).to_have_count(2)
        playwright.expect(page.locator("#diagnostics tr")).to_have_count(2)
        assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")
        artifact_dir = os.environ.get("DRR_BROWSER_ARTIFACTS")
        if artifact_dir:
            screenshots = Path(artifact_dir)
            screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshots / f"csv-results-{width}px.png"), full_page=True)
        with page.expect_download() as event:
            page.locator("#export").click()
        first = Path(event.value.path()).read_bytes()
        result = json.loads(first)
        assert result["provenance"]["input_sha256"] == hashlib.sha256(raw).hexdigest()
        assert result["provenance"]["analyzed_rows"] == 301
        assert result["rooting"]["matrix_columns"] == ["a", "b"]
        assert result["rooting"]["minimum_attainable_p_value"] == 0.02
        assert b"PRIVATE_FILENAME" not in first
        assert "plots" not in result
        assert result["rooting"]["effective_lag"][0][1] == 3
        with page.expect_download() as event:
            page.locator("#export").click()
        assert Path(event.value.path()).read_bytes() == first
        assert network == before
        # Changing settings invalidates the export before another analysis can run.
        page.locator("#sampling-rate").fill("99")
        playwright.expect(page.locator("#export")).to_be_disabled()
        page.locator("#run").click()
        playwright.expect(page.locator("#status")).to_contain_text("uniformly")
        page.locator("#sampling-rate").fill("100")
        # Same-turn cancellation must discard even an outstanding worker result.
        with worker.expect_event("close"):
            page.evaluate(
                "document.querySelector('#run').click(); document.querySelector('#reset').click()"
            )
        playwright.expect(page.locator("#status")).to_have_text("Choose a CSV to begin.")
        playwright.expect(page.locator("#results")).to_be_hidden()
        playwright.expect(page.locator("#channels input")).to_have_count(0)
        playwright.expect(page.locator("#export")).to_be_disabled()
        assert page.evaluate("localStorage.length === 0 && sessionStorage.length === 0")
        assert page.evaluate("indexedDB.databases().then(databases => databases.length)") == 0
        assert page.evaluate("caches.keys().then(keys => keys.length)") == 0
        context.set_offline(False)
        # Check enforcement, not just absence of network calls in the current code.
        assert page.evaluate("fetch('/csv-data-probe').then(()=>false,()=>true)")
        assert "/csv-data-probe" not in requests
        allowed = {
            "/assets/web-demo/" + x
            for x in [
                "csv-lab.html",
                "csv-lab.css",
                "csv-lab.js",
                "csv-worker.js",
                "csv-analysis.js",
                "drr-engine.js",
                "theme.css",
            ]
        } | {
            "/favicon.ico",
            "/assets/fonts/syne-latin-wght-normal.woff2",
            "/assets/fonts/manrope-latin-wght-normal.woff2",
            "/assets/fonts/dm-mono-latin-400-normal.woff2",
        }
        assert set(requests) <= allowed
        assert all(
            method == "GET" and url.startswith(origin) and "PRIVATE_FILENAME" not in url
            for method, url in network
        )
        assert not errors
    finally:
        context.close()


def test_guided_first_experiment(server, browser, playwright):
    origin, requests = server
    context = browser.new_context(accept_downloads=True, viewport={"width": 390, "height": 844})
    try:
        page = context.new_page()
        page.goto(origin + CSV_PATH + "#first-experiment")
        expect = playwright.expect
        run = page.get_by_role("button", name="Run local analysis")
        load = page.get_by_role("button", name="Load example CSV")
        load.click()
        expect(run).to_be_focused()
        expect(page.locator("#channels input:checked")).to_have_count(3)
        expect(page.get_by_label("time_seconds", exact=True)).to_be_disabled()
        expect(page.locator("#sampling-rate")).to_have_value("100")
        context.set_offline(True)
        before = list(requests)
        run.press("Enter")
        expect(page.locator("#results-title")).to_be_focused()
        expect(page.locator("#guide-observed")).to_contain_text("3 samples (30 ms)")
        expect(page.locator("#guide-observed")).to_contain_text("passed")
        expect(page.locator("#guide-control")).to_contain_text("No edge involving control passed")
        title = page.locator("#results-title")
        expect(title).to_have_text("drive moves first. echo follows 3 samples later (30 ms).")
        expect(title.locator(".leader")).to_have_text("drive")
        expect(page.locator("#answer")).to_contain_text("None of those copies")
        assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")

        def export_record():
            with page.expect_download() as event:
                page.get_by_role("button", name="Export analysis JSON").click()
            return json.loads(Path(event.value.path()).read_bytes())

        baseline = export_record()
        assert baseline["synthetic_example"]["planted_lag_samples"] == 3
        (edge,) = baseline["rooting"]["significant_edges"]
        assert (edge["source"], edge["target"], edge["lag"]) == ("drive", "echo", 3)
        assert baseline["provenance"]["sampling_regularity"] == "validated"
        assert baseline["provenance"]["parameters"]["n_surrogates"] == 99
        page.get_by_role("button", name="Test a one-sample limit").click()
        expect(page.locator("#guide-range")).to_be_visible()
        constrained = export_record()
        assert constrained["provenance"]["parameters"]["max_lag"] == 1
        assert constrained["provenance"]["input_sha256"] == baseline["provenance"]["input_sha256"]
        assert constrained["run_id"] != baseline["run_id"]
        assert all(e["lag"] == 1 for e in constrained["rooting"]["candidate_edges"])
        page.locator("#expert summary").click()
        page.locator("#surrogates").fill("0")
        expect(page.locator("#guide-results")).to_be_hidden()
        run.click()
        expect(page.locator("#guide-control")).to_contain_text("screen is off")
        assert requests == before

        context.set_offline(False)
        page.locator("#reset").click()
        expect(load).to_be_enabled()
        load.click()
        expect(run).to_be_focused()
        run.click()
        expect(page.locator("#guide-results")).to_be_visible()
        assert export_record() == baseline
        # Even a private CSV with identical headers must be read afresh, not as the example.
        upload_csv(page, csv_bytes("sample_id,drive,echo,control"))
        expect(page.locator("#status")).to_contain_text("File loaded locally")
        expect(page.locator("#file-summary")).not_to_contain_text("Example")
        expect(page.locator("#channels input:checked")).to_have_count(3)
        expect(page.locator("#sampling-rate")).to_have_value("")
        expect(page.locator("#sampling-rate")).to_be_focused()
        expect(page.locator("#surrogates")).to_have_value("99")
        expect(page.locator("#guide-prompt")).to_be_hidden()
        expect(page.locator("#export")).to_be_disabled()
        run.click()
        expect(page.locator("#status")).to_contain_text("Enter the sampling rate")
        page.locator("#sampling-rate").fill("100")
        select_signals(page)
        run.click()
        expect(page.locator("#results")).to_be_visible()
        expect(page.locator("#guide-results")).to_be_hidden()
        assert "synthetic_example" not in export_record()
    finally:
        context.close()


def test_file_replacement_and_worker_timeout(server, browser, playwright):
    origin, _ = server
    context = browser.new_context()
    try:
        page = context.new_page()
        page.goto(origin + CSV_PATH)
        upload_csv(page, csv_bytes())
        playwright.expect(page.locator("#status")).to_contain_text("File loaded locally")
        select_signals(page)
        page.locator("#run").click()
        playwright.expect(page.locator("#status")).to_contain_text("Local analysis complete")
        playwright.expect(page.locator("#export")).to_be_enabled()

        def stall_analysis(route):
            # Keep the real parser and worker imports, but simulate an unresponsive run.
            response = route.fetch()
            body = response.text() + """
const originalHandler = self.onmessage;
self.onmessage = event => {
  if (event.data.type !== 'run') return originalHandler(event);
};
"""
            route.fulfill(response=response, body=body)

        page.route(origin + WORKER_PATH, stall_analysis)
        page.clock.install()
        replacement = upload_csv(
            page, csv_bytes("time,new_source,new_target,unused"), name="replacement.csv"
        )
        playwright.expect(page.locator("#status")).to_contain_text("File loaded locally")
        playwright.expect(page.locator("#channels")).to_contain_text("new_source")
        playwright.expect(page.locator("#channels input:checked")).to_have_count(3)
        playwright.expect(page.locator("#results")).to_be_hidden()
        playwright.expect(page.locator("#export")).to_be_disabled()
        select_signals(page)
        page.locator("#run").click()
        playwright.expect(page.locator("#status")).to_contain_text("Computing in a local worker")
        with replacement.expect_event("close"):
            page.clock.fast_forward(30001)
        playwright.expect(page.locator("#status")).to_contain_text("30-second limit")
        playwright.expect(page.locator("#csv-file")).to_be_enabled()
        playwright.expect(page.locator("#configuration")).to_have_attribute("disabled", "")
        playwright.expect(page.locator("#sampling-rate")).to_be_disabled()
        playwright.expect(page.locator("#run")).to_be_disabled()
        playwright.expect(page.locator("#channels input")).to_have_count(0)
        playwright.expect(page.locator("#export")).to_be_disabled()
        playwright.expect(page.locator("#results")).to_be_hidden()
        assert not page.workers
    finally:
        context.close()


def test_synthetic_lab_still_exports_a_replayable_window(server, browser, playwright, tmp_path):
    node = shutil.which("node")
    if not node:
        missing_browser_requirement("Node.js is required to replay the synthetic browser export")
    origin, _ = server
    context = browser.new_context(accept_downloads=True, reduced_motion="reduce")
    try:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # The existing shared-URL startup regression must stay fixed.
        page.goto(origin + "/index.html?coupling=0#lab")
        playwright.expect(page.locator("#engine-status")).to_contain_text("Engine live")
        playwright.expect(page.locator("#verdict-truth")).to_contain_text("No link")
        playwright.expect(page.locator("#verdict-status")).not_to_have_attribute(
            "data-state", "idle"
        )
        playwright.expect(page.locator("#save-window")).to_be_enabled()
        page.locator("#new-window").click()
        playwright.expect(page.locator("#tally-runs")).to_have_text("2")
        with page.expect_download() as event:
            page.locator("#save-window").click()
        saved = tmp_path / "synthetic-window.json"
        event.value.save_as(saved)
        record = json.loads(saved.read_text())
        assert record["schema"] == "drr-browser-window-v1"
        assert record["parameters"]["coupling"] == 0
        assert record["ground_truth"] is None
        assert record["window_index"] == 2
        replay = subprocess.run(
            [node, "scripts/replay_browser_window.cjs", str(saved)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        assert json.loads(replay.stdout)["reproduced"] is True
        assert not errors
        page.get_by_role("link", name="Analyze your own CSV locally").click()
        playwright.expect(page.locator("#csv-file")).to_be_enabled()
        playwright.expect(page.locator("#status")).to_have_text("Choose a CSV to begin.")
    finally:
        context.close()


@pytest.mark.parametrize("width", [1100, 390], ids=["desktop", "mobile"])
def test_direction_reversal_offline(server, browser, playwright, width):
    origin, requests = server
    context = browser.new_context(accept_downloads=True, viewport={"width": width, "height": 880})
    try:
        page = context.new_page()
        expect = playwright.expect
        errors, network = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        context.on("request", lambda request: network.append(request.url))
        page.goto(origin + CSV_PATH)
        page.click("#load-reversal")
        expect(page.locator("#status")).to_contain_text("Direction reversal ready")
        expect(page.locator("#timeline-enabled")).to_be_checked()
        expect(page.locator("#budget")).to_contain_text("303,104")
        before = list(requests), list(network)
        context.set_offline(True)
        page.click("#run")
        detail = page.locator("#window-detail")
        expect(detail).to_contain_text("A leads B by 2 samples (20 ms)")
        expect(page.locator("#timeline")).to_contain_text("No window-level significance")
        expect(page.locator("#guide-results")).to_be_hidden()
        assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")

        def export_bytes():
            with page.expect_download() as event:
                page.click("#export")
            return Path(event.value.path()).read_bytes()

        first = export_bytes()
        report = json.loads(first)
        assert report["synthetic_example"]["switch_sample"] == 512
        assert report["provenance"]["work_estimate"] == 303104
        assert not report["timeline"]["inference_available"]
        assert len(report["timeline"]["windows"]) == 29
        assert "plots" not in report and "raw_samples" not in report
        page.click("#timeline-plot")
        expect(detail).to_contain_text("Window 15 of 29")
        page.click("#previous-window")
        expect(detail).to_contain_text("Window 14 of 29")
        page.click("#next-window")
        page.locator("#window-index").press("End")
        expect(detail).to_contain_text("B leads A by 3 samples (30 ms)")
        expect(page.locator("#next-window")).to_be_disabled()
        assert export_bytes() == first
        page.click("#run")
        expect(detail).to_contain_text("Window 1 of 29")
        assert export_bytes() == first
        page.fill("#timeline-step", "1")
        expect(page.locator("#export")).to_be_disabled()
        expect(page.locator("#timeline")).to_be_hidden()
        page.click("#run")
        expect(page.locator("#status")).to_contain_text("512 windows")
        page.fill("#timeline-step", "64")
        page.click("#run")
        expect(detail).to_contain_text("Window 1 of 15")
        assert json.loads(export_bytes())["run_id"] != report["run_id"]
        page.click("#reset")
        expect(detail).to_be_empty()
        expect(page.locator("#timeline-step")).to_be_disabled()
        assert before == (requests, network)
        assert page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert page.evaluate("indexedDB.databases().then(x=>x.length)") == 0
        assert page.evaluate("caches.keys().then(x=>x.length)") == 0
        assert not errors
    finally:
        context.close()


def test_timeline_on_local_file_and_replacement(server, browser, playwright):
    origin, requests = server
    context = browser.new_context(accept_downloads=True)
    try:
        page = context.new_page()
        expect = playwright.expect
        page.goto(origin + CSV_PATH)
        page.click("#load-reversal")
        expect(page.locator("#timeline-enabled")).to_be_checked()
        raw = csv_bytes()
        upload_csv(page, raw)
        expect(page.locator("#timeline-enabled")).not_to_be_checked()
        select_signals(page)
        page.locator('#channels input[value="3"]').check()
        page.check("#timeline-enabled")
        page.fill("#timeline-step", "64")
        page.select_option("#difference", "true")
        page.fill("#surrogates", "19")
        before = list(requests)
        context.set_offline(True)
        page.click("#run")
        expect(page.locator("#window-detail")).to_contain_text("samples 1–128")
        expect(page.locator("#timeline-summary")).to_contain_text("44 trailing samples")
        expect(page.locator("#timeline-legend")).to_contain_text("<img")
        expect(page.locator("#timeline img")).to_have_count(0)
        expect(page.locator("#reversal-note")).to_be_hidden()
        with page.expect_download() as event:
            page.click("#export")
        artifact = Path(event.value.path()).read_bytes()
        result = json.loads(artifact)
        assert result["provenance"]["input_sha256"] == hashlib.sha256(raw).hexdigest()
        assert "synthetic_example" not in result and b"PRIVATE_FILENAME" not in artifact
        assert (
            result["rooting"]["inference_available"]
            and not result["timeline"]["inference_available"]
        )
        page.uncheck("#timeline-enabled")
        expect(page.locator("#export")).to_be_disabled()
        page.click("#run")
        expect(page.locator("#export")).to_be_enabled()
        expect(page.locator("#timeline")).to_be_hidden()
        assert requests == before
    finally:
        context.close()


def delayed_csv(header, lag=9, step=0.01, rows=600):
    """b repeats a after ``lag`` samples."""
    rng = random.Random(7)
    source = [rng.gauss(0, 1) for _ in range(rows + lag)]
    lines = [header]
    for i in range(rows):
        echo = 0.8 * source[i] + 0.2 * rng.gauss(0, 1)
        lines.append(f"{i * step:.6g},{source[i + lag]:.6f},{echo:.6f},site-1")
    return "\n".join(lines) + "\n"


def drop_file(page, text, name="recording.csv", count=1):
    transfer = page.evaluate_handle(
        """([text, name, count]) => {
          const transfer = new DataTransfer();
          for (let i = 0; i < count; i += 1)
            transfer.items.add(new File([text], i + name, { type: 'text/csv' }));
          return transfer;
        }""",
        [text, name, count],
    )
    # Anywhere on the page will do, not only the outlined area.
    page.dispatch_event("footer", "dragover", {"dataTransfer": transfer})
    page.dispatch_event("footer", "drop", {"dataTransfer": transfer})


def test_a_dropped_file_needs_only_one_click_and_can_search_further(server, browser, playwright):
    origin, _ = server
    expect = playwright.expect
    context = browser.new_context(viewport={"width": 390, "height": 844})
    try:
        page = context.new_page()
        page.goto(origin + CSV_PATH)
        text = delayed_csv("time_s,pump,valve,site")
        drop_file(page, text, count=2)
        expect(page.locator("#status")).to_have_text("Drop one CSV file at a time.")
        drop_file(page, text)
        expect(page.locator("#read-note")).to_contain_text("Found 2 signals.")
        expect(page.locator("#read-note")).to_contain_text("site (not a finite number at line 2)")
        expect(page.locator("#rate-note")).to_have_text("Read from time_s.")
        expect(page.locator("#lag-note")).to_contain_text("4 samples at this rate is 40 ms")
        expect(page.locator("#expert")).not_to_have_attribute("open", "")
        expect(page.locator("#run")).to_be_focused()
        page.keyboard.press("Enter")
        title = page.locator("#results-title")
        expect(title).to_have_text("DRR found no clear lead.")
        expect(title).to_be_focused()
        page.get_by_role("button", name="Check delays up to 16 samples (160 ms)").click()
        expect(title).to_have_text("pump moves first. valve follows 9 samples later (90 ms).")
        expect(page.locator("#max-lag")).to_have_value("16")
        expect(page.locator("#longer-lag")).to_be_hidden()
        assert page.url == origin + CSV_PATH
        assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")
    finally:
        context.close()


def test_an_unlabelled_clock_is_never_guessed(server, browser, playwright):
    origin, _ = server
    expect = playwright.expect
    context = browser.new_context()
    try:
        page = context.new_page()
        page.goto(origin + CSV_PATH)
        # The heading says milliseconds, so reading it as seconds would be 1000 times out.
        upload_csv(page, delayed_csv("time_ms,pump,valve,site", step=10).encode())
        expect(page.locator("#rate-note")).to_contain_text("Enter the rate here.")
        expect(page.locator("#sampling-rate")).to_have_value("")
        expect(page.locator("#sampling-rate")).to_be_focused()
        expect(page.locator("#results")).to_be_hidden()
        # One signal is not enough, and the page says so before anything runs.
        upload_csv(
            page, b"time_s,pump\n" + b"".join(b"%d,%d\n" % (i, i * 7 % 5) for i in range(64))
        )
        expect(page.locator("#read-note")).to_contain_text("found only pump")
        expect(page.locator("#status")).to_contain_text("Tick at least two signals")
    finally:
        context.close()


def test_copies_follow_the_settings_until_someone_chooses_them(server, browser, playwright):
    origin, _ = server
    expect = playwright.expect
    context = browser.new_context()
    try:
        page = context.new_page()
        page.goto(origin + CSV_PATH)
        upload_csv(page, delayed_csv("time_s,pump,valve,site", rows=8000).encode())
        copies = page.locator("#surrogates")
        expect(copies).to_have_value("99")
        page.fill("#max-lag", "20")
        expect(copies).to_have_value("38")
        page.locator("#expert summary").click()
        copies.fill("25")
        page.fill("#max-lag", "4")
        expect(copies).to_have_value("25")
    finally:
        context.close()
