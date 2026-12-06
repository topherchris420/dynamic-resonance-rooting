"""Optional real Chromium test; run with Playwright and a local browser binary."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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


def test_local_csv_browser(server):
    sync = pytest.importorskip("playwright.sync_api")
    origin, requests = server
    text = "t,a,b,<img src=x onerror=alert(1)>\n" + "\n".join(
        f"{i/100},{(i*13)%17},{((i-3)*13)%17},{i%7}" for i in range(301)
    ) + "\n"
    raw = text.encode()
    with sync.sync_playwright() as p:
        exe = os.environ.get("DRR_TEST_CHROMIUM") or shutil.which("chromium") or p.chromium.executable_path
        if not Path(exe).exists():
            pytest.skip("No Chromium executable; install Playwright Chromium or set DRR_TEST_CHROMIUM")
        browser = p.chromium.launch(executable_path=exe, headless=True, args=["--no-sandbox"])
        context = browser.new_context(accept_downloads=True, viewport={"width": 1100, "height": 900})
        page = context.new_page()
        errors = []
        network = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        context.on("request", lambda r: network.append((r.method, r.url)))
        page.goto(origin + "/assets/web-demo/csv-lab.html")
        page.locator("#csv-file").set_input_files({"name": "PRIVATE_FILENAME.csv", "mimeType": "text/csv", "buffer": raw})
        sync.expect(page.locator("#status")).to_contain_text("File loaded locally")
        sync.expect(page.locator("#channels input")).to_have_count(4)
        sync.expect(page.locator("#channels img")).to_have_count(0)
        page.locator('#channels input[value="1"]').check()
        page.locator('#channels input[value="2"]').check()
        page.locator('#time-column').select_option("0")
        sync.expect(page.locator('#channels input[value="0"]')).to_be_disabled()
        page.locator("#sampling-rate").fill("100")
        page.locator("#window-size").select_option("128")
        page.locator("#surrogates").fill("49")
        # Loaded worker and assets suffice: computation/export works with network disabled.
        context.set_offline(True)
        before = list(network)
        page.locator("#run").click()
        sync.expect(page.locator("#status")).to_contain_text("Local analysis complete", timeout=15000)
        sync.expect(page.locator("#waveforms canvas")).to_have_count(2)
        sync.expect(page.locator("#diagnostics tr")).to_have_count(2)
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
        # Wrong rate invalidates the prior results and cannot export stale data.
        page.locator("#sampling-rate").fill("99")
        sync.expect(page.locator("#export")).to_be_disabled()
        page.locator("#run").click()
        sync.expect(page.locator("#status")).to_contain_text("uniformly")
        page.locator("#sampling-rate").fill("100")
        # A reset in the same event-loop turn must discard even an outstanding worker result.
        page.evaluate("document.querySelector('#run').click(); document.querySelector('#reset').click()")
        sync.expect(page.locator("#status")).to_have_text("Choose a CSV to begin.")
        sync.expect(page.locator("#results")).to_be_hidden()
        sync.expect(page.locator("#channels input")).to_have_count(0)
        sync.expect(page.locator("#export")).to_be_disabled()
        assert page.evaluate("localStorage.length === 0 && sessionStorage.length === 0")
        context.set_offline(False)
        # Page CSP blocks fetch, rather than merely relying on the application not calling it.
        assert page.evaluate("fetch('/csv-data-probe').then(()=>false,()=>true)")
        assert "/csv-data-probe" not in requests
        allowed = {"/assets/web-demo/" + x for x in ["csv-lab.html", "csv-lab.css", "csv-lab.js", "csv-worker.js", "csv-analysis.js", "drr-engine.js"]} | {"/favicon.ico"}
        assert set(requests) <= allowed
        assert all(method == "GET" and url.startswith(origin) and "PRIVATE_FILENAME" not in url for method, url in network)
        assert not errors
        browser.close()
