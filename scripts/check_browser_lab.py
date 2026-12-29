"""Exercise the real DRR lab in a Playwright browser, then replay its downloads.

Run from the repository root with Node and Playwright installed:
    python scripts/check_browser_lab.py
    DRR_BROWSER=firefox python scripts/check_browser_lab.py
    DRR_BROWSER=webkit DRR_BASE_URL=https://dynamic-resonance-rooting.vercel.app/ python scripts/check_browser_lab.py
No simulated DOM, injected engine, or fabricated export records.
"""

import functools
import http.server
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {"coupling": 0.5, "lag": 2, "rhythm": 1.0, "noise": 0.3}
PRESETS = {
    "default": DEFAULTS,
    "weak": {**DEFAULTS, "coupling": 0.15},
    "none": {**DEFAULTS, "coupling": 0},
    "rhythm": {**DEFAULTS, "rhythm": 3, "noise": 0.05},
    "noisy": {**DEFAULTS, "noise": 1.2},
}


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class BrowserLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which("node")
        if not cls.node:
            raise RuntimeError("Node is required for numerical replay")
        cls.base = os.environ.get("DRR_BASE_URL")
        if not cls.base:
            handler = functools.partial(QuietHandler, directory=str(ROOT))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cls.addClassCleanup(server.server_close)
            cls.addClassCleanup(thread.join, 5)
            cls.addClassCleanup(server.shutdown)
            cls.base = "http://127.0.0.1:{}/".format(server.server_port)
        cls.base = cls.base.rstrip("/") + "/"
        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        browser_name = os.environ.get("DRR_BROWSER", "chromium")
        if browser_name not in {"chromium", "firefox", "webkit"}:
            raise ValueError("DRR_BROWSER must be chromium, firefox, or webkit")
        cls.browser = getattr(cls.pw, browser_name).launch()
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        # The app intentionally starts paused for reduced-motion users. This
        # freezes the first complete window without mocking clocks or the engine.
        self.context = self.browser.new_context(
            reduced_motion="reduce", accept_downloads=True, viewport={"width": 1280, "height": 900}
        )
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        self.page.set_default_timeout(15000)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        # Fonts are presentation-only; don't depend on an external font service.
        self.context.route("https://fonts.googleapis.com/**", lambda route: route.abort())
        self.context.route("https://fonts.gstatic.com/**", lambda route: route.abort())

    def tearDown(self):
        self.assertEqual(self.errors, [], "Uncaught browser JavaScript errors")

    def ready(self):
        expect(self.page.locator("#engine-status")).to_have_text(re.compile(r"Engine live"))
        expect(self.page.locator("#save-window")).to_be_enabled()
        expect(self.page.locator("#motion-button")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#next-analysis")).to_have_text("stream paused")
        expect(self.page.locator("#tally-runs")).to_have_text("1")
        self.assertEqual(self.errors, [])

    def open_lab(self, query=""):
        response = self.page.goto(self.base + query + "#lab", wait_until="domcontentloaded")
        self.assertIsNotNone(response)
        self.assertTrue(response.ok, str(response.status))
        self.ready()
        # Ensure the page really rendered, not merely that the export button was
        # enabled before a subsequent startup exception.
        expect(self.page.locator("#edge-graph > *").first).to_be_attached()
        self.assertEqual(urlsplit(self.page.url).fragment, "lab")

    def check_controls(self, expected, preset=None):
        for name, value in expected.items():
            actual = float(self.page.locator("#" + name).input_value())
            self.assertAlmostEqual(actual, value, places=9, msg=name)
            if name == "lag":
                label = "{} sample{}".format(value, "" if value == 1 else "s")
            else:
                label = format(value, ".1f" if name == "rhythm" else ".2f")
            expect(self.page.locator("#" + name + "-out")).to_have_text(label)
        for name in PRESETS:
            expect(self.page.locator('[data-preset="{}"]'.format(name))).to_have_attribute(
                "aria-pressed", str(name == preset).lower()
            )
        truth = self.page.locator("#verdict-truth")
        if expected["coupling"] == 0:
            expect(truth).to_contain_text("No link")
            expect(self.page.locator("#verdict-note")).to_contain_text("Every edge reported")
            evidence = json.loads(self.page.locator("#evidence-data").text_content())
            measured = evidence["calibration"]["size"][0]["circular_shift"] * 100
            # The label uses ECMAScript toFixed, not Python's ties-to-even
            # formatting. Derive it from independent embedded evidence.
            caption_percent = self.page.evaluate("(value) => value.toFixed(1)", measured)
            expect(self.page.locator("#verdict-note")).to_contain_text(
                "calibration study measured {}%".format(caption_percent)
            )
        else:
            expect(truth).to_contain_text("dim_0")
            expect(truth).to_contain_text("lag {}".format(expected["lag"]))
            if expected["coupling"] <= 0.2:
                expect(self.page.locator("#verdict-note")).to_contain_text("The link is weak")

    def check_url(self, expected):
        query = parse_qs(urlsplit(self.page.url).query)
        nondefaults = {k: v for k, v in expected.items() if v != DEFAULTS[k]}
        self.assertEqual(set(query), set(nondefaults))
        for name, value in nondefaults.items():
            self.assertEqual(len(query[name]), 1)
            self.assertAlmostEqual(float(query[name][0]), value, places=9)
        self.assertEqual(urlsplit(self.page.url).fragment, "lab")

    def download(self, expected, index=None, tamper=False):
        with self.page.expect_download() as info:
            self.page.locator("#save-window").click()
        download = info.value
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "window.json"
            download.save_as(path)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["schema"], "drr-browser-window-v1")
            self.assertIn("not a benchmark or evidence of causation", record["scope"])
            self.assertEqual(record["parameters"], expected)
            actual_index = record["window_index"]
            if index is not None:
                self.assertEqual(actual_index, index)
            self.assertEqual(download.suggested_filename, "drr-window-{}.json".format(actual_index))
            expect(self.page.locator("#save-window-status")).to_have_text(
                "Saved analyzed window {}.".format(actual_index)
            )
            self.assertEqual(record["sampling_rate_hz"], 100)
            self.assertEqual(record["depth_window"], 256)
            self.assertEqual(record["welch_segment"], 256)
            truth = (
                None
                if expected["coupling"] == 0
                else {"source": 0, "target": 1, "lag": expected["lag"]}
            )
            self.assertEqual(record["ground_truth"], truth)
            self.assertEqual([c["name"] for c in record["channels"]], ["dim_0", "dim_1", "dim_2"])
            for channel in record["channels"]:
                self.assertEqual(len(channel["samples"]), 512)
                self.assertTrue(all(math.isfinite(x) for x in channel["samples"]))
            analysis = record["analysis"]
            self.assertEqual(
                analysis["rooting_options"],
                {"maxLag": 6, "nSurrogates": 99, "alpha": 0.05, "seed": actual_index},
            )
            self.assertEqual(len(analysis["depths"]), 3)
            self.assertEqual(len(analysis["welch_dim_0"]["psd"]), 129)
            self.assertEqual(len(analysis["welch_dim_0"]["frequencies_hz"]), 129)

            # Assess each window against its own exported observations: a weak
            # planted link may legitimately be missed, and a null may false-alarm.
            edges = analysis["significant_edges"]
            right_pair = [e for e in edges if truth and e["source"] == 0 and e["target"] == 1]
            exact = any(e["lag"] == truth["lag"] for e in right_pair)
            extras = len(edges) > len(right_pair)
            if not truth:
                verdict = "False alarm: there is no real link" if extras else "Correctly silent"
            elif exact:
                verdict = (
                    "Recovered it, plus an extra edge" if extras else "Recovered the true edge"
                )
            elif right_pair:
                verdict = "Right direction, wrong lag"
            elif extras:
                verdict = "Reported the wrong edge"
            else:
                verdict = "Missed in this window"
            self.assertEqual(analysis["verdict"], verdict)
            expect(self.page.locator("#verdict-status")).to_contain_text(verdict)
            if edges:
                first = edges[0]
                expect(self.page.locator("#verdict-found")).to_contain_text(
                    "dim_{} \u2192 dim_{}".format(first["source"], first["target"])
                )
            else:
                expect(self.page.locator("#verdict-found")).to_contain_text("No edge passes")
            if self.page.locator("#tally-runs").text_content() == "1":
                expect(self.page.locator("#tally-false")).to_have_text(str(int(extras)))
                expect(self.page.locator("#tally-hit")).to_have_text(
                    str(int(exact)) if truth else "\u2014"
                )
                expect(self.page.locator("#tally-miss")).to_have_text(
                    str(int(not exact)) if truth else "\u2014"
                )
            result = self.replay(path)
            self.assertEqual(result.returncode, 0, result.stderr)
            replayed = json.loads(result.stdout)
            self.assertTrue(replayed["reproduced"], replayed)
            self.assertEqual(replayed["differences"], [])
            self.assertEqual(replayed["window_index"], actual_index)
            if tamper:
                record["analysis"]["depths"][0]["resonance_depth"] += 0.01
                path.write_text(json.dumps(record), encoding="utf-8")
                bad = self.replay(path)
                self.assertEqual(bad.returncode, 1, bad.stderr)
                self.assertEqual(json.loads(bad.stdout)["differences"], ["depths"])
                record["channels"][0]["samples"][0] = None
                path.write_text(json.dumps(record), encoding="utf-8")
                malformed = self.replay(path)
                self.assertEqual(malformed.returncode, 1)
                self.assertIn("Not a valid drr-browser-window", malformed.stderr)
                # Return the original browser record, not the tampered test copy.
                record = json.loads(download.path().read_text(encoding="utf-8"))
            return record

    def replay(self, path):
        return subprocess.run(
            [self.node, str(ROOT / "scripts/replay_browser_window.cjs"), str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_shared_startup(self):
        cases = [
            ("", DEFAULTS, "default"),
            ("?coupling=0", PRESETS["none"], "none"),
            ("?coupling=-0.5", PRESETS["none"], "none"),
            ("?coupling=0.15", PRESETS["weak"], "weak"),
            (
                "?coupling=0.35&lag=5&rhythm=2.4&noise=0.65",
                {"coupling": 0.35, "lag": 5, "rhythm": 2.4, "noise": 0.65},
                None,
            ),
            (
                "?coupling=NaN&lag=Infinity&rhythm=bad&noise=-Infinity&unknown=1",
                DEFAULTS,
                "default",
            ),
            (
                "?coupling=99&lag=-3&rhythm=99&noise=0",
                {"coupling": 0.8, "lag": 1, "rhythm": 3, "noise": 0.05},
                None,
            ),
            (
                "?coupling=0.179&lag=3.4&rhythm=1.24&noise=0.333",
                {"coupling": 0.2, "lag": 3, "rhythm": 1.2, "noise": 0.35},
                None,
            ),
            # Number("") is zero in the existing parser; do not silently change it.
            ("?coupling=", PRESETS["none"], "none"),
        ]
        for query, expected, preset in cases:
            with self.subTest(query=query):
                self.open_lab(query)
                self.check_controls(expected, preset)
                self.download(expected, index=1, tamper=(query == "?coupling=0"))

    def test_calibration_charts_render(self):
        # The charts have their own page. A deployment from before that move still
        # shows them on the home page, and this check has to pass against both.
        response = self.page.goto(self.base + "evidence.html", wait_until="domcontentloaded")
        self.assertIsNotNone(response)
        if response.status == 404:
            self.page.goto(self.base, wait_until="domcontentloaded")
        for table in ("size", "power", "depth", "memory", "whitened"):
            expect(self.page.locator("#{}-table tr".format(table)).first).to_be_attached()

    def test_presets_reset_and_new_window(self):
        self.open_lab()
        for index, (name, expected) in enumerate(PRESETS.items(), start=2):
            with self.subTest(preset=name):
                self.page.locator('[data-preset="{}"]'.format(name)).click()
                self.ready()
                self.check_controls(expected, name)
                self.check_url(expected)
                self.download(expected, index=index)
        self.page.locator("#reset-lab").click()
        self.ready()
        self.check_controls(DEFAULTS, "default")
        self.check_url(DEFAULTS)
        reset_index = len(PRESETS) + 2
        previous = self.download(DEFAULTS, index=reset_index)
        self.page.locator("#new-window").click()
        expect(self.page.locator("#tally-runs")).to_have_text("2")
        next_record = self.download(DEFAULTS, index=reset_index + 1)
        self.assertNotEqual(previous["channels"], next_record["channels"])

    def test_share_reload_and_export_after_slider(self):
        self.open_lab()
        first = self.download(DEFAULTS, index=1)
        coupling = self.page.locator("#coupling")
        coupling.focus()
        coupling.press("Home")
        expected = PRESETS["none"]
        self.ready()
        self.check_controls(expected, "none")
        self.check_url(expected)
        changed = self.download(expected, index=2)
        self.assertNotEqual(first["channels"], changed["channels"])
        self.page.locator("#copy-link").click()
        expect(self.page.locator("#copy-link")).to_have_text(
            re.compile(r"^(Link copied|Copy the address bar)$")
        )
        expect(self.page.locator("#save-window-status")).to_have_text(
            re.compile(
                r"^(Link to these settings copied\.|Copy failed; the address bar holds a link to these settings\.)$"
            )
        )
        shared = self.page.url
        self.check_url(expected)
        self.page.reload(wait_until="domcontentloaded")
        self.ready()
        self.assertEqual(self.page.url, shared)
        self.check_controls(expected, "none")
        reloaded = self.download(expected, index=1)
        self.page.reload(wait_until="domcontentloaded")
        self.ready()
        self.assertEqual(self.download(expected, index=1), reloaded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
