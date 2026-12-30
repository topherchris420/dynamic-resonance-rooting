"""The opening experiment is honest: it runs the real engine and reports its errors."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is required")


def node(script: str):
    program = "const M = require('./assets/web-demo/first-move.js');" + script
    run = subprocess.run(
        [NODE, "-e", program], cwd=ROOT, capture_output=True, text=True, timeout=90, check=True
    )
    return json.loads(run.stdout)


def test_drr_recovers_the_planted_order_and_rarely_invents_one():
    rounds = node("""
        const out = [];
        for (let seed = 1; seed <= 600; seed += 1) {
          const { columns, truth } = M.generate(seed);
          const { edges } = M.analyze(columns, seed);
          out.push({ truth, edges: edges.map(({source, target, lag}) => ({source, target, lag})) });
        }
        console.log(JSON.stringify(out));
        """)
    linked = [r for r in rounds if r["truth"]]
    unrelated = [r for r in rounds if not r["truth"]]
    assert {r["truth"]["source"] for r in linked} == {0, 1}
    assert {r["truth"]["lag"] for r in linked} == set(range(5, 13))
    assert len(unrelated) >= 90
    exact = sum(r["edges"] == [r["truth"]] for r in linked)
    assert exact / len(linked) >= 0.95
    # The page says "about 1 in 20". An upper bound of 12% allows for sampling error.
    alarms = sum(bool(r["edges"]) for r in unrelated)
    assert alarms / len(unrelated) <= 0.12


def test_the_first_recording_has_a_link_and_an_unrelated_pair_comes_soon():
    truths = node("""
        const out = [];
        for (let seed = M.FIRST_SEED; seed < M.FIRST_SEED + 8; seed += 1) out.push(M.generate(seed).truth);
        console.log(JSON.stringify(out));
        """)
    assert truths[0] is not None
    assert None in truths


def test_every_outcome_is_described_truthfully():
    words = node("""
        const edge = {source: 1, target: 0, lag: 8};
        const hit = {edge, edges: [edge], matched: 0};
        const none = {edge: null, edges: [], matched: 31};
        const link = {source: 1, target: 0, lag: 8};
        console.log(JSON.stringify({
          right: M.describe(hit, link, 1), wrongLag: M.describe(hit, {...link, lag: 9}, 0),
          extra: M.describe({...hit, edges: [edge, {source: 0, target: 1, lag: 1}]}, link, 1),
          falseAlarm: M.describe({...hit, matched: 2}, null, null),
          missed: M.describe(none, link, null), silent: M.describe(none, null, 0),
        }));
        """)
    assert words["right"]["headline"] == "B moves first. A follows 80 ms later."
    assert words["right"]["right"] and words["right"]["guessRight"]
    assert "None of those matched this well." in words["right"]["confidence"]
    assert words["right"]["truth"].endswith("B ahead by 8 samples, so DRR is right.")
    assert not words["wrongLag"]["right"] and "DRR is wrong" in words["wrongLag"]["truth"]
    assert words["wrongLag"]["guess"] == "You said A moves first."
    assert not words["extra"]["right"]
    assert not words["falseAlarm"]["right"] and "false alarm" in words["falseAlarm"]["truth"]
    assert "2 of those matched this well." in words["falseAlarm"]["confidence"]
    assert words["falseAlarm"]["guessRight"]
    assert "DRR missed it" in words["missed"]["truth"]
    assert words["silent"]["right"] and words["silent"]["headline"].startswith("DRR found no lead")
    assert "31 of those matched as well, so this could be chance." in words["silent"]["confidence"]
