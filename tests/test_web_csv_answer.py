"""The CSV lab's plain-English answer says no more than the result supports."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is required")

EXPLAIN = """
const A = require('./assets/web-demo/csv-analysis.js');
function say({ scores, lags, ps, names = ['a', 'b'], clear = [], copies = 99, max_lag = 4,
               rate = 100, limit = 128, alpha = 0.05, time_column = 't', difference = false }) {
  const significant = [];
  names.forEach((source, i) => names.forEach((target, j) => {
    if (i !== j && copies && ps[i][j] <= alpha && scores[i][j] >= 0.1) significant.push({
      source, target, weight: scores[i][j], lag: lags[i][j], adjusted_p_value: ps[i][j] });
  }));
  return A.explain({ provenance: { parameters: { sampling_rate: rate, max_lag, time_column, difference } }, rooting: {
    matrix_columns: names, n_surrogates: copies, alpha, score_matrix: scores, effective_lag: lags,
    adjusted_p_values: ps, inference_available: copies > 0,
    minimum_attainable_p_value: copies ? 1 / (copies + 1) : null,
    significant_edges: significant } }, clear, limit);
}
"""

ORDER = """
const DRR = require('./assets/web-demo/drr-engine.js');
const A = require('./assets/web-demo/csv-analysis.js');
// b repeats a after `lag` samples. Both add noise. `memory` makes the source change slowly.
function trial({ kind, lag, memory, noise, circularSampler = 'uniform' }, seed) {
  const rng = DRR.createRng(seed), n = 600, before = 60;
  const source = new Float64Array(n + before), step = 2 * Math.PI / (9 + 14 * rng.next());
  let x = 0;
  for (let i = 0; i < source.length; i += 1) {
    x = memory * x + Math.sqrt(1 - memory * memory) * rng.normal();
    source[i] = kind === 'rhythm' ? 1.4 * Math.sin(step * i) : x;
  }
  const pair = [new Float64Array(n), new Float64Array(n)];
  for (let i = 0; i < n; i += 1) {
    pair[0][i] = source[i + before] + noise * rng.normal();
    pair[1][i] = source[i + before - lag] + noise * rng.normal();
  }
  const r = DRR.rooting(pair, { circularSampler, maxLag: 16, nSurrogates: 99, seed, alpha: 0.05 });
  const edge = r.significant_edges[0];
  if (!edge) return 'none';
  const reverse = r.lags[edge.target * 2 + edge.source];
  if (!A.clearLead(pair[edge.source], pair[edge.target], edge.lag, reverse)) return 'unclear';
  return edge.source === 0 ? 'a' : 'b';
}
const settings = JSON.parse(process.argv[1]), seen = {};
for (let seed = 5001; seed <= 5100; seed += 1) {
  const result = trial(settings, seed);
  seen[result] = (seen[result] || 0) + 1;
}
console.log(JSON.stringify(seen));
"""


def node(program, *arguments):
    run = subprocess.run(
        [NODE, "-e", program, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    return json.loads(run.stdout)


def say(**case):
    return node(
        EXPLAIN + "console.log(JSON.stringify(say(JSON.parse(process.argv[1]))));", json.dumps(case)
    )


LEAD = {"scores": [[0, 0.9], [0.2, 0]], "lags": [[0, 3], [1, 0]], "ps": [[0, 0.01], [0.4, 0]]}


def test_a_clear_lead_names_the_leader_the_delay_and_the_odds():
    answer = say(**LEAD, clear=[True])
    assert answer["title"] == "a moves first. b follows 3 samples later (30 ms)."
    assert answer["leader"] == "a"
    assert "99 times. None of those copies had a match this strong." in answer["notes"][0]
    assert answer["others"] == [] and answer["longer"] is None


def test_an_unclear_order_never_names_a_leader():
    answer = say(**LEAD, clear=[False])
    assert answer["title"] == "a and b match, but DRR cannot tell which moves first."
    assert answer["leader"] is None and answer["longer"] is None
    assert "move at the same moment" in answer["notes"][0]


def test_a_clear_lead_comes_before_a_stronger_unclear_match():
    answer = say(
        names=["a", "b", "c"],
        scores=[[0, 0.9, 0.5], [0, 0, 0], [0, 0, 0]],
        lags=[[0, 1, 2], [1, 0, 1], [1, 1, 0]],
        ps=[[0, 0.01, 0.03], [1, 0, 1], [1, 1, 0]],
        clear=[False, True],
    )
    assert answer["title"].startswith("a moves first. c follows 2 samples later")
    assert "2 of those copies had a match this strong." in answer["notes"][0]
    assert answer["others"] == ["a and b match, but DRR cannot tell which moves first."]


def test_a_lead_at_the_end_of_the_range_offers_a_longer_search():
    case = {**LEAD, "lags": [[0, 4], [1, 0]], "clear": [True]}
    answer = say(**case)
    assert "real one may be longer" in answer["longer"]["note"]
    assert answer["longer"]["lag"] == 16
    assert answer["longer"]["label"] == "Check delays up to 16 samples (160 ms)"
    assert say(**case, limit=10)["longer"]["lag"] == 10
    stuck = say(**case, limit=4)
    assert stuck["longer"] is None and "real one may be longer" in stuck["notes"][-1]


def test_no_lead_states_the_range_and_does_not_claim_absence():
    weak = {"scores": [[0, 0.2], [0.1, 0]], "lags": [[0, 2], [1, 0]], "ps": [[0, 0.32], [1, 0]]}
    answer = say(**weak)
    assert answer["title"] == "DRR found no clear lead."
    assert "up to 4 samples (40 ms)" in answer["notes"][0]
    assert "31 of 99 randomly shifted copies matched as well" in answer["notes"][0]
    assert "does not show that the signals are unrelated" in answer["notes"][1]
    assert answer["longer"]["lag"] == 16


def test_unusual_settings_are_explained():
    off = say(**LEAD, copies=0)
    assert off["title"] == "Closest match: a before b by 3 samples (30 ms)."
    assert off["leader"] is None and "The test is off" in off["notes"][0]
    few = say(**{**LEAD, "ps": [[0, 0.1], [1, 0]]}, copies=9)
    assert "Use at least 19." in few["notes"][0]
    faint = say(scores=[[0, 0.06], [0, 0]], lags=[[0, 1], [1, 0]], ps=[[0, 0.02], [1, 0]])
    assert "too weak to report (0.06 on a scale from 0 to 1)" in faint["notes"][0]


def test_cautions_are_plain_and_follow_the_settings():
    (always,) = say(**LEAD, clear=[True])["cautions"]
    assert "does not prove that one signal causes the other" in always
    more = say(**LEAD, clear=[True], time_column=None, difference=True)["cautions"]
    assert len(more) == 3
    assert "evenly spaced" in more[1] and "changes from one sample to the next" in more[2]


def test_delays_read_naturally_at_any_sampling_rate():
    words = node(
        """
        const A = require('./assets/web-demo/csv-analysis.js');
        console.log(JSON.stringify([0.00005, 0.03, 1, 2.5, 60, 90, 3600, 10800, 86400, 3 * 86400].map(A.duration)));
        """
    )
    assert words == [
        "0.05 ms",
        "30 ms",
        "1 s",
        "2.5 s",
        "1 minute",
        "1.5 minutes",
        "1 hour",
        "3 hours",
        "1 day",
        "3 days",
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"kind": "slow", "lag": 0, "memory": 0.9, "noise": 0.4},
        {"kind": "slow", "lag": 0, "memory": 0.98, "noise": 1.0},
        {"kind": "rhythm", "lag": 0, "memory": 0, "noise": 0.4},
        {"kind": "rhythm", "lag": 3, "memory": 0, "noise": 0.4},
    ],
    ids=["same moment", "same moment, slow and noisy", "same rhythm", "rhythm with a delay"],
)
def test_signals_without_a_clear_order_get_no_leader(settings):
    """A weak result and an ambiguous match both leave the leader unnamed."""
    legacy = node(ORDER, json.dumps(dict(settings, circularSampler="legacy_separated")))
    assert legacy.get("unclear", 0) >= 60
    assert legacy.get("a", 0) + legacy.get("b", 0) <= 2
    seen = node(ORDER, json.dumps(settings))
    assert seen.get("unclear", 0) + seen.get("none", 0) >= 98
    assert seen.get("a", 0) + seen.get("b", 0) <= 2


@pytest.mark.parametrize("lag", [1, 5, 12])
def test_a_real_delay_is_still_named(lag):
    seen = node(ORDER, json.dumps({"kind": "slow", "lag": lag, "memory": 0.9, "noise": 0.3}))
    assert seen.get("a", 0) >= 85
    assert seen.get("b", 0) == 0
