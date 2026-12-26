"""A descriptive timeline must use only the samples available at each window end."""

import json

import numpy as np
import pytest

from drr_framework import RootingAnalyzer, root_distribution, root_migration, topology_drift
from drr_framework.csv_analysis import analyze_csv, main

OPTIONS = dict(
    columns=["a", "b"], time_column="t", sampling_rate=100, window_size=64, n_surrogates=0
)


def _recording(tmp_path, data):
    path = tmp_path / "signals.csv"
    times = 10 + np.arange(len(data)) / 100
    np.savetxt(path, np.column_stack([times, data]), header="t,a,b", delimiter=",", comments="")
    return path


def _reversal():
    a, b = np.random.default_rng(91).normal(size=(2, 64))
    # Non-circular delays. Neither window borrows samples from the other.
    return np.vstack(
        [np.column_stack([a, np.r_[0, 0, a[:-2]]]), np.column_stack([np.r_[0, 0, 0, b[:-3]], b])]
    )


def test_cli_tracks_a_reversal_without_promoting_it_to_inference(tmp_path, capsys):
    path = _recording(tmp_path, _reversal())
    output = tmp_path / "run"
    args = [
        str(path),
        "--columns",
        "a",
        "b",
        "--time-column",
        "t",
        "--sampling-rate",
        "100",
        "--window-size",
        "64",
        "--timeline-step",
        "64",
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    assert "2 windows" in capsys.readouterr().out
    result = json.loads((output / "analysis.json").read_text())
    timeline = result["timeline"]
    assert result["rooting"]["inference_available"]
    assert not timeline["inference_available"]
    first, second = timeline["windows"]
    assert first["strongest_pair"] == dict(
        source="a", target="b", lag=2, lag_seconds=0.02, score=pytest.approx(1)
    )
    assert second["strongest_pair"] == dict(
        source="b", target="a", lag=3, lag_seconds=0.03, score=pytest.approx(1)
    )
    assert first["topology_drift"] is None and first["root_migration"] is None
    assert second["topology_drift"] > 0 and second["root_migration"] > 0
    report = (output / "report.md").read_text()
    assert "a → b" in report and "b → a" in report
    assert "descriptive" in report and "no window-level significance" in report


@pytest.mark.parametrize("method", ["lagged_correlation", "whitened_correlation"])
def test_overlapping_windows_are_local_batch_scores_and_ignore_the_future(tmp_path, method):
    data = _reversal()
    options = dict(OPTIONS, timeline_step=16, rooting_method=method)
    before = analyze_csv(_recording(tmp_path, data), **options)["timeline"]["windows"]
    assert len(before) == 5
    previous = None
    for start, row in zip(range(0, 65, 16), before):
        batch = RootingAnalyzer().analyze(data[start : start + 64], method=method, max_lag=4)
        scores = batch["score_matrix"]
        assert row["root_share"] == pytest.approx(dict(zip(["a", "b"], root_distribution(scores))))
        assert row["strongest_pair"]["score"] == pytest.approx(scores.max())
        if previous is not None:
            assert row["topology_drift"] == pytest.approx(topology_drift(previous, scores))
            assert row["root_migration"] == pytest.approx(root_migration(previous, scores))
        previous = scores
    data[96:] = np.random.default_rng(5).normal(size=(32, 2))
    after = analyze_csv(_recording(tmp_path, data), **options)["timeline"]["windows"]
    assert before[:3] == after[:3]
    assert before[-1] != after[-1]


@pytest.mark.parametrize(
    "preprocess,offset",
    [({}, 0), ({"difference": True}, 1), ({"fractional_order": 0.5, "fractional_width": 8}, 7)],
)
def test_timestamps_align_to_original_rows_and_tail_is_disclosed(tmp_path, preprocess, offset):
    path = _recording(tmp_path, np.random.default_rng(9).normal(size=(142, 2)))
    timeline = analyze_csv(path, **OPTIONS, **preprocess, timeline_step=64)["timeline"]
    first, last = timeline["windows"]
    assert (first["first_sample"], last["last_sample"]) == (offset, offset + 127)
    assert first["first_time_seconds"] == pytest.approx(10 + offset / 100)
    assert last["last_time_seconds"] == pytest.approx(10 + (127 + offset) / 100)
    assert timeline["trailing_samples"] == 14 - offset


def test_flat_window_is_visible_and_breaks_the_comparison(tmp_path):
    data = _reversal()
    flat = data[:64].copy()
    flat[:, 1] = 1000.1
    path = _recording(tmp_path, np.vstack([data[:64], flat, data[64:]]))
    _, middle, last = analyze_csv(path, **OPTIONS, timeline_step=64)["timeline"]["windows"]
    assert middle["status"] == "constant_channel" and middle["constant_channels"] == ["b"]
    assert middle["strongest_pair"] is None and middle["root_share"] is None
    assert middle["topology_drift"] is None and last["topology_drift"] is None
    assert last["root_migration"] is None and last["strongest_pair"]["source"] == "b"


def test_ties_do_not_assign_direction_by_column_order(tmp_path):
    a = np.random.default_rng(3).normal(size=64)
    path = _recording(tmp_path, np.column_stack([a, a]))
    row = analyze_csv(path, **OPTIONS, timeline_step=64)["timeline"]["windows"][0]
    assert row["status"] == "tied" and row["strongest_pair"] is None


def test_opt_in_preserves_whole_record_analysis_and_binds_step_to_run_id(tmp_path):
    path = _recording(tmp_path, _reversal())
    options = dict(OPTIONS, time_column=None, n_surrogates=25)
    default = analyze_csv(path, **options)
    assert "timeline" not in default and "timeline_step" not in default["provenance"]["parameters"]
    run = analyze_csv(path, **options, timeline_step=32)
    assert run == analyze_csv(path, **options, timeline_step=32)
    assert run["rooting"] == default["rooting"] and run["channels"] == default["channels"]
    assert run["provenance"]["parameters"]["timeline_step"] == 32
    assert run["timeline"]["windows"][-1]["last_time_seconds"] == 1.27
    other = analyze_csv(path, **options, timeline_step=64)
    assert len({default["run_id"], run["run_id"], other["run_id"]}) == 3
    json.dumps(run, allow_nan=False)


@pytest.mark.parametrize("step", [0, -1, 1.5, True, 65])
def test_bad_step_is_rejected(tmp_path, step):
    with pytest.raises(ValueError, match="timeline_step"):
        analyze_csv(_recording(tmp_path, _reversal()), **OPTIONS, timeline_step=step)


def test_search_must_fit_each_window_even_when_it_fits_the_file(tmp_path):
    with pytest.raises(ValueError, match="max_lag"):
        analyze_csv(_recording(tmp_path, _reversal()), **OPTIONS, timeline_step=64, max_lag=62)


def test_zero_scores_do_not_create_a_leader_or_uniform_evidence(tmp_path):
    data = np.zeros((64, 2))
    data[10:12, 0] = [1, -1]
    data[40:42, 1] = [1, -1]
    path = _recording(tmp_path, data)
    row = analyze_csv(path, **OPTIONS, timeline_step=1)["timeline"]["windows"][0]
    assert row["status"] == "no_score"
    assert row["root_share"] is None and row["strongest_pair"] is None


def test_whitening_reserves_room_for_local_filter_and_three_pairs(tmp_path):
    path = _recording(tmp_path, _reversal())
    options = dict(OPTIONS, rooting_method="whitened_correlation", timeline_step=64)
    with pytest.raises(ValueError, match="max_lag"):
        analyze_csv(path, **options, max_lag=47)
    row = analyze_csv(path, **options, max_lag=46)["timeline"]["windows"][0]
    assert set(row["whitening_orders"]) == {"a", "b"}


def test_names_and_direction_survive_reordering_and_markdown_escaping(tmp_path):
    from drr_framework.csv_analysis import render_report

    path = _recording(tmp_path, _reversal())
    path.write_text(path.read_text().replace("t,a,b", "t,a|<1>,b"))
    options = dict(OPTIONS, columns=["b", "a|<1>"], timeline_step=64)
    result = analyze_csv(path, **options)
    assert result["timeline"]["windows"][0]["strongest_pair"]["source"] == "a|<1>"
    assert "a&#124;&lt;1&gt; → b" in render_report(result)
