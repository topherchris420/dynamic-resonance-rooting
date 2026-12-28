"""Use planted delays, unrelated channels and censored windows to test the gate."""

import base64
import hashlib
import json

import pytest

from drr_framework.delay_review import measure, sample_trace, main


def test_known_delay_and_slip_are_visible_at_window_resolution():
    stable = measure(sample_trace("steady"))
    assert [w["delay_samples"] for w in stable["windows"]] == [2, 2, 2, 2]
    slipped = measure(sample_trace("slip"))
    assert [w["delay_samples"] for w in slipped["windows"]] == [2, 2, 6, 6]
    assert slipped["metrics"]["peak_delay_us"] == 6000
    assert slipped["metrics"]["delay_span_us"] == 4000
    assert all(w["adjusted_p"] <= 0.05 for w in slipped["windows"])
    assert slipped == measure(sample_trace("slip"))


@pytest.mark.parametrize("mode", ["flat", "reversed", "synchronous", "alias"])
def test_uncertain_direction_or_lag_cannot_be_released(mode):
    rows = sample_trace("steady").decode().splitlines()
    for i in range(1, 129):
        t, x, y = rows[i].split(",")
        if mode == "flat":
            y = "42"
        elif mode == "reversed":
            x, y = y, x
        elif mode == "synchronous":
            y = x
        else:
            x, y = str(i % 4), str((i + 2) % 4)
        rows[i] = ",".join((t, x, y))
    report = measure("\n".join(rows).encode())
    assert report["windows"][0]["delay_samples"] is None
    assert report["metrics"]["unresolved_windows"] == 1
    assert report["metrics"]["peak_delay_us"] is None
    assert report["metrics"]["delay_span_us"] is None


def test_trailing_samples_do_not_disappear():
    raw = sample_trace("steady")
    report = measure(b"\n".join(raw.splitlines()[:-1]))
    assert report["windows"][-1]["status"] == "incomplete"
    assert report["windows"][-1]["samples"] == 127
    assert report["metrics"]["unresolved_windows"] == 1
    assert report["metrics"]["peak_delay_us"] is None


def test_bad_rows_are_never_resampled_or_omitted():
    rows = sample_trace("steady").splitlines()
    for data in [
        b"",
        b"\xff",
        b"\n".join(rows[:3]),
        b"\n".join(rows[:18] + rows[19:]),
        b"\n".join(rows[:16] + rows[15:]),
        b"\n".join(rows[:-1] + [b"511000,nan,1"]),
        b"\n".join(rows[:-1] + [b"511000,inf,2"]),
        b"\n".join(rows[:-1] + [b"511000,1.0,2,3"]),
        b"\n".join(rows[:-1] + [b"511000,,2"]),
    ]:
        with pytest.raises(ValueError):
            measure(data)


def test_cli_writes_private_input_and_verifiable_evidence_even_when_budget_fails(tmp_path):
    trace = tmp_path / "capture.csv"
    trace.write_bytes(sample_trace("slip").replace(b"\n", b"\r\n"))
    out = tmp_path / "review"
    args = ["--input", str(trace), "--subject", "rev-1", "--out", str(out)]
    assert main(args + ["--max-delay-us", "5000"]) == 1
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert receipt["origin"] == "provided"
    assert receipt["producer"] == "drr.delay/v1"
    assert (out / "input.csv").read_bytes() == trace.read_bytes()
    for name, key in [("input.csv", "input_sha256"), ("details.json", "details_sha256")]:
        assert receipt[key] == "sha256:" + hashlib.sha256((out / name).read_bytes()).hexdigest()
    assert main(args) == 2
    args = ["--demo", "slip", "--subject", "rev-2", "--out", str(tmp_path / "second")]
    assert main(args + ["--max-delay-us", "6000"]) == 0
    assert main(["--demo", "steady", "--subject", "bad id", "--out", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()


def test_replay_recomputes_without_overwriting_or_losing_the_budget(tmp_path):
    out = tmp_path / "reports"
    args = ["--demo", "slip", "--subject", "build-7"]
    assert main([*args, "--out", str(out)]) == 0
    replay = [*args, "--verify", str(out)]
    assert main(replay) == 0
    assert main([*replay, "--max-delay-us", "3000"]) == 1
    assert main(["--demo", "steady", *replay[2:]]) == 2
    for name in ["input.csv", "details.json", "receipt.json", "index.html"]:
        path = out / name
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        assert main(replay) == 2
        assert path.read_bytes() == data + b" "
        path.write_bytes(data)


def test_standalone_report_includes_normalized_waveforms_and_partial_window(tmp_path):
    trace = tmp_path / "partial.csv"
    trace.write_bytes(b"\n".join(sample_trace("steady").splitlines()[:130]))
    out = tmp_path / "report"
    assert main(["--input", str(trace), "--subject", "build-1", "--out", str(out)]) == 1
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in page and "connect-src 'none'" in page
    for name in ("style", "script"):
        block = page.split(f"<{name}>", 1)[1].split(f"</{name}>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(block.encode()).digest()).decode()
        assert f"{name}-src 'sha256-{digest}'" in page
    payload = page.split("const { receipt, windows, traces } = ", 1)[1].split(";", 1)[0]
    data = json.loads(payload)
    assert data["receipt"] == json.loads((out / "receipt.json").read_bytes())
    assert data["windows"] == json.loads((out / "details.json").read_bytes())["windows"]
    assert data["windows"][-1]["status"] == "incomplete"
    assert data["traces"][-1] == [[0.0], [0.0]]
    for channel in data["traces"][0]:
        assert len(channel) == 128
        assert min(channel) == -1 and max(channel) == 1
    assert 'id="align"' in page and 'id="csv"' in page
