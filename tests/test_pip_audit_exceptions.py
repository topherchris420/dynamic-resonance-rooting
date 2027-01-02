"""Dated pip-audit exceptions stay narrow, reviewed and temporary."""

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_pip_audit", ROOT / "scripts/run_pip_audit.py")
assert SPEC is not None and SPEC.loader is not None
run_pip_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_pip_audit)


def _write(tmp_path, entries):
    path = tmp_path / "exceptions.json"
    path.write_text(json.dumps({"schema": 1, "exceptions": entries}), encoding="utf-8")
    return path


def _entry(**overrides):
    entry = {
        "id": "CVE-0000-0001",
        "package": "example",
        "affected_version": "1.0",
        "added": "2026-12-24",
        "review_by": "2027-01-15",
        "reason": "no fix yet",
        "evidence": "not imported",
        "remove_when": "a fix ships",
    }
    entry.update(overrides)
    return entry


def test_committed_exceptions_are_valid():
    entries = run_pip_audit.load_exceptions()
    assert entries == []


@pytest.mark.parametrize("audit_status", [0, 1, 2])
def test_no_exceptions_runs_unfiltered_and_propagates_audit_status(monkeypatch, audit_status):
    calls = []
    monkeypatch.setattr(
        run_pip_audit.subprocess, "call", lambda cmd: calls.append(cmd) or audit_status
    )

    def unexpected_version(name):
        pytest.fail(f"No exception should query package version: {name}")

    monkeypatch.setattr(run_pip_audit.metadata, "version", unexpected_version)
    assert run_pip_audit.main(today=dt.date(2027, 1, 2)) == audit_status
    assert calls == [[sys.executable, "-m", "pip_audit", "--desc"]]


def test_audit_still_runs_with_descriptions_and_only_listed_ids():
    command = run_pip_audit.audit_command([_entry(), _entry(id="GHSA-xxxx")])
    assert command == [
        sys.executable,
        "-m",
        "pip_audit",
        "--desc",
        "--ignore-vuln",
        "CVE-0000-0001",
        "--ignore-vuln",
        "GHSA-xxxx",
    ]


def test_exception_expires_after_review_date():
    entries = [_entry()]
    assert run_pip_audit.expired(entries, dt.date(2027, 1, 15)) == []
    assert run_pip_audit.expired(entries, dt.date(2027, 1, 16)) == entries


def test_expired_exception_fails_before_auditing(monkeypatch):
    calls = []
    monkeypatch.setattr(run_pip_audit.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setattr(run_pip_audit, "load_exceptions", lambda: [_entry()])
    assert run_pip_audit.main(today=dt.date(2099, 1, 1)) == 1
    assert calls == []


def test_active_exception_passes_ids_to_pip_audit(monkeypatch):
    calls = []
    monkeypatch.setattr(run_pip_audit.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setattr(run_pip_audit, "load_exceptions", lambda: [_entry()])
    monkeypatch.setattr(run_pip_audit.metadata, "version", lambda name: "1.0")
    assert run_pip_audit.main(today=dt.date(2027, 1, 15)) == 0
    assert calls == [
        [sys.executable, "-m", "pip_audit", "--desc", "--ignore-vuln", "CVE-0000-0001"]
    ]


@pytest.mark.parametrize("installed", ["0.9", "1.0.1", "1.0+local", None])
@pytest.mark.parametrize("audit_status", [0, 1, 2])
def test_version_mismatch_runs_unfiltered_and_blocks(monkeypatch, installed, audit_status):
    calls = []
    monkeypatch.setattr(run_pip_audit, "load_exceptions", lambda: [_entry()])

    def version(name):
        assert name == "example"
        if installed is None:
            raise run_pip_audit.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(run_pip_audit.metadata, "version", version)
    monkeypatch.setattr(
        run_pip_audit.subprocess, "call", lambda cmd: calls.append(cmd) or audit_status
    )
    assert run_pip_audit.main(today=dt.date(2026, 12, 25)) == (audit_status or 1)
    assert calls == [[sys.executable, "-m", "pip_audit", "--desc"]]


def test_exact_version_does_not_mask_other_audit_failures(monkeypatch):
    monkeypatch.setattr(run_pip_audit, "load_exceptions", lambda: [_entry()])
    monkeypatch.setattr(run_pip_audit.metadata, "version", lambda name: "1.0")
    monkeypatch.setattr(run_pip_audit.subprocess, "call", lambda cmd: 1)
    assert run_pip_audit.main(today=dt.date(2026, 12, 25)) == 1


@pytest.mark.parametrize(
    "entries, message",
    [
        ([_entry(evidence="")], "missing evidence"),
        ([_entry(affected_version=None)], "missing affected_version"),
        ([_entry(affected_version=13)], "missing affected_version"),
        ([_entry(), _entry()], "listed twice"),
        ([_entry(review_by="2026-12-24")], "after added"),
        ([_entry(review_by="2027-06-01")], "at most 90 days"),
    ],
)
def test_malformed_exceptions_are_rejected(tmp_path, entries, message):
    with pytest.raises(run_pip_audit.ExceptionError, match=message):
        run_pip_audit.load_exceptions(_write(tmp_path, entries))
