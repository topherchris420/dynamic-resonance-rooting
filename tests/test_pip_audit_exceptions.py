"""Dated pip-audit exceptions stay narrow, reviewed and temporary."""

import datetime as dt
import importlib.util
import json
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
    assert {entry["id"] for entry in entries} == {"CVE-2026-137940"}


def test_audit_still_runs_with_descriptions_and_only_listed_ids():
    command = run_pip_audit.audit_command([_entry(), _entry(id="GHSA-xxxx")])
    assert command == [
        "pip-audit",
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
    assert run_pip_audit.main(today=dt.date(2099, 1, 1)) == 1
    assert calls == []


def test_active_exception_passes_ids_to_pip_audit(monkeypatch):
    calls = []
    monkeypatch.setattr(run_pip_audit.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert run_pip_audit.main(today=dt.date(2026, 12, 24)) == 0
    assert calls == [["pip-audit", "--desc", "--ignore-vuln", "CVE-2026-137940"]]


@pytest.mark.parametrize(
    "entries, message",
    [
        ([_entry(evidence="")], "missing evidence"),
        ([_entry(), _entry()], "listed twice"),
        ([_entry(review_by="2026-12-24")], "after added"),
        ([_entry(review_by="2027-06-01")], "at most 90 days"),
    ],
)
def test_malformed_exceptions_are_rejected(tmp_path, entries, message):
    with pytest.raises(run_pip_audit.ExceptionError, match=message):
        run_pip_audit.load_exceptions(_write(tmp_path, entries))
