"""Run pip-audit with dated, reviewed exceptions.

Every exception in ``.github/pip-audit-exceptions.json`` names one advisory, the
evidence for silencing it and a ``review_by`` date. An expired or malformed entry
fails the job before pip-audit runs, so an exception can never outlive its review.
Any advisory not listed still fails the audit. An active exception is
usable only for the exact installed distribution version recorded in it.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
EXCEPTIONS_FILE = ROOT / ".github" / "pip-audit-exceptions.json"
REQUIRED_FIELDS = (
    "id",
    "package",
    "affected_version",
    "added",
    "review_by",
    "reason",
    "evidence",
    "remove_when",
)


class ExceptionError(ValueError):
    """Raised when the exceptions file is malformed or an entry has expired."""


def load_exceptions(path: Path = EXCEPTIONS_FILE) -> List[Dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ExceptionError(f"{path.name}: expected an object")
    if data.get("schema") != 1:
        raise ExceptionError(f"{path.name}: unsupported schema {data.get('schema')!r}")
    entries = data.get("exceptions")
    if not isinstance(entries, list):
        raise ExceptionError(f"{path.name}: 'exceptions' must be a list")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ExceptionError(f"{path.name}: expected an exception object")
        missing = [
            field
            for field in REQUIRED_FIELDS
            if not isinstance(entry.get(field), str) or not entry[field].strip()
        ]
        if missing:
            raise ExceptionError(f"{entry.get('id', '?')}: missing {', '.join(missing)}")
        if entry["id"] in seen:
            raise ExceptionError(f"{entry['id']}: listed twice")
        seen.add(entry["id"])
        added = dt.date.fromisoformat(entry["added"])
        review_by = dt.date.fromisoformat(entry["review_by"])
        if review_by <= added:
            raise ExceptionError(f"{entry['id']}: review_by must be after added")
        if (review_by - added).days > 90:
            raise ExceptionError(f"{entry['id']}: an exception may last at most 90 days")
    return entries


def expired(entries: Sequence[Dict[str, str]], today: dt.date) -> List[Dict[str, str]]:
    return [entry for entry in entries if dt.date.fromisoformat(entry["review_by"]) < today]


def audit_command(entries: Sequence[Dict[str, str]]) -> List[str]:
    command = [sys.executable, "-m", "pip_audit", "--desc"]
    for entry in entries:
        command += ["--ignore-vuln", entry["id"]]
    return command


def main(argv: Optional[Sequence[str]] = None, today: Optional[dt.date] = None) -> int:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    try:
        entries = load_exceptions()
    except (OSError, ValueError) as exc:
        print(f"::error::pip-audit exceptions are invalid: {exc}")
        return 2
    stale = expired(entries, today)
    if stale:
        for entry in stale:
            print(
                f"::error::Exception for {entry['id']} ({entry['package']}) passed its "
                f"review date {entry['review_by']}. Remove it or renew it with fresh evidence."
            )
        return 1
    # pip-audit's --ignore-vuln is ID-wide, not a version selector. Never
    # pass it for a changed/missing distribution. Use the same interpreter
    # for metadata and audit, and do not infer version from a lockfile.
    mismatched = False
    for entry in entries:
        try:
            installed = metadata.version(entry["package"])
        except metadata.PackageNotFoundError:
            installed = None
        if installed != entry["affected_version"]:
            mismatched = True
            print(
                f"::error::Exception for {entry['id']} requires {entry['package']} "
                f"{entry['affected_version']}; installed version is {installed!r}. "
                "Review or remove the exception; no exceptions will be applied."
            )
    if mismatched:
        command = audit_command([])
        print("+ " + " ".join(command), flush=True)
        # Still audit the installed environment, but require explicit review
        # even when the new version's unfiltered audit is clean.
        return subprocess.call(command) or 1

    for entry in entries:
        print(
            f"Ignoring {entry['id']} in {entry['package']} {entry['affected_version']} "
            f"until {entry['review_by']}: {entry['evidence']}"
        )
    command = audit_command(entries)
    print("+ " + " ".join(command), flush=True)
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
