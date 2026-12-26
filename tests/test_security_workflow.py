"""Keep dependency findings blocking while retaining the affected inventory."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/security.yml"


def _audit_job():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "dependency-audit-and-sbom"
    ]


def test_audit_is_mandatory():
    job = _audit_job()
    assert "if" not in job
    assert not job.get("continue-on-error")
    assert not any(step.get("continue-on-error") for step in job["steps"])
    (audit,) = [
        step for step in job["steps"] if step.get("run") == "python scripts/run_pip_audit.py"
    ]
    assert "if" not in audit


def test_sbom_depends_on_install_and_upload_depends_on_generation():
    steps = _audit_job()["steps"]
    install = next(s for s in steps if "pip install" in s.get("run", ""))
    audit = next(s for s in steps if s.get("run") == "python scripts/run_pip_audit.py")
    generate = next(s for s in steps if s.get("run", "").startswith("cyclonedx-py "))
    upload = next(s for s in steps if s.get("uses", "").startswith("actions/upload-artifact@"))
    assert steps.index(install) < steps.index(audit) < steps.index(generate) < steps.index(upload)
    # Without a status function, Actions implicitly requires every earlier step to pass.
    assert generate.get("if") == "${{ !cancelled() && steps.install.outcome == 'success' }}"
    assert upload.get("if") == "${{ !cancelled() && steps.sbom.outcome == 'success' }}"
    assert install["id"] == "install"
    assert generate["id"] == "sbom"
    assert generate["run"] == "cyclonedx-py environment --of JSON -o sbom.cdx.json"
    assert upload["with"]["path"] == "sbom.cdx.json"
    assert upload["with"]["if-no-files-found"] == "error"
