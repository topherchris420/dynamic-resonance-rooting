# Security Policy

## Reporting A Vulnerability

Please do not open a public issue for security-sensitive reports. Instead,
contact the maintainer privately through the GitHub security advisory workflow
or the contact method listed on the maintainer profile.

Include:

- Affected version or commit.
- Steps to reproduce.
- Potential impact.
- Any suggested mitigation.

## Scope

Security reports may include dependency risk, unsafe file handling, data leakage,
or behavior that could mislead users into treating research diagnostics as
validated operational decisions.

## Non-Security Issues

Scientific disagreements, documentation corrections, feature requests, and
ordinary bugs should use GitHub issues.

## Supported Versions

The `main` branch is the active research branch. Released tags, if added, should
document their support status.

## Dependency audit exceptions

The security workflow audits the installed Python environment. Any temporary
exception must be advisory-specific, exact-version-specific, dated and
supported by evidence. Expired or mismatched exceptions block the job, and
all non-exempt advisories remain subject to the audit.

**January 2, 2027 review:** removed the temporary exception for
CVE-2026-137940 (Pillow ImageMath) after the project published Pillow 13.1.0.
The [maintainer advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
identifies 13.1.0 as patched, the [tagged source](https://github.com/python-pillow/Pillow/blob/13.1.0/src/_imagingmath.c)
contains the guards for integer divide and modulo, and
[PyPI](https://pypi.org/project/pillow/13.1.0/) records the release.
The Python 3.12 security job installed 13.1.0 and its unfiltered audit found
no known vulnerabilities at that check. The stale exception correctly
blocked the job despite that clean audit. No advisory is ignored after its
removal.

Pillow 13.1.0 requires Python 3.11 or newer. This review does not assert that
older Python environments resolve the patched package; audit those
environments independently. A vulnerable installation must not be treated
as safe merely because this workflow passed on a newer interpreter.
