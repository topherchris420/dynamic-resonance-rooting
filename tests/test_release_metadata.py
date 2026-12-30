"""One version everywhere, and a project page on PyPI without broken links."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _setup_module():
    spec = importlib.util.spec_from_file_location("drr_setup", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SETUP = _setup_module()
VERSION = SETUP.package_version()


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("src/drr_framework/__init__.py", r'__version__ = "([^"]+)"'),
        ("src/drr_framework/evidence_card.py", r'model_version: str = "([^"]+)"'),
        ("CITATION.cff", r"(?m)^version: (\S+)$"),
    ],
)
def test_every_file_names_the_package_version(path, pattern):
    found = re.findall(pattern, _read(path))
    assert found
    assert set(found) == {VERSION}


def test_the_newest_changelog_section_is_this_version():
    released = re.findall(r"(?m)^## \[(\d[^\]]*)\] - (\d{4}-\d\d-\d\d)$", _read("CHANGELOG.md"))
    assert released[0][0] == VERSION
    assert f"date-released: {released[0][1]}\n" in _read("CITATION.cff")
    assert f"[{VERSION}]: https://github.com/{SETUP.REPOSITORY}/releases/tag/v{VERSION}" in _read(
        "CHANGELOG.md"
    )


def test_pypi_links_are_absolute_and_point_at_files_that_exist():
    page = SETUP.pypi_description(_read("README.md"), VERSION)
    targets = re.findall(r"\]\(([^)\s]+)\)", page) + re.findall(r'(?:href|src)="([^"]+)"', page)
    assert targets
    assert [t for t in targets if not t.startswith("https://") and "127.0.0.1" not in t] == []

    pinned = re.compile(
        rf"https://(?:github\.com/{SETUP.REPOSITORY}/blob|raw\.githubusercontent\.com/{SETUP.REPOSITORY})"
        rf"/v{re.escape(VERSION)}/([^#]+)"
    )
    files = [m.group(1) for m in map(pinned.match, targets) if m]
    assert len(files) > 50
    assert [f for f in files if not (ROOT / f).exists()] == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("[a](docs/x.md#y)", "[a](https://github.com/{repo}/blob/v9.9/docs/x.md#y)"),
        ("![a](b.png)", "![a](https://raw.githubusercontent.com/{repo}/v9.9/b.png)"),
        ("[a](#top)", "[a](https://github.com/{repo}/blob/v9.9/README.md#top)"),
        ("[a](https://example.org/x)", "[a](https://example.org/x)"),
        ('<img src="b.png">', '<img src="https://raw.githubusercontent.com/{repo}/v9.9/b.png">'),
        ("[a](mailto:x@example.org)", "[a](mailto:x@example.org)"),
    ],
)
def test_link_rewriting(source, expected):
    assert SETUP.pypi_description(source, "9.9") == expected.format(repo=SETUP.REPOSITORY)


def test_install_examples_require_the_csv_cli_and_link_migration_notes():
    from html import unescape

    for path in ("README.md", "docs/user-guide.md", "index.html"):
        assert 'pip install "drr-framework>=4.3.0"' in unescape(_read(path)), path
    page = SETUP.pypi_description(_read("README.md"), VERSION)
    assert f"/blob/v{VERSION}/CHANGELOG.md#upgrading-from-420" in page
    assert "### Upgrading from 4.2.0" in _read("CHANGELOG.md")
