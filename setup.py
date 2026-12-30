"""Build hook for the project page on PyPI.

Project metadata lives in ``pyproject.toml``. The one thing built here is the long
description: PyPI has no copy of the repository, so the README's relative links and
images would be broken there. They are pointed at the tag of the version being built.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPOSITORY = "topherchris420/dynamic-resonance-rooting"


def package_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise RuntimeError("pyproject.toml has no version line")
    return match.group(1)


def pypi_description(readme: str, version: str) -> str:
    """Return the README with every relative link and image made absolute."""
    pages = f"https://github.com/{REPOSITORY}/blob/v{version}/"
    files = f"https://raw.githubusercontent.com/{REPOSITORY}/v{version}/"

    def absolute(target: str, image: bool) -> str:
        if re.match(r"[a-z][a-z0-9+.-]*:|//", target, re.IGNORECASE):
            return target
        if target.startswith("#"):
            return f"{pages}README.md{target}"
        return (files if image else pages) + target

    readme = re.sub(
        r"(!?)(\[(?:[^\[\]]|\[[^\[\]]*\])*\])\(([^)\s]+)\)",
        lambda m: f"{m[1]}{m[2]}({absolute(m[3], bool(m[1]))})",
        readme,
    )
    return re.sub(
        r'\b(href|src)="([^"]+)"',
        lambda m: f'{m[1]}="{absolute(m[2], m[1] == "src")}"',
        readme,
    )


if __name__ == "__main__":
    from setuptools import setup

    setup(
        long_description=pypi_description(
            (ROOT / "README.md").read_text(encoding="utf-8"), package_version()
        ),
        long_description_content_type="text/markdown",
    )
