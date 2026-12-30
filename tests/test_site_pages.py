"""Every page shares one look, links to pages that exist, and asks no other host for anything."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://dynamic-resonance-rooting.vercel.app/"
REPOSITORY = "https://github.com/topherchris420/dynamic-resonance-rooting"
PAGES = ["index.html", "evidence.html", "two-signals.html", "assets/web-demo/csv-lab.html"]


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.path = ROOT / path
        self.tags, self.ids = [], []
        self.feed(self.path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        if "id" in attrs:
            self.ids.append(attrs["id"])

    def all(self, tag, **wanted):
        return [
            a for t, a in self.tags if t == tag and all(a.get(k) == v for k, v in wanted.items())
        ]

    def target(self, link):
        """The file and fragment a relative link leads to."""
        parts = urlsplit(link)
        file = (self.path.parent / parts.path).resolve() if parts.path else self.path
        return (file / "index.html" if file.is_dir() else file), parts.fragment


@pytest.mark.parametrize("path", PAGES)
def test_links_lead_somewhere(path):
    page = Page(path)
    assert len(page.ids) == len(set(page.ids))
    for anchor in page.all("a"):
        link = anchor["href"]
        if link.startswith(REPOSITORY + "/blob/main/"):
            assert (ROOT / urlsplit(link).path.split("/blob/main/")[1]).exists(), link
        elif not link.startswith("https://"):
            file, fragment = page.target(link)
            assert file.is_file(), link
            if fragment:
                assert fragment in Page(file.relative_to(ROOT)).ids, link


@pytest.mark.parametrize("path", PAGES)
def test_pages_load_nothing_from_other_hosts(path):
    page = Page(path)
    loaded = [a["src"] for t, a in page.tags if "src" in a]
    loaded += [a["href"] for a in page.all("link") if a["rel"] in ("stylesheet", "preload")]
    assert loaded
    for link in loaded:
        assert not urlsplit(link).netloc, link
        assert page.target(link)[0].is_file(), link
    for sheet in (ROOT / "assets/web-demo").glob("*.css"):
        for link in re.findall(r"url\('?([^')]+)", sheet.read_text(encoding="utf-8")):
            assert (sheet.parent / link).resolve().is_file(), link


@pytest.mark.parametrize("path", PAGES)
def test_pages_share_a_header_a_menu_and_a_link_preview(path):
    page = Page(path)
    source = page.path.read_text(encoding="utf-8")
    assert page.target(page.all("link", rel="stylesheet")[0]["href"])[0].name == "theme.css"
    nav = source[source.index('id="site-nav"') : source.index("</nav>")]
    labels = re.findall(r">([^<>]+)</a>", nav)
    assert labels == ["Analyze a CSV", "Live lab", "Evidence", "Two signals", "GitHub"]
    assert page.all("button", popovertarget="site-nav")
    assert page.all("nav", id="site-nav")[0].keys() >= {"popover", "aria-label"}

    address = SITE + ("" if path == "index.html" else path)
    assert [link["href"] for link in page.all("link", rel="canonical")] == [address]
    meta = {a.get("property") or a.get("name"): a.get("content") for a in page.all("meta")}
    assert meta["og:url"] == address
    assert meta["og:description"] == meta["description"]
    assert f"<title>{meta['og:title']}</title>" in source
    assert meta["og:image"] == SITE + "assets/social-card.png"
    assert len(page.all("h1")) == 1


def test_preview_image_has_the_stated_size():
    header = (ROOT / "assets/social-card.png").read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    assert [int.from_bytes(header[i : i + 4], "big") for i in (16, 20)] == [1200, 630]


def test_each_font_ships_with_its_licence():
    for font in (ROOT / "assets/fonts").glob("*.woff2"):
        family = "dm-mono" if font.name.startswith("dm-mono") else font.name.split("-")[0]
        text = (font.parent / f"{family}-LICENSE.txt").read_text(encoding="utf-8")
        assert "SIL Open Font License" in text
