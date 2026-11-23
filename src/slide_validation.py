"""Check standalone HTML slide structure and navigation in an offline browser."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


MAX_HTML_BYTES = 128 * 1024
_BROWSER_TIMEOUT_SECONDS = 30
_PREV = "data-slide-prev"
_NEXT = "data-slide-next"
_VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
                   "param", "source", "track", "wbr"})
_CSP = (
    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
    "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
    "form-action 'none'; base-uri 'none'\">"
)


class _DeckMarkup(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.slides: list[bool] = []
        self.controls = {_PREV: 0, _NEXT: 0}
        self.parents: list[tuple[str, int | None]] = []
        self.issues: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        properties = dict(attrs)
        active = self.parents[-1][1] if self.parents else None
        if "data-slide" in properties:
            if active is not None:
                self.issues.add("Slides must not be nested")
            if tag in _VOID or tag in {"script", "style", "template"}:
                self.issues.add("Place data-slide on a slide content container")
            active = len(self.slides)
            self.slides.append(False)
        for marker in self.controls.keys() & properties.keys():
            self.controls[marker] += 1
            if tag != "button":
                self.issues.add(f"Place {marker} on a button")
            if active is not None:
                self.issues.add("Keep navigation buttons outside the individual slides")
        if tag == "script" and "src" in properties:
            self.issues.add("Embed presentation scripts instead of loading a script file")
        if tag == "link" and "stylesheet" in (properties.get("rel") or "").lower().split():
            self.issues.add("Embed presentation styles instead of loading a stylesheet")
        if active is not None and tag == "img" and (properties.get("alt") or "").strip():
            self.slides[active] = True
        if tag not in _VOID:
            self.parents.append((tag, active))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.parents) - 1, -1, -1):
            if self.parents[index][0] == tag:
                del self.parents[index:]
                return

    def handle_data(self, data: str) -> None:
        if not self.parents or not data.strip():
            return
        active = self.parents[-1][1]
        if active is not None and not any(tag in {"script", "style", "template"} for tag, _ in self.parents):
            self.slides[active] = True


def inspect_html_slides(content: str) -> dict[str, Any]:
    """Run a minimum structure check without executing scripts."""
    try:
        size = len(content.encode("utf-8"))
    except UnicodeError:
        size = 0
    if not size or size > MAX_HTML_BYTES or "\x00" in content:
        return {"status": "failed", "slide_count": 0,
                "issues": ["Provide a UTF-8 HTML file of at most 128 KiB"]}

    deck = _DeckMarkup()
    try:
        deck.feed(content)
        deck.close()
    except (AssertionError, ValueError):
        return {"status": "failed", "slide_count": 0, "issues": ["Cannot parse slide markup"]}

    count = len(deck.slides)
    if count < 2:
        deck.issues.add("Provide at least two elements marked data-slide")
    if not all(deck.slides):
        deck.issues.add("Every slide needs text or an image description")
    for marker, matches in deck.controls.items():
        if matches != 1:
            deck.issues.add(f"Provide one button marked {marker}")
    return {"status": "failed" if deck.issues else "passed", "slide_count": count, "issues": sorted(deck.issues)}


def _check_browser(content: str, count: int) -> dict[str, Any]:
    try:
        from playwright.sync_api import Error, expect, sync_playwright
    except ImportError:
        return {"status": "unverified", "detail": "Install optional Playwright and its Chromium browser"}

    checked = 0
    try:
        with sync_playwright() as playwright:
            options = {"headless": True, "timeout": 10000}
            if os.environ.get("NLP_BROWSER_CHANNEL"):
                options["channel"] = os.environ["NLP_BROWSER_CHANNEL"]
            browser = playwright.chromium.launch(**options)
            try:
                context = browser.new_context(offline=True, accept_downloads=False, service_workers="block",
                                              viewport={"width": 1280, "height": 800})
                context.route("**/*", lambda route: route.abort())
                try:
                    page = context.new_page()
                    document = escape(_CSP + content, quote=True)
                    page.set_content('<iframe sandbox="allow-scripts" width="1260" height="780" '
                                     f'srcdoc="{document}"></iframe>',
                                     wait_until="domcontentloaded", timeout=5000)
                    deck = page.frame_locator("iframe")
                    slides = deck.locator("[data-slide]")

                    def check(index: int) -> None:
                        nonlocal checked
                        expect(slides.nth(index)).to_be_visible(timeout=1200)
                        visible = [i for i in range(slides.count()) if slides.nth(i).is_visible()]
                        if slides.count() != count or visible != [index]:
                            raise AssertionError(f"Expected only slide {index + 1} to be visible")
                        checked += 1

                    check(0)
                    for index in range(1, count):
                        deck.locator(f"[{_NEXT}]").click(timeout=1200)
                        check(index)
                    for index in range(count - 2, -1, -1):
                        deck.locator(f"[{_PREV}]").click(timeout=1200)
                        check(index)
                except (AssertionError, Error) as exc:
                    detail = str(exc).splitlines()[0] or "Navigation check timed out"
                    return {"status": "failed", "detail": detail, "positions_checked": checked}
            finally:
                browser.close()
    except (OSError, Error) as exc:
        detail = str(exc).splitlines()[0] or "Could not start Chromium"
        return {"status": "unverified", "detail": detail}

    return {"status": "passed", "detail": "All slides opened in order in both directions",
            "positions_checked": checked}


def _browser_result(content: str, count: int) -> dict[str, Any]:
    # An optional driver or a hostile page can stall outside Playwright's operation timeouts.
    try:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(count)], input=content,
            capture_output=True, text=True, encoding="utf-8", timeout=_BROWSER_TIMEOUT_SECONDS,
            check=False,
        )
        if completed.returncode == 0:
            return json.loads(completed.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "unverified", "detail": "Optional browser worker did not finish within 30 seconds"}
    except (OSError, ValueError):
        pass
    return {"status": "unverified", "detail": "Could not start or read the optional browser worker"}


def verify_html_slides(path: str | Path) -> dict[str, Any]:
    """Verify one approved artifact in isolated headless Chromium when available."""
    artifact = Path(path)
    content = ""
    if artifact.suffix.lower() == ".html" and artifact.is_file():
        try:
            with artifact.open("rb") as stream:
                body = stream.read(MAX_HTML_BYTES + 1)
            if len(body) <= MAX_HTML_BYTES:
                content = body.decode("utf-8-sig")
        except (OSError, UnicodeError):
            pass
    structure = inspect_html_slides(content)
    browser = (_browser_result(content, structure["slide_count"]) if structure["status"] == "passed"
               else {"status": "unverified", "detail": "Structure check failed before browser launch"})
    status = "failed" if structure["status"] == "failed" else browser["status"]
    return {"status": status, "structure": structure, "browser": browser}


if __name__ == "__main__":
    source = sys.stdin.buffer.read(MAX_HTML_BYTES + 1).decode("utf-8")
    print(json.dumps(_check_browser(source, int(sys.argv[1]))))
