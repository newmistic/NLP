"""Retrieve search result links and readable source pages for the web tools."""

from __future__ import annotations

import html
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from xml.etree import ElementTree

_USER_AGENT = "Mozilla/5.0 (compatible; NLP-Course-Research/1.0)"
_SEARCH_HTML = "https://html.duckduckgo.com/html/"
_SEARCH_RSS = "https://www.bing.com/search"
_MAX_RESULTS = 5
_MAX_PAGE_BYTES = 600_000
ARTICLE_TEXT_LIMIT = 6000
_LISTING_TEXT_LIMIT = 3600
_CONTENT_SECTIONS = {"announcements", "articles", "blog", "events", "news", "newsroom", "press",
                     "press-releases", "publications", "releases", "stories", "updates"}
_INDEX_PAGES = _CONTENT_SECTIONS | {"archive", "calendar", "index", "list", "listing", "search"}
_PAGE_LINKS = "\n\nLinks on this page:\n"
_MEDIA_SUFFIXES = (".gif", ".jpg", ".jpeg", ".mp4", ".png", ".svg", ".webm", ".webp")
_NON_CONTENT = re.compile(
    r"<(script|style|noscript|nav|footer|aside|form|svg)\b[^>]*>.*?</\1\s*>", re.I | re.S,
)


def _plain(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def _http_url(value: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(value)
        return parts.scheme in {"http", "https"} and bool(parts.hostname) and parts.username is None
    except ValueError:
        return False


def _download(url: str, timeout: int) -> tuple[str, str, str]:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        body = response.read(_MAX_PAGE_BYTES)
        try:
            decoded = body.decode(charset, errors="replace")
        except LookupError:
            decoded = body.decode("utf-8", errors="replace")
        return decoded, response.geturl(), response.headers.get_content_type()


class _Links(HTMLParser):
    def __init__(self, base: str, css_class: str | None = None) -> None:
        super().__init__()
        self.base = base
        self.css_class = css_class
        self.links: list[tuple[str, str]] = []
        self._href = ""
        self._text: list[str] = []
        self._label = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img" and self._href and not self._label:
            self._label = dict(attrs).get("alt") or ""
        if tag != "a":
            return
        fields = dict(attrs)
        self._text = []
        self._label = fields.get("aria-label") or fields.get("title") or ""
        classes = (fields.get("class") or "").split()
        self._href = (fields.get("href") or "") if self.css_class is None or self.css_class in classes else ""

    def handle_data(self, data: str) -> None:
        if self._href:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._href:
            return
        try:
            url = urllib.parse.urljoin(self.base, self._href)
            parts = urllib.parse.urlsplit(url)
            if parts.hostname in {"duckduckgo.com", "html.duckduckgo.com"} and parts.path.rstrip("/") == "/l":
                url = urllib.parse.parse_qs(parts.query).get("uddg", [""])[0]
            label = " ".join(" ".join(self._text).split()) or " ".join(self._label.split())
            if label and _http_url(url):
                self.links.append((label, urllib.parse.urldefrag(url).url))
        except ValueError:
            pass
        self._href = ""


def _result_lines(links: list[tuple[str, str]], *, excluding: str = "", budget: int = 4000) -> str:
    used = {urllib.parse.urldefrag(excluding).url}
    lines = []
    for title, url in links:
        if title and url not in used and len(url) <= 600:
            line = f"{len(lines) + 1}. {title[:180]}\n   URL: {url}"
            if len(line) > budget:
                continue
            lines.append(line)
            budget -= len(line) + 1
            used.add(url)
        if len(lines) == _MAX_RESULTS:
            break
    return "\n".join(lines)


def discovery_links(output: str) -> list[tuple[str, str]]:
    if output.startswith("Search results:\n"):
        block = output.removeprefix("Search results:\n")
    elif output.startswith("Source: ") and _PAGE_LINKS in output:
        block = output.partition(_PAGE_LINKS)[2]
    else:
        return []
    return [(title, url) for title, url in re.findall(r"^\d+\. (.+)\n +URL: (\S+)$", block, re.M) if _http_url(url)]


def has_source_text(output: str) -> bool:
    return output.startswith("Source: ") and _PAGE_LINKS not in output and bool(output.partition("\n\n")[2].strip())


def _page_links(links: list[tuple[str, str]], base: str) -> list[tuple[str, str]]:
    host = urllib.parse.urlsplit(base).hostname
    ranked = []
    for label, url in links:
        parts = urllib.parse.urlsplit(url)
        path = parts.path.casefold()
        if path.endswith(_MEDIA_SUFFIXES):
            continue
        sections = _CONTENT_SECTIONS.intersection(path.split("/"))
        priority = (parts.hostname == host, bool(sections), len(label) >= 35)
        ranked.append((priority, label, url))
    return [(label, url) for _, label, url in sorted(ranked, key=lambda result: result[0], reverse=True)]


def _article_preview(text: str) -> str:
    if len(text) <= ARTICLE_TEXT_LIMIT:
        return text
    notice = "\n\n[Page text continues beyond this preview.]"
    prefix = text[:ARTICLE_TEXT_LIMIT - len(notice)]
    return prefix.rsplit(" ", 1)[0] + notice


def search(query: str) -> str:
    if not query.strip():
        return "Missing a search query"
    errors = []
    try:
        url = f"{_SEARCH_HTML}?{urllib.parse.urlencode({'q': query.strip()})}"
        page, base, _ = _download(url, timeout=8)
        parser = _Links(base, "result__a")
        parser.feed(page)
        results = _result_lines(parser.links)
        if results:
            return "Search results:\n" + results
        errors.append("DuckDuckGo returned no readable result links")
    except (OSError, ValueError) as exc:
        errors.append(f"DuckDuckGo: {exc}")
    try:
        parameters = urllib.parse.urlencode({"q": query.strip(), "format": "rss"})
        page, _, _ = _download(f"{_SEARCH_RSS}?{parameters}", timeout=8)
        feeds = ElementTree.fromstring(page).findall("./channel/item")
        results = _result_lines([
            (_plain(item.findtext("title", "")), url)
            for item in feeds
            if _http_url(url := item.findtext("link", "").strip())
        ])
        if results:
            return "Search results:\n" + results
        errors.append("Bing returned no result links")
    except (OSError, ValueError, ElementTree.ParseError) as exc:
        errors.append(f"Bing: {exc}")
    return "No usable search results. " + ". ".join(errors)


def fetch(url: str) -> str:
    if not url.strip():
        return "Missing a URL"
    if not _http_url(url.strip()):
        return "URL must start with http:// or https://"
    try:
        page, final_url, media_type = _download(url.strip(), timeout=15)
    except (OSError, ValueError) as exc:
        return f"Fetch failed: {exc}"
    if media_type == "text/plain":
        text = " ".join(page.split())
        return f"Source: {final_url}\n\n{_article_preview(text)}" if text else "Page had no readable text"
    if media_type not in {"text/html", "application/xhtml+xml"}:
        return f"Fetch failed: unsupported content type {media_type}"

    title_match = re.search(r"<title\b[^>]*>(.*?)</title>", page, re.I | re.S)
    title = _plain(title_match[1]) if title_match else ""
    if title.casefold().startswith(("just a moment", "access denied", "client challenge", "verify you are human")):
        return f"Fetch failed: the site returned an access page ({title[:100]})"
    cleaned = _NON_CONTENT.sub(" ", page)
    articles = re.findall(r"<article\b[^>]*>(.*?)</article>", cleaned, re.I | re.S)
    main = re.search(r"<main\b[^>]*>(.*?)</main>", cleaned, re.I | re.S)
    if len(articles) == 1:
        body = articles[0]
    elif main:
        body = main[1]
    else:
        body_tag = re.search(r"<body\b[^>]*>(.*)", cleaned, re.I | re.S)
        body = body_tag[1] if body_tag else cleaned
        body = re.sub(r"<header\b[^>]*>.*?</header>", " ", body, flags=re.I | re.S)
    text = _plain(body)
    parser = _Links(final_url)
    path = urllib.parse.urlsplit(final_url).path.strip("/")
    home_page = not path
    parser.feed(page if home_page else body)
    candidates = _result_lines(
        _page_links(parser.links, final_url), excluding=final_url, budget=_LISTING_TEXT_LIMIT - 1625,
    )
    if not text and not candidates:
        return "Page had no readable text"
    index = (home_page and (bool(candidates) or not articles) or len(articles) > 1
             or path.rsplit("/", 1)[-1].casefold() in _INDEX_PAGES)
    if index:
        text = text[:1600] + _PAGE_LINKS + (candidates or "No candidate pages found.")
    else:
        text = _article_preview(text)
    name = f"\nTitle: {title[:180]}" if title else ""
    return f"Source: {final_url}{name}\n\n{text}"
