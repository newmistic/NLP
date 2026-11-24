"""Retrieve search result links and readable source pages for the web tools."""

from __future__ import annotations

import html
import json
import re
import ssl
import time
import urllib.error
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
_METADATA_NOTE = "Bibliographic metadata, not the full article text."
_ABSTRACT_NOTE = 'Abstract and bibliographic landing page; not the full paper text.'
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
    deadline = time.monotonic() + timeout
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=max(.1, deadline - time.monotonic())) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                body = response.read(_MAX_PAGE_BYTES)
                try:
                    decoded = body.decode(charset, errors="replace")
                except LookupError:
                    decoded = body.decode("utf-8", errors="replace")
                return decoded, response.geturl(), response.headers.get_content_type()
        except (OSError, urllib.error.URLError) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            transient = (isinstance(reason, (TimeoutError, ConnectionError, ssl.SSLEOFError))
                         or isinstance(exc, urllib.error.HTTPError) and exc.code in {429, 502, 503, 504})
            remaining = deadline - time.monotonic()
            if not transient or attempt == 2 or remaining <= .3:
                raise
            time.sleep(min(.25 * (attempt + 1), remaining / 2))
    raise OSError('Source request did not complete')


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
    return (output.startswith("Source: ") and _PAGE_LINKS not in output and _METADATA_NOTE not in output
            and _ABSTRACT_NOTE not in output
            and bool(output.partition("\n\n")[2].strip()))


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


def _article_preview(text: str, offset: int = 0, limit: int = ARTICLE_TEXT_LIMIT) -> str:
    if offset >= len(text):
        return f'[End of page text: {len(text)} characters; no text at offset {offset}.]'
    if len(text) - offset <= limit:
        return text[offset:] + ('\n\n[End of page text.]' if offset else '')
    prefix = text[offset:offset + limit - 110]
    next_offset = offset + len(prefix)
    notice = f'[Page text continues beyond this preview. Continue with fetch_url offset={next_offset}.]\n'
    return notice + prefix


def _relevant_links(links: list[tuple[str, str]], query: str) -> list[tuple[str, str]]:
    def words(value):
        return {word.rstrip('s') if len(word) > 4 else word
                for word in re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]{2}', value.casefold()) if len(word) > 1}

    domain_pattern = r'(?<!\S)site:([a-z0-9.-]+)'
    domains = re.findall(domain_pattern, query.casefold())
    if domains:
        links = [(title, url) for title, url in links
                 if any((host := urllib.parse.urlsplit(url).hostname or '') == domain
                        or host.endswith('.' + domain) for domain in domains)]
    terms = words(re.sub(domain_pattern, '', query.casefold())) - {'the', 'and', 'for', 'with', 'site', 'official', 'new', 'search',
                            'http', 'https', 'www', 'com', 'org', 'edu', 'html'}
    specific = {term for term in terms
                if term not in {'ai', 'research', 'news', 'latest', 'recent', 'study', 'studie', 'paper'}
                and not re.fullmatch(r'20\d{2}', term)}
    if specific:
        terms = specific
    # A single common word in a long query is not enough to establish relevance.
    # Site-restricted and short queries can still match a single specific term.
    minimum = 1 if domains else min(3, max(1, (len(terms) + 2) // 3))
    return [(title, url) for title, url in links
            if not terms or len(terms & words(title + ' ' + url)) >= minimum]


def search(query: str) -> str:
    if not query.strip():
        return "Missing a search query"
    errors = []
    try:
        url = f"{_SEARCH_HTML}?{urllib.parse.urlencode({'q': query.strip()})}"
        page, base, _ = _download(url, timeout=8)
        parser = _Links(base, "result__a")
        parser.feed(page)
        results = _result_lines(_relevant_links(parser.links, query))
        if results:
            return "Search results:\n" + results
        errors.append("DuckDuckGo returned no readable result links")
    except (OSError, ValueError) as exc:
        errors.append(f"DuckDuckGo: {exc}")
    try:
        parameters = urllib.parse.urlencode({"q": query.strip(), "format": "rss", "setlang": "en", "mkt": "en-US"})
        page, _, _ = _download(f"{_SEARCH_RSS}?{parameters}", timeout=8)
        feeds = ElementTree.fromstring(page).findall("./channel/item")
        results = _result_lines(_relevant_links([
            (_plain(item.findtext("title", "")), url)
            for item in feeds
            if _http_url(url := item.findtext("link", "").strip())
        ], query))
        if results:
            return "Search results:\n" + results
        errors.append("Bing returned no result links")
    except (OSError, ValueError, ElementTree.ParseError) as exc:
        errors.append(f"Bing: {exc}")
    if not re.search(r'(?<!\S)site:', query, re.I):
        try:
            parameters = urllib.parse.urlencode({'query.bibliographic': query.strip(), 'rows': 5,
                                                 'select': 'title,DOI'})
            page, _, _ = _download('https://api.crossref.org/works?' + parameters, timeout=8)
            items = json.loads(page)['message']['items']
            links = []
            for item in items:
                titles, doi = item.get('title'), item.get('DOI')
                if isinstance(titles, list) and titles and isinstance(titles[0], str) and isinstance(doi, str):
                    links.append((_plain(titles[0]), 'https://api.crossref.org/works/'
                                  + urllib.parse.quote(doi, safe='')))
            results = _result_lines(_relevant_links(links, query))
            if results:
                return ('Search results:\n' + results
                        + '\nScholarly metadata fallback. Open records to check dates, abstracts and publisher links; '
                          'metadata does not establish that a full paper was read or peer-reviewed.')
            errors.append('Crossref returned no relevant records')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f'Crossref: {exc}')
    return "No usable search results. " + ". ".join(errors)


def fetch(url: str, *, offset: int = 0, limit: int = ARTICLE_TEXT_LIMIT) -> str:
    if not url.strip():
        return "Missing a URL"
    if not _http_url(url.strip()):
        return "URL must start with http:// or https://"
    if type(offset) is not int or offset < 0:
        return 'fetch_url offset must be a non-negative integer'
    if type(limit) is not int or limit < 256:
        return 'fetch_url limit must be an integer of at least 256 characters'
    limit = min(limit, ARTICLE_TEXT_LIMIT)
    try:
        page, final_url, media_type = _download(url.strip(), timeout=15)
    except (OSError, ValueError) as exc:
        return f"Fetch failed: {exc}"
    if media_type == 'application/json' and urllib.parse.urlsplit(final_url).hostname == 'api.crossref.org':
        try:
            record = json.loads(page)['message']
            fields = {key: record[key] for key in ('title', 'DOI', 'URL', 'type', 'published',
                       'container-title', 'publisher', 'abstract', 'link', 'relation', 'update-to') if key in record}
            if not fields:
                return 'Page had no readable metadata'
            if isinstance(fields.get('abstract'), str):
                fields['abstract'] = _plain(fields['abstract'])
            text = json.dumps(fields, ensure_ascii=False, indent=2)
            return f'Source: {final_url}\n\n{_METADATA_NOTE}\n{_article_preview(text, offset, limit)}'
        except (ValueError, KeyError, TypeError):
            return 'Fetch failed: invalid bibliographic metadata'
    if media_type == "text/plain":
        text = " ".join(page.split())
        return f"Source: {final_url}\n\n{_article_preview(text, offset, limit)}" if text else "Page had no readable text"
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
        if offset:
            return 'Fetch failed: this is a discovery index; follow its article links rather than paginating it'
        text = text[:1600] + _PAGE_LINKS + (candidates or "No candidate pages found.")
    else:
        text = _article_preview(text, offset, limit)
    name = f"\nTitle: {title[:180]}" if title else ""
    parts = urllib.parse.urlsplit(final_url)
    if parts.hostname in {'arxiv.org', 'www.arxiv.org', 'export.arxiv.org'} and parts.path.startswith('/abs/'):
        name += '\n' + _ABSTRACT_NOTE
        html_links = _result_lines([(label, link) for label, link in parser.links
                                    if 'html' in label.casefold()], budget=1000)
        if html_links:
            name += '\nHTML full-text links actually present on this page:\n' + html_links
    return f"Source: {final_url}{name}\n\n{text}"
