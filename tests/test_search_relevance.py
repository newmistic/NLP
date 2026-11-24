from src import web_sources
from src.tools import run
import json


def test_abstract_landing_page_does_not_claim_full_text_and_exposes_real_html_link(monkeypatch):
    abstract = '<title>A research paper</title><main><h1>Abstract</h1><p>Abstract only.</p><a href="/html/1234.56789">HTML full text</a></main>'
    full = '<title>A research paper</title><article><h1>Results</h1><p>Full research results.</p></article>'
    monkeypatch.setattr(web_sources, '_download', lambda url, timeout: (full if '/html/' in url else abstract, url, 'text/html'))
    landing = web_sources.fetch('https://arxiv.org/abs/1234.56789')
    assert 'not the full paper text' in landing
    assert 'https://arxiv.org/html/1234.56789' in landing
    assert not web_sources.has_source_text(landing)
    paper = web_sources.fetch('https://arxiv.org/html/1234.56789')
    assert 'Full research results.' in paper
    assert web_sources.has_source_text(paper)


def test_long_source_can_be_read_past_the_first_preview_without_changing_identity(monkeypatch):
    import re
    body = 'Background material. ' * 450 + 'MEASURED RESULTS AT END.'
    page = '<title>Research report</title><article>'+body+'</article>'
    url = 'https://research.example/report'
    monkeypatch.setattr(web_sources, '_download', lambda requested, timeout: (page, url, 'text/html'))
    first = run('agent:reporter', 'fetch_url', {'url': url})
    assert 'MEASURED RESULTS AT END' not in first
    offset = int(re.search(r'fetch_url offset=(\d+)', first).group(1))
    second = run('agent:reporter', 'fetch_url', {'url': url, 'offset': offset})
    assert 'MEASURED RESULTS AT END' in second
    assert 'End of page text' in second
    assert second.startswith('Source: '+url+'\nTitle: Research report')


def test_paginated_bibliographic_record_is_still_explicitly_metadata(monkeypatch):
    record = {'title': ['Long abstract'], 'abstract': 'Background. ' * 1000 + 'LAST ABSTRACT WORDS'}
    url = 'https://api.crossref.org/works/10.1234/test'
    monkeypatch.setattr(web_sources, '_download', lambda requested, timeout: (json.dumps({'message':record}), url, 'application/json'))
    result = web_sources.fetch(url, offset=6000)
    assert 'not the full article text' in result
    assert not web_sources.has_source_text(result)


def test_invalid_source_offsets_are_rejected_before_a_network_request(monkeypatch):
    monkeypatch.setattr(web_sources, '_download', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('must not fetch')))
    for offset in [-1, True, '4000']:
        assert 'offset must be' in web_sources.fetch('https://source.example/article', offset=offset)
    for limit in [0, True, 1]:
        assert 'limit must be' in web_sources.fetch('https://source.example/article', limit=limit)


def test_web_download_retries_a_transient_failure_without_disabling_tls(monkeypatch):
    import io
    import ssl
    import urllib.error
    from email.message import Message
    calls = []

    class Response(io.BytesIO):
        headers = Message()
        headers['Content-Type'] = 'text/plain; charset=utf-8'
        def geturl(self):
            return 'https://source.example/article'

    def open_url(request, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise urllib.error.URLError(ssl.SSLEOFError('transient EOF'))
        return Response(b'Actual source text')

    monkeypatch.setattr(web_sources.urllib.request, 'urlopen', open_url)
    monkeypatch.setattr(web_sources.time, 'sleep', lambda _: None)
    assert web_sources._download('https://source.example/article', 8)[0] == 'Actual source text'
    assert len(calls) == 2
    assert all('context' not in call and 0 < call['timeout'] <= 8 for call in calls)


def test_web_download_does_not_retry_a_forbidden_source(monkeypatch):
    import urllib.error
    import pytest
    calls = []
    def open_url(request, **kwargs):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 403, 'Forbidden', {}, None)
    monkeypatch.setattr(web_sources.urllib.request, 'urlopen', open_url)
    with pytest.raises(urllib.error.HTTPError):
        web_sources._download('https://source.example/article', 8)
    assert len(calls) == 1


def test_irrelevant_search_links_do_not_count_as_evidence_candidates(monkeypatch):
    html = '<a class="result__a" href="https://unrelated.example/garbage">Unrelated travel page</a>'
    rss = '<rss><channel><item><title>HKUST AI announcement</title><link>https://hkust.edu.hk/news/ai</link></item></channel></rss>'
    calls = []

    def download(url, timeout):
        calls.append(url)
        return (html if 'duckduckgo' in url else rss), url, 'text/html'

    monkeypatch.setattr(web_sources, '_download', download)
    output = run('agent:reporter', 'search', {'query': 'HKUST AI'})
    assert len(calls) == 2
    assert 'hkust.edu.hk/news/ai' in output
    assert 'unrelated.example' not in output


def test_all_off_topic_results_are_reported_as_unusable(monkeypatch):
    rss = '<rss><channel><item><title>Travel page</title><link>https://unrelated.example/</link></item></channel></rss>'
    monkeypatch.setattr(web_sources, '_download', lambda url, timeout: (rss, url, 'text/xml'))
    assert web_sources.search('HKUST AI').startswith('No usable search results.')


def test_shared_fetch_tool_preserves_source_identity_and_discovery_links(monkeypatch):
    page = '<title>Community events</title><main><h1>Recent events</h1><a href="/news/library-open">New community library opens this week</a></main>'
    monkeypatch.setattr(web_sources, '_download', lambda url, timeout: (page, url, 'text/html'))
    output = run('agent:reporter', 'fetch_url', {'url': 'https://council.example/news'})
    assert 'Source: https://council.example/news' in output
    assert 'Title: Community events' in output
    assert ('New community library opens this week', 'https://council.example/news/library-open') in web_sources.discovery_links(output)


def test_single_letter_and_common_domain_parts_do_not_make_a_result_relevant():
    links = [('The letter S', 'https://www.example.com/alphabet/s')]
    assert web_sources._relevant_links(links, 'S&P 500 ETF performance') == []


def test_explicit_site_filter_excludes_unrelated_hosts_with_matching_titles():
    links = [('Marine research opens', 'https://news.university.example/opening'),
             ('Marine research opens', 'https://university.example.attacker.test/opening')]
    assert web_sources._relevant_links(links, 'marine research site:university.example') == links[:1]


def test_failed_web_search_can_discover_scholarly_records_without_claiming_full_text(monkeypatch):
    def download(url, timeout):
        if 'api.crossref.org' in url:
            return json.dumps({'message': {'items': [{'title': ['Community library research'],
                                                       'DOI': '10.1234/library'}]}}), url, 'application/json'
        return '<rss><channel/></rss>', url, 'text/xml'

    monkeypatch.setattr(web_sources, '_download', download)
    output = run('agent:reporter', 'search', {'query': 'community library research'})
    assert ('Community library research', 'https://api.crossref.org/works/10.1234%2Flibrary') in web_sources.discovery_links(output)
    assert 'Scholarly metadata fallback' in output


def test_bibliographic_fetch_exposes_abstract_and_publisher_url_as_metadata(monkeypatch):
    record = {'title': ['Community library research'], 'DOI': '10.1234/library',
              'URL': 'https://doi.org/10.1234/library', 'abstract': '<jats:p>Study limitations.</jats:p>'}
    monkeypatch.setattr(web_sources, '_download', lambda url, timeout: (
        json.dumps({'message': record}), url, 'application/json'))
    output = run('agent:reporter', 'fetch_url', {'url': 'https://api.crossref.org/works/10.1234%2Flibrary'})
    assert 'Study limitations.' in output and 'https://doi.org/10.1234/library' in output
    assert 'not the full article text' in output
    assert not web_sources.has_source_text(output)


def test_generic_ai_and_year_matches_do_not_hide_missing_specific_results():
    links = [('What is AI? Updated in 2026', 'https://example.org/ai')]
    assert web_sources._relevant_links(links, 'AI writing detector reliability research 2026') == []
    assert web_sources._relevant_links(links, 'AI') == links


def test_one_shared_word_in_a_long_query_does_not_mask_search_failure():
    links = [('English dubbed playlist', 'https://unrelated.example/english'),
             ('Text detector accuracy on non-native English writers', 'https://journal.example/detector-study')]
    query = 'AI text detector accuracy peer-reviewed study false positives non-native English writers'
    assert web_sources._relevant_links(links, query) == links[1:]
