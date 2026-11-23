from src import web_sources
from src.tools import run
import json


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
