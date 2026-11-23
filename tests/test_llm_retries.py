import io
import json
import ssl
import threading
import time
import urllib.error

import pytest

from src import llm


class Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __iter__(self):
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        yield b'data: [DONE]\n'


def test_whitespace_only_json_response_is_an_empty_model_reply(monkeypatch):
    class Blank(Response):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"   "}}]}\n'
            yield b'data: [DONE]\n'
    monkeypatch.setattr(llm.urllib.request, 'urlopen', lambda *a, **kw: Blank())
    with pytest.raises(llm.LLMError, match='empty content'):
        llm.complete([])


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(llm, "_override", None)
    monkeypatch.setattr(llm, "_active", lambda: ("test", "test-key", "http://local.test", "test"))
    monkeypatch.setattr(llm.time, "sleep", lambda duration: None)


def test_eof_before_response_is_retried(monkeypatch):
    calls = []

    def open_request(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError(ssl.SSLEOFError(8, "unexpected EOF"))
        return Response()

    monkeypatch.setattr(llm.urllib.request, "urlopen", open_request)
    assert llm.complete([]) == "ok"
    assert len(calls) == 3


@pytest.mark.parametrize('label,base,budget,json_mode', [
    ('DeepSeek', 'https://api.deepseek.com', 12000, True),
    ('HKGAI', 'https://api1.hkgai.net/v1', 4096, False),
    ('DeepSeek', 'https://compatible.example', 4096, False),
])
def test_provider_requests_bound_output_and_keep_json_mode(monkeypatch, label, base, budget, json_mode):
    monkeypatch.setattr(llm, '_active', lambda: (label, 'unused', base, 'test'))
    bodies = []

    def opened(request, **kwargs):
        bodies.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(llm.urllib.request, 'urlopen', opened)
    assert ''.join(llm.iter_content([], json_response=True)) == 'ok'
    assert bodies[0]['max_tokens'] == budget
    assert (bodies[0].get('response_format') == {'type': 'json_object'}) is json_mode


def test_retry_limit_is_three_total_attempts(monkeypatch):
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError(ConnectionResetError("reset"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", unavailable)
    with pytest.raises(llm.LLMError):
        llm.complete([])
    assert len(calls) == 3


def test_partial_stream_is_never_replayed(monkeypatch):
    class Partial(Response):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
            raise urllib.error.URLError(ConnectionResetError("reset"))

    calls = []
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **kw: calls.append(1) or Partial())
    stream = llm.iter_content([])
    assert next(stream) == "partial"
    with pytest.raises(llm.LLMError):
        next(stream)
    assert len(calls) == 1


@pytest.mark.parametrize("code, attempts", [(401, 1), (429, 3), (503, 3)])
def test_only_transient_http_errors_are_retried(monkeypatch, code, attempts):
    calls = []

    def failed(*args, **kwargs):
        calls.append(1)
        raise urllib.error.HTTPError("http://local.test", code, "failure", {}, io.BytesIO(b"failed"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", failed)
    with pytest.raises(llm.LLMError):
        llm.complete([])
    assert len(calls) == attempts


def test_certificate_failure_is_not_retried(monkeypatch):
    calls = []

    def failed(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "invalid certificate"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", failed)
    with pytest.raises(llm.LLMError):
        llm.complete([])
    assert len(calls) == 1


def test_heartbeat_stream_cannot_extend_the_total_deadline(monkeypatch):
    class Heartbeats(Response):
        def __init__(self):
            self.closed = threading.Event()

        def close(self):
            self.closed.set()

        def __iter__(self):
            while not self.closed.wait(0.005):
                yield b': heartbeat\n'

    response = Heartbeats()
    monkeypatch.setattr(llm, "REQUEST_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **kw: response)
    started = time.monotonic()
    with pytest.raises(llm.LLMError, match="total time limit"):
        llm.complete([])
    assert response.closed.is_set()
    assert time.monotonic() - started < 1


def test_real_chunked_heartbeat_connection_stops_without_http_cleanup_crash(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    finished = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            try:
                while not finished.wait(0.005):
                    chunk = b': heartbeat\n'
                    self.wfile.write(f'{len(chunk):x}\r\n'.encode() + chunk + b'\r\n')
                    self.wfile.flush()
            except OSError:
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setattr(llm, '_active', lambda: ('test', 'unused', f'http://127.0.0.1:{server.server_port}', 'test'))
    monkeypatch.setattr(llm, 'REQUEST_TIMEOUT_SECONDS', 0.1)
    try:
        with pytest.raises(llm.LLMError, match='total time limit'):
            llm.complete([])
    finally:
        finished.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
