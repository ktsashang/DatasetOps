"""The HTTP client for an OpenAI-compatible LLM. The servers here run on this computer."""

import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from services import llm_client
from services.llm_client import HttpLLM, LLMError, LLMSettings, LLMSetupError, read_settings

KEY = "sk-very-secret-key"


@pytest.fixture
def serve():
    """Return a function that starts a server with the given POST handler."""
    servers = []

    def start(answer):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.body = self.rfile.read(int(self.headers["Content-Length"]))
                server.requests.append((self.path, dict(self.headers), self.body))
                try:
                    answer(self)
                except OSError:
                    pass  # the client left early

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads, server.block_on_close = True, False
        server.requests = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, LLMSettings(f"http://127.0.0.1:{server.server_port}/v1", "test-model", KEY)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def reply(handler, contents=b"{}", status=200, **headers):
    handler.send_response(status)
    for name, value in headers.items():
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(contents)))
    handler.end_headers()
    handler.wfile.write(contents)


def set_up(monkeypatch, url="https://llm.example/v1", model="m", key=KEY):
    for name, value in (("LLM_BASE_URL", url), ("LLM_MODEL", model), ("LLM_API_KEY", key)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize("url, model", [(None, "m"), ("https://llm.example/v1", None), ("", "m"), (None, None)])
def test_missing_settings_mean_there_is_no_llm(monkeypatch, url, model):
    set_up(monkeypatch, url, model)

    assert read_settings() is None


def test_a_local_model_needs_no_key(monkeypatch):
    set_up(monkeypatch, "http://localhost:11434/v1/", key=None)

    settings = read_settings()

    assert settings.base_url == "http://localhost:11434/v1" and settings.api_key is None


@pytest.mark.parametrize("url", [
    "https://llm.example/v1", "http://localhost:1/v1", "http://127.0.0.1:1/v1", "http://[::1]:1/v1",
])
def test_https_or_this_computer_is_accepted(monkeypatch, url):
    set_up(monkeypatch, url)

    assert read_settings().base_url == url


@pytest.mark.parametrize("url", [
    "http://llm.example/v1", "http://localhost.evil.example/v1", "http://localhost@evil.example/v1",
    "https://user:hunter2@llm.example/v1", "ftp://localhost/v1", "llm.example/v1", "https://",
    "https://llm.example/v1?key=hunter2", "http://127.0.0.1.evil.example", "http://192.168.1.5/v1", "http://[",
])
def test_unsafe_address_is_refused_without_repeating_it(monkeypatch, url):
    set_up(monkeypatch, url)

    with pytest.raises(LLMSetupError) as caught:
        read_settings()

    assert "hunter2" not in str(caught.value) and "evil" not in str(caught.value)
    assert KEY not in str(caught.value)


@pytest.mark.parametrize("key", [f"{KEY}\n", f"{KEY}é", f"{KEY} x"])
def test_unusable_key_is_refused_without_repeating_it(monkeypatch, key):
    set_up(monkeypatch, key=key)

    with pytest.raises(LLMSetupError) as caught:
        read_settings()

    assert KEY not in str(caught.value)


def test_settings_never_show_the_key():
    assert KEY not in repr(LLMSettings("https://llm.example", "m", KEY))


def test_body_is_sent_unchanged_with_the_key_in_the_header(serve):
    server, settings = serve(lambda handler: reply(handler, b'{"ok": true}'))

    assert HttpLLM(settings).complete('{"é": 1}', 5) == '{"ok": true}'

    ((path, headers, body),) = server.requests
    assert path == "/v1/chat/completions" and body == '{"é": 1}'.encode()
    assert headers["Authorization"] == f"Bearer {KEY}"


def test_redirect_is_not_followed_so_the_key_stays_here(serve):
    other, _ = serve(reply)
    server, settings = serve(lambda handler: reply(
        handler, status=307, Location=f"http://127.0.0.1:{other.server_port}/v1/chat/completions"
    ))

    with pytest.raises(LLMError, match="another address") as caught:
        HttpLLM(settings).complete("{}", 5)

    assert not caught.value.can_retry
    assert len(server.requests) == 1 and other.requests == []


@pytest.mark.parametrize("status, can_retry", [(400, False), (401, False), (429, True), (500, True), (503, True)])
def test_error_status_is_explained_without_the_answer(serve, status, can_retry):
    _, settings = serve(lambda handler: reply(handler, f"bad key {KEY}".encode(), status))

    with pytest.raises(LLMError, match=str(status)) as caught:
        HttpLLM(settings).complete("{}", 5)

    assert caught.value.can_retry is can_retry and KEY not in str(caught.value)


def test_slow_answer_times_out_even_if_it_keeps_sending(serve):
    def trickle(handler):
        handler.send_response(200)
        handler.end_headers()
        while True:
            handler.wfile.write(b" ")
            time.sleep(0.02)

    _, settings = serve(trickle)
    begin = time.monotonic()

    with pytest.raises(LLMError, match="in time") as caught:
        HttpLLM(settings).complete("{}", 0.3)

    assert caught.value.can_retry and time.monotonic() - begin < 3


def test_large_answer_is_refused(serve, monkeypatch):
    monkeypatch.setattr(llm_client, "MAX_RESPONSE_BYTES", 1000)
    _, settings = serve(lambda handler: reply(handler, b"x" * 1001))

    with pytest.raises(LLMError, match="too long"):
        HttpLLM(settings).complete("{}", 5)


def test_unreachable_server_is_explained_without_the_key(caplog):
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMError, match="reached") as caught:
        HttpLLM(LLMSettings("http://127.0.0.1:1/v1", "m", KEY)).complete("{}", 5)

    assert caught.value.can_retry
    assert KEY not in str(caught.value) and KEY not in caplog.text


def test_key_is_never_logged(serve, caplog):
    _, settings = serve(reply)

    with caplog.at_level(logging.DEBUG):
        HttpLLM(settings).complete("{}", 5)

    assert KEY not in caplog.text


def test_proxy_settings_are_ignored_so_a_proxy_never_gets_the_key(serve, monkeypatch):
    proxy, _ = serve(reply)
    server, settings = serve(reply)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")

    HttpLLM(settings).complete("{}", 5)

    assert len(server.requests) == 1 and proxy.requests == []
