"""Every provider is called once against a small local server. No request leaves the machine."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from support_agent import config, llm

WORDS = {"role": "assistant", "content": "hello"}
CHAT = {
    "id": "1", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": WORDS}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}  # fmt: skip
CLAUDE = {
    "id": "1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
    "stop_sequence": None, "content": [{"type": "text", "text": "hello"}],
    "usage": {"input_tokens": 3, "output_tokens": 1},
}  # fmt: skip
OLLAMA = {
    "model": "m", "created_at": "2027-01-01T00:00:00Z", "done": True, "done_reason": "stop",
    "message": WORDS, "prompt_eval_count": 3, "eval_count": 1,
}  # fmt: skip


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, body))
            reply = {"/v1/messages": CLAUDE, "/api/chat": OLLAMA}.get(self.path, CHAT)
            data = json.dumps(reply).encode() + b"\n"
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", seen
    http.shutdown()


@pytest.mark.parametrize(
    ("provider", "variable", "suffix", "path"),
    [
        ("ollama", "OLLAMA_HOST", "", "/api/chat"),
        ("openai", "OPENAI_BASE_URL", "/v1", "/v1/chat/completions"),
        ("anthropic", "ANTHROPIC_BASE_URL", "", "/v1/messages"),
    ],
)
def test_provider(server, monkeypatch, provider, variable, suffix, path):
    url, seen = server
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "LLM_MODEL", "some-model")
    monkeypatch.setenv(variable, url + suffix)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm.model.cache_clear()
    assert llm.model().invoke("hi").text == "hello"
    llm.model.cache_clear()
    assert seen[0][0] == path
    assert seen[0][1]["model"] == "some-model"
