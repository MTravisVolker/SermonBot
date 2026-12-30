from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sermonbot.cli import main
from sermonbot.paths import REPORT_JSON, REPORT_MD
from sermonbot.report import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    HttpChatClient,
    ReportError,
    default_client,
    llm_settings,
    report_folder,
)
from sermonbot.transcript import save_machine
from tests.conftest import add_sermon, sample_transcript


class FakeClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        assert messages[0]["role"] == "system"
        return json.dumps(self.payload)


def analysis_response() -> dict:
    return {
        "men_language": [
            {
                "quote": "Grace and peace",
                "note": "The model reads this as addressing the hearers, including men.",
                "hostile_or_belittling": False,
            },
            {
                "quote": "this quote is not in the sermon",
                "note": "Invented quote that must be dropped.",
                "hostile_or_belittling": True,
            },
        ],
        "doctrine_claims": [
            {
                "quote": "from Paul",
                "claim": "The model thinks this attribution needs a Bible check.",
                "bible_passages": ["Romans 1:1"],
                "note": "Model suggestion only.",
            }
        ],
        "rebukes": [
            {
                "quote": "Grace and peace",
                "addressee": "the congregation",
                "addressee_group": "both",
                "note": "The model treats the greeting as an admonition.",
            }
        ],
    }


def grok_chat_response(content: dict) -> dict:
    return {
        "id": "chatcmpl-fake-grok",
        "object": "chat.completion",
        "model": "grok-4.7",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content)},
                "finish_reason": "stop",
            }
        ],
    }


def clear_report_env(monkeypatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("SERMONBOT_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SERMONBOT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("SERMONBOT_LLM_MODEL", raising=False)


def test_report_writes_files_from_fake_api_and_drops_invented_quotes(archive: Path) -> None:
    folder = add_sermon(archive, with_transcript=True)
    save_machine(folder, sample_transcript())
    client = FakeClient(analysis_response())
    payload = report_folder(folder, client=client, llm_model="grok-4.7")

    assert client.calls == 1
    assert (folder / REPORT_JSON).is_file()
    assert (folder / REPORT_MD).is_file()
    assert payload["disclaimer"].startswith("These notes are model suggestions")
    assert [item["quote"] for item in payload["men_language"]] == ["Grace and peace"]
    assert payload["men_language"][0]["start"] == 0.0
    assert payload["doctrine_claims"][0]["bible_passages"] == ["Romans 1:1"]
    assert payload["rebukes"][0]["addressee_group"] == "both"
    assert payload["rebuke_counts"]["both"] == 1
    assert any(item["quote"] == "this quote is not in the sermon" for item in payload["rejected"])

    markdown = (folder / REPORT_MD).read_text(encoding="utf-8")
    assert "model suggestions with quotes, not settled findings" in markdown
    assert "Grace and peace" in markdown
    assert "Romans 1:1" in markdown
    assert "this quote is not in the sermon" in markdown
    assert "confession" not in markdown.lower() or "not a ruling from a confession" in markdown


def test_report_defaults_to_grok_and_prefers_xai_key(monkeypatch) -> None:
    clear_report_env(monkeypatch)
    monkeypatch.setenv("SERMONBOT_LLM_API_KEY", "fallback-key-not-real")
    monkeypatch.setenv("XAI_API_KEY", "xai-key-not-real")
    settings = llm_settings()
    assert settings["api_key"] == "xai-key-not-real"
    assert settings["base_url"] == "https://api.grok.com/v1"
    assert settings["model"] == "grok-4.7"
    assert DEFAULT_BASE_URL == "https://api.grok.com/v1"
    assert DEFAULT_MODEL == "grok-4.7"
    client = default_client()
    assert client.base_url == "https://api.grok.com/v1"
    assert client.model == "grok-4.7"


def test_report_accepts_sermonbot_key_when_xai_key_is_absent(monkeypatch) -> None:
    clear_report_env(monkeypatch)
    monkeypatch.setenv("SERMONBOT_LLM_API_KEY", "fallback-key-not-real")
    settings = llm_settings()
    assert settings["api_key"] == "fallback-key-not-real"
    assert settings["base_url"] == DEFAULT_BASE_URL
    assert settings["model"] == DEFAULT_MODEL


def test_report_honors_optional_base_url_and_model_overrides(monkeypatch) -> None:
    clear_report_env(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "xai-key-not-real")
    monkeypatch.setenv("SERMONBOT_LLM_BASE_URL", "https://api.x.ai/v1")
    monkeypatch.setenv("SERMONBOT_LLM_MODEL", "grok-4.6")
    settings = llm_settings()
    assert settings["base_url"] == "https://api.x.ai/v1"
    assert settings["model"] == "grok-4.6"


def test_http_client_reads_fake_grok_chat_response() -> None:
    captured: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            captured["path"] = self.path
            captured["authorization"] = self.headers.get("Authorization") or ""
            captured["body"] = body.decode("utf-8")
            payload = json.dumps(grok_chat_response(analysis_response())).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        client = HttpChatClient(
            api_key="xai-key-not-real",
            base_url=f"http://{host}:{port}/v1",
            model="grok-4.7",
        )
        content = client.complete([{"role": "user", "content": "Analyze this sermon."}])
        parsed = json.loads(content)
        assert parsed["doctrine_claims"][0]["bible_passages"] == ["Romans 1:1"]
        assert captured["path"] == "/v1/chat/completions"
        assert captured["authorization"] == "Bearer xai-key-not-real"
        request = json.loads(captured["body"])
        assert request["model"] == "grok-4.7"
    finally:
        server.shutdown()
        server.server_close()


def test_report_without_api_key_fails_clearly(archive: Path, monkeypatch, capsys) -> None:
    add_sermon(archive, with_transcript=True)
    clear_report_env(monkeypatch)
    code = main(["report", "dQw4w9WgXcQ", "--archive", str(archive)])
    captured = capsys.readouterr()
    assert code == 1
    assert "XAI_API_KEY is not set" in captured.err
    assert "xai-key" not in captured.err
    assert "fallback-key" not in captured.err


def test_report_folder_requires_key_when_using_default_client(archive: Path, monkeypatch) -> None:
    folder = add_sermon(archive, with_transcript=True)
    clear_report_env(monkeypatch)
    with pytest.raises(ReportError, match="XAI_API_KEY is not set"):
        report_folder(folder)
