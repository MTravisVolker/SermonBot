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
    SYSTEM_PROMPT,
    HttpChatClient,
    ReportError,
    analyze_transcript,
    default_client,
    llm_settings,
    report_folder,
    transcript_chunks,
)
from sermonbot.transcript import save_machine
from tests.conftest import add_sermon, sample_transcript


class FakeClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0
        self.messages: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        self.messages.append(messages)
        assert messages[0]["role"] == "system"
        assert "How does this sermon speak about men" in messages[0]["content"]
        return json.dumps(self.payload)


class RoutingClient:
    def __init__(self, first_pass: dict, final_pass: dict) -> None:
        self.first_pass = first_pass
        self.final_pass = final_pass
        self.user_messages: list[str] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        user = messages[1]["content"]
        self.user_messages.append(user)
        if user.startswith("This is the final review of the whole sermon"):
            return json.dumps(self.final_pass)
        return json.dumps(self.first_pass)


def analysis_response() -> dict:
    return {
        "men_language": [
            {
                "quote": "Grace and peace",
                "note": "The model reads this as addressing the hearers, including men.",
                "hostile_or_belittling": False,
                "why": "The greeting names no group and does not mock or blame men.",
            },
            {
                "quote": "this quote is not in the sermon",
                "note": "Invented quote that must be dropped.",
                "hostile_or_belittling": True,
                "why": "Invented wording.",
            },
        ],
        "doctrine_claims": [
            {
                "quote": "from Paul",
                "claim": "The model thinks this attribution needs a Bible check.",
                "bible_passages": ["Romans 1:1"],
                "passage_text": "Paul, a servant of Christ Jesus, called to be an apostle",
                "note": "Model suggestion only.",
            }
        ],
        "rebukes": [
            {
                "quote": "Grace and peace",
                "addressee": "the congregation",
                "addressee_group": "both",
                "kind": "admonishment",
                "note": "The model treats the greeting as an admonition.",
            }
        ],
        "summary": {
            "men_hostile_count": 99,
            "doctrine_concern_count": 99,
            "rebuke_men": 99,
            "rebuke_women": 99,
            "rebuke_both": 99,
            "rebuke_unspecified": 99,
            "note": "The model suggests the greeting and the attribution are the main notes.",
        },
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


def long_transcript() -> dict:
    segments = []
    start = 0.0
    for index in range(12):
        words = []
        cursor = start
        tokens = [f"s{index}w{offset}" for offset in range(4)]
        if index == 5:
            tokens = ["Brothers", "I", "rebuke", "you"]
        for token in tokens:
            words.append({"word": token, "start": cursor, "end": cursor + 0.4, "probability": 0.9})
            cursor += 0.5
        text = " ".join(tokens)
        segments.append(
            {
                "id": index,
                "start": start,
                "end": cursor,
                "text": text,
                "words": words,
            }
        )
        start = cursor + 0.2
    return {
        "version": 1,
        "kind": "machine",
        "sermon_id": "dQw4w9WgXcQ",
        "model": "large-v3",
        "language": "en",
        "duration": start,
        "segments": segments,
    }


def test_report_writes_files_from_fake_api_and_drops_invented_quotes(archive: Path) -> None:
    folder = add_sermon(archive, with_transcript=True)
    save_machine(folder, sample_transcript())
    client = FakeClient(analysis_response())
    payload = report_folder(folder, client=client, llm_model="grok-4.7")

    assert client.calls == 2
    assert client.messages[0][1]["content"].startswith("Transcript chunk 1 of 1")
    assert client.messages[1][1]["content"].startswith("This is the final review of the whole sermon")
    assert "Full transcript:" in client.messages[1][1]["content"]
    assert "Grace and peace" in client.messages[1][1]["content"]
    assert (folder / REPORT_JSON).is_file()
    assert (folder / REPORT_MD).is_file()
    assert payload["disclaimer"].startswith("These notes are model suggestions")
    assert [item["quote"] for item in payload["men_language"]] == ["Grace and peace"]
    assert payload["men_language"][0]["start"] == 0.0
    assert payload["men_language"][0]["why"].startswith("The greeting names no group")
    assert payload["doctrine_claims"][0]["bible_passages"] == ["Romans 1:1"]
    assert payload["doctrine_claims"][0]["passage_text"].startswith("Paul, a servant")
    assert payload["rebukes"][0]["addressee_group"] == "both"
    assert payload["rebukes"][0]["kind"] == "admonishment"
    assert payload["rebuke_counts"]["both"] == 1
    assert payload["summary"]["men_hostile_count"] == 0
    assert payload["summary"]["doctrine_concern_count"] == 1
    assert payload["summary"]["rebuke_both"] == 1
    assert payload["summary"]["rebuke_men"] == 0
    assert "main notes" in payload["summary"]["note"]
    assert any(item["quote"] == "this quote is not in the sermon" for item in payload["rejected"])

    markdown = (folder / REPORT_MD).read_text(encoding="utf-8")
    assert "model suggestions with quotes, not settled findings" in markdown
    assert "Grace and peace" in markdown
    assert "Romans 1:1" in markdown
    assert "Passage text named by the model" in markdown
    assert "Why: The greeting names no group" in markdown
    assert "admonishment" in markdown
    assert "Counts below come from the verified quotes" in markdown
    assert "Hostile or belittling notes about men: 0" in markdown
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


def test_transcript_chunks_overlap_keeps_boundary_sentences() -> None:
    transcript = long_transcript()
    chunks = transcript_chunks(transcript, limit=90, overlap=50)
    assert len(chunks) > 1
    joined = "\n".join(chunks)
    assert "Brothers I rebuke you" in joined
    shared_any = False
    for left, right in zip(chunks, chunks[1:]):
        left_lines = set(left.splitlines())
        right_lines = set(right.splitlines())
        shared = left_lines & right_lines
        assert shared, "neighboring chunks should share overlapping transcript lines"
        shared_any = True
        left_tail = left.splitlines()[-1]
        assert left_tail in right
    assert shared_any
    boundary_chunks = [chunk for chunk in chunks if "Brothers I rebuke you" in chunk]
    assert boundary_chunks
    assert any("s4w0" in chunk or "s6w0" in chunk for chunk in boundary_chunks)


def test_final_whole_sermon_pass_is_saved_instead_of_chunk_merge() -> None:
    transcript = long_transcript()
    first_pass = {
        "men_language": [
            {
                "quote": "s0w0 s0w1",
                "note": "First-pass note that only made sense in isolation.",
                "hostile_or_belittling": True,
                "why": "Out of context.",
            }
        ],
        "doctrine_claims": [],
        "rebukes": [
            {
                "quote": "Brothers I rebuke you",
                "addressee": "brothers",
                "addressee_group": "men",
                "kind": "rebuke",
                "note": "The speaker rebukes the brothers.",
            }
        ],
        "summary": {
            "men_hostile_count": 4,
            "doctrine_concern_count": 0,
            "rebuke_men": 4,
            "rebuke_women": 0,
            "rebuke_both": 0,
            "rebuke_unspecified": 0,
            "note": "First-pass summary that should not be saved as the report.",
        },
    }
    final_pass = {
        "men_language": [],
        "doctrine_claims": [],
        "rebukes": [
            {
                "quote": "Brothers I rebuke you",
                "addressee": "brothers",
                "addressee_group": "unspecified",
                "kind": "rebuke",
                "note": "Read as a whole, the transcript does not clearly mark the group as men.",
            },
            {
                "quote": "invented final-pass quote",
                "addressee": "men",
                "addressee_group": "men",
                "kind": "rebuke",
                "note": "Must be dropped.",
            },
        ],
        "summary": {
            "men_hostile_count": 50,
            "doctrine_concern_count": 50,
            "rebuke_men": 50,
            "rebuke_women": 0,
            "rebuke_both": 0,
            "rebuke_unspecified": 50,
            "note": "Whole-sermon suggestion after dropping the isolated first-pass note.",
        },
    }
    client = RoutingClient(first_pass, final_pass)
    analysis = analyze_transcript(
        transcript,
        client,
        chunk_chars=90,
        overlap_chars=50,
        max_request_chars=10_000,
    )

    first_messages = [text for text in client.user_messages if text.startswith("Transcript chunk")]
    final_messages = [text for text in client.user_messages if text.startswith("This is the final review")]
    assert len(first_messages) > 1
    assert len(final_messages) == 1
    assert "Full transcript:" in final_messages[0]
    assert "s0w0" in final_messages[0]
    assert "Brothers I rebuke you" in final_messages[0]
    assert analysis["men_language"] == []
    assert [item["quote"] for item in analysis["rebukes"]] == ["Brothers I rebuke you"]
    assert analysis["rebukes"][0]["addressee_group"] == "unspecified"
    assert analysis["summary"]["rebuke_unspecified"] == 1
    assert analysis["summary"]["rebuke_men"] == 0
    assert analysis["summary"]["men_hostile_count"] == 0
    assert "Whole-sermon suggestion" in analysis["summary"]["note"]
    assert any(item["quote"] == "invented final-pass quote" for item in analysis["rejected"])
    assert SYSTEM_PROMPT.startswith("You are reviewing one sermon transcript.")


def test_final_pass_uses_whole_sermon_packet_when_transcript_does_not_fit() -> None:
    transcript = long_transcript()
    first_pass = {
        "men_language": [],
        "doctrine_claims": [],
        "rebukes": [
            {
                "quote": "Brothers I rebuke you",
                "addressee": "brothers",
                "addressee_group": "unspecified",
                "kind": "rebuke",
                "note": "Candidate from a chunk.",
            }
        ],
        "summary": {"note": "Chunk note."},
    }
    final_pass = {
        "men_language": [],
        "doctrine_claims": [],
        "rebukes": [
            {
                "quote": "Brothers I rebuke you",
                "addressee": "brothers",
                "addressee_group": "unspecified",
                "kind": "rebuke",
                "note": "Kept after reading the surrounding transcript.",
            }
        ],
        "summary": {"note": "Packet review of the whole sermon."},
    }
    client = RoutingClient(first_pass, final_pass)
    analysis = analyze_transcript(
        transcript,
        client,
        chunk_chars=90,
        overlap_chars=50,
        max_request_chars=200,
    )
    final_messages = [text for text in client.user_messages if text.startswith("This is the final review")]
    assert len(final_messages) == 1
    packet = final_messages[0]
    assert "does not fit in this request" in packet
    assert "Ordered chunk notes:" in packet
    assert "Verified quotes with timestamps" in packet
    assert "surrounding transcript:" in packet
    assert "Brothers I rebuke you" in packet
    assert "Full transcript:" not in packet
    assert analysis["rebukes"][0]["note"].startswith("Kept after reading")
    assert analysis["summary"]["note"] == "Packet review of the whole sermon."
    assert analysis["summary"]["rebuke_unspecified"] == 1
