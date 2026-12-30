from __future__ import annotations

import json
from pathlib import Path

import pytest

from sermonbot.cli import main
from sermonbot.paths import REPORT_JSON, REPORT_MD
from sermonbot.report import ReportError, report_folder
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


def test_report_writes_files_from_fake_api_and_drops_invented_quotes(archive: Path) -> None:
    folder = add_sermon(archive, with_transcript=True)
    save_machine(folder, sample_transcript())
    client = FakeClient(analysis_response())
    payload = report_folder(folder, client=client, llm_model="fake-model")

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


def test_report_without_api_key_fails_clearly(archive: Path, monkeypatch, capsys) -> None:
    add_sermon(archive, with_transcript=True)
    monkeypatch.delenv("SERMONBOT_LLM_API_KEY", raising=False)
    code = main(["report", "dQw4w9WgXcQ", "--archive", str(archive)])
    captured = capsys.readouterr()
    assert code == 1
    assert "SERMONBOT_LLM_API_KEY is not set" in captured.err


def test_report_folder_requires_key_when_using_default_client(archive: Path, monkeypatch) -> None:
    folder = add_sermon(archive, with_transcript=True)
    monkeypatch.delenv("SERMONBOT_LLM_API_KEY", raising=False)
    with pytest.raises(ReportError, match="SERMONBOT_LLM_API_KEY is not set"):
        report_folder(folder)
