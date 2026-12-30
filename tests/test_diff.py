from __future__ import annotations

from pathlib import Path

from sermonbot.diff import align_transcripts, compare_transcripts, diff_folder, diff_text
from sermonbot.paths import TRANSCRIPT_DIFF_JSON, TRANSCRIPT_DIFF_TXT
from sermonbot.transcript import save_machine, save_pass2
from tests.conftest import add_sermon, sample_transcript


def second_transcript() -> dict:
    payload = sample_transcript()
    payload["kind"] = "machine-pass2"
    payload["segments"][0]["words"][2]["word"] = "Peace"
    payload["segments"][1]["words"][1]["word"] = "Pauline"
    return payload


def test_align_transcripts_includes_equal_and_changed_blocks() -> None:
    first = sample_transcript()
    second = second_transcript()
    payload = align_transcripts(first, second, sermon_id="dQw4w9WgXcQ")
    assert payload["kind"] == "transcript-align"
    assert payload["difference_count"] == 2
    blocks = payload["blocks"]
    ops = [block["op"] for block in blocks]
    assert "equal" in ops
    equal_texts = [(block["first"], block["second"]) for block in blocks if block["op"] == "equal"]
    assert ("Grace and", "Grace and") in equal_texts
    changed = {(block["first"], block["second"]) for block in blocks if block["op"] == "replace"}
    assert ("peace", "Peace") in changed
    assert ("Paul", "Pauline") in changed


def test_compare_transcripts_lists_only_changed_spans() -> None:
    first = sample_transcript()
    second = second_transcript()
    payload = compare_transcripts(first, second, sermon_id="dQw4w9WgXcQ")
    assert payload["difference_count"] == 2
    spans = {(item["first"], item["second"]) for item in payload["differences"]}
    assert ("peace", "Peace") in spans
    assert ("Paul", "Pauline") in spans
    peace = next(item for item in payload["differences"] if item["first"] == "peace")
    assert peace["timestamp"] is not None
    assert peace["start"] == 0.9
    text = diff_text(payload)
    assert "peace" in text
    assert "Pauline" in text
    assert "Grace and" not in text


def test_diff_folder_writes_json_and_text(archive: Path) -> None:
    folder = add_sermon(archive)
    save_machine(folder, sample_transcript())
    save_pass2(folder, second_transcript())
    payload = diff_folder(folder)
    assert (folder / TRANSCRIPT_DIFF_JSON).is_file()
    assert (folder / TRANSCRIPT_DIFF_TXT).is_file()
    assert payload["difference_count"] == 2
    written = (folder / TRANSCRIPT_DIFF_TXT).read_text(encoding="utf-8")
    assert "Review only these spans" in written
