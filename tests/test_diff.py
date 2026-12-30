from __future__ import annotations

from pathlib import Path

from sermonbot.diff import align_transcripts, compare_transcripts, diff_folder, diff_text
from sermonbot.paths import TRANSCRIPT_DIFF_JSON, TRANSCRIPT_DIFF_TXT
from sermonbot.resolutions import aligned_with_resolutions, overlay_resolutions, resolve_span
from sermonbot.transcript import load_corrected, load_machine, load_pass2, save_corrected, save_machine, save_pass2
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
    peace = next(block for block in blocks if block["first"] == "peace")
    assert peace["first_length"] == 1
    assert peace["second_length"] == 1
    assert peace["first_words"][0]["word"] == "peace"
    assert peace["first_words"][0]["start"] == 0.9
    assert peace["second_words"][0]["word"] == "Peace"
    assert peace["second_words"][0]["start"] == 0.9
    equal = next(block for block in blocks if block["first"] == "Grace and")
    assert [word["word"] for word in equal["first_words"]] == ["Grace", "and"]
    assert equal["first_words"][0]["start"] == 0.0
    assert equal["second_words"][1]["start"] == 0.6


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
    assert "first_words" not in peace
    assert "second_words" not in peace
    assert "first_length" not in peace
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


def _ready_folder(archive: Path) -> Path:
    folder = add_sermon(archive)
    save_machine(folder, sample_transcript())
    save_pass2(folder, second_transcript())
    return folder


def test_align_overlay_reports_resolved_and_remaining(archive: Path) -> None:
    folder = _ready_folder(archive)
    first = load_machine(folder)
    second = load_pass2(folder)
    align = align_transcripts(first, second, sermon_id="dQw4w9WgXcQ")
    overlay = overlay_resolutions(align, {"resolutions": []})
    assert overlay["difference_count"] == 2
    assert overlay["remaining_count"] == 2
    assert overlay["resolved_count"] == 0
    peace = next(block for block in align["blocks"] if block["first"] == "peace")
    resolve_span(
        folder,
        op=peace["op"],
        first_index=peace["first_index"],
        second_index=peace["second_index"],
        source="second",
        sermon_id="dQw4w9WgXcQ",
    )
    updated = aligned_with_resolutions(folder, sermon_id="dQw4w9WgXcQ")
    assert updated["remaining_count"] == 1
    assert updated["resolved_count"] == 1
    settled = next(block for block in updated["blocks"] if block["first"] == "peace")
    assert settled["resolved"] is True
    assert settled["chosen"] == "Peace"
    assert settled["source"] == "second"
    open_span = next(block for block in updated["blocks"] if block["first"] == "Paul")
    assert open_span["resolved"] is False


def test_choosing_second_pass_peace_writes_corrected_and_keeps_machine(archive: Path) -> None:
    folder = _ready_folder(archive)
    machine_before = (folder / "transcript.machine.json").read_bytes()
    pass2_before = (folder / "transcript.machine.pass2.json").read_bytes()
    align = align_transcripts(load_machine(folder), load_pass2(folder))
    peace = next(block for block in align["blocks"] if block["first"] == "peace")
    resolve_span(
        folder,
        op=peace["op"],
        first_index=peace["first_index"],
        second_index=peace["second_index"],
        source="second",
    )
    corrected = load_corrected(folder)
    assert corrected is not None
    assert corrected["segments"][0]["words"][2]["word"] == "Peace"
    assert corrected["segments"][0]["words"][2]["edited"] is True
    assert "probability" not in corrected["segments"][0]["words"][2]
    assert (folder / "transcript.machine.json").read_bytes() == machine_before
    assert (folder / "transcript.machine.pass2.json").read_bytes() == pass2_before
    assert load_machine(folder)["segments"][0]["words"][2]["word"] == "peace"


def test_choosing_first_pass_marks_resolved_without_changing_text(archive: Path) -> None:
    folder = _ready_folder(archive)
    align = align_transcripts(load_machine(folder), load_pass2(folder))
    peace = next(block for block in align["blocks"] if block["first"] == "peace")
    payload = resolve_span(
        folder,
        op=peace["op"],
        first_index=peace["first_index"],
        second_index=peace["second_index"],
        source="first",
    )
    corrected = load_corrected(folder)
    assert corrected["segments"][0]["words"][2]["word"] == "peace"
    settled = next(block for block in payload["blocks"] if block["first"] == "peace")
    assert settled["resolved"] is True
    assert settled["chosen"] == "peace"
    assert payload["remaining_count"] == 1


def _insert_transcripts() -> tuple[dict, dict]:
    first = sample_transcript()
    second = sample_transcript()
    second["kind"] = "machine-pass2"
    second["segments"][0]["words"].insert(
        2,
        {"word": "deep", "start": 0.85, "end": 0.9, "probability": 0.8},
    )
    return first, second


def _delete_transcripts() -> tuple[dict, dict]:
    first = sample_transcript()
    second = sample_transcript()
    second["kind"] = "machine-pass2"
    del second["segments"][1]["words"][0]
    return first, second


def test_custom_text_can_replace_insert_and_delete_spans(archive: Path) -> None:
    folder = add_sermon(archive)
    first, second = _insert_transcripts()
    save_machine(folder, first)
    save_pass2(folder, second)
    align = align_transcripts(load_machine(folder), load_pass2(folder))
    insert = next(block for block in align["blocks"] if block["op"] == "insert")
    resolve_span(
        folder,
        op=insert["op"],
        first_index=insert["first_index"],
        second_index=insert["second_index"],
        source="custom",
        text="quiet",
    )
    corrected = load_corrected(folder)
    words = [word["word"] for word in corrected["segments"][0]["words"]]
    assert "quiet" in words
    assert "deep" not in words

    folder = add_sermon(archive, video_id="abcdefghijk")
    first, second = _delete_transcripts()
    save_machine(folder, first)
    save_pass2(folder, second)
    align = align_transcripts(load_machine(folder), load_pass2(folder))
    delete = next(block for block in align["blocks"] if block["op"] == "delete")
    resolve_span(
        folder,
        op=delete["op"],
        first_index=delete["first_index"],
        second_index=delete["second_index"],
        source="custom",
        text="from Paul the apostle",
    )
    corrected = load_corrected(folder)
    text = " ".join(word["word"] for segment in corrected["segments"] for word in segment["words"])
    assert "from Paul the apostle" in text


def test_resolve_after_deleted_disagreement_inserts_chosen_wording(archive: Path) -> None:
    folder = _ready_folder(archive)
    machine_before = (folder / "transcript.machine.json").read_bytes()
    pass2_before = (folder / "transcript.machine.pass2.json").read_bytes()
    working = sample_transcript()
    working["segments"][1]["words"] = [working["segments"][1]["words"][0]]
    save_corrected(folder, working)
    align = align_transcripts(load_machine(folder), load_pass2(folder))
    paul = next(block for block in align["blocks"] if block["first"] == "Paul")
    resolve_span(
        folder,
        op=paul["op"],
        first_index=paul["first_index"],
        second_index=paul["second_index"],
        source="second",
    )
    corrected = load_corrected(folder)
    words = [word["word"] for segment in corrected["segments"] for word in segment["words"]]
    assert words == ["Grace", "and", "peace", "from", "Pauline"]
    inserted = corrected["segments"][1]["words"][1]
    assert inserted["word"] == "Pauline"
    assert inserted["start"] == 2.4
    assert inserted["end"] == 3.2
    assert (folder / "transcript.machine.json").read_bytes() == machine_before
    assert (folder / "transcript.machine.pass2.json").read_bytes() == pass2_before
