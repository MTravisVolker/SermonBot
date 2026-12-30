from __future__ import annotations

from pathlib import Path

from sermonbot.paths import MACHINE_PASS2_TRANSCRIPT, MACHINE_TRANSCRIPT, TRANSCRIPT_TXT
from sermonbot.transcript import load_corrected, load_machine, plain_text, save_corrected, save_pass2, to_srt
from tests.conftest import add_sermon, sample_transcript


def test_exports_from_machine_and_corrected(archive: Path) -> None:
    folder = add_sermon(archive, with_transcript=True)
    machine = load_machine(folder)
    text = plain_text(machine)
    srt = to_srt(machine)
    assert "Grace and peace" in text
    assert "00:00:00,000 --> 00:00:01,800" in srt

    corrected = sample_transcript()
    corrected["segments"][1]["words"][1]["word"] = "Pauline"
    corrected["segments"][1]["words"][1]["edited"] = True
    save_corrected(folder, corrected)
    exported = (folder / "transcript.txt").read_text(encoding="utf-8")
    assert "Pauline" in exported
    assert load_machine(folder)["segments"][1]["words"][1]["word"] == "Paul"


def _word_timings(transcript: dict) -> list[tuple[str, float, float]]:
    return [
        (word["word"], word["start"], word["end"])
        for segment in transcript["segments"]
        for word in segment["words"]
    ]


def _ready_for_corrected_save(archive: Path) -> Path:
    folder = add_sermon(archive, with_transcript=True)
    second = sample_transcript()
    second["kind"] = "machine-pass2"
    save_pass2(folder, second)
    return folder


def test_save_corrected_one_word_removed_keeps_timestamps_and_machine_files(archive: Path) -> None:
    folder = _ready_for_corrected_save(archive)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    pass2_before = (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes()
    original = sample_transcript()
    remaining = [item for item in _word_timings(original) if item[0] != "and"]

    corrected = sample_transcript()
    del corrected["segments"][0]["words"][1]
    save_corrected(folder, corrected)

    saved = load_corrected(folder)
    assert saved is not None
    assert _word_timings(saved) == remaining
    exported = (folder / TRANSCRIPT_TXT).read_text(encoding="utf-8")
    assert exported == "Grace peace\n\nfrom Paul\n"
    assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
    assert (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes() == pass2_before


def test_save_corrected_word_run_removed_keeps_timestamps_and_machine_files(archive: Path) -> None:
    folder = _ready_for_corrected_save(archive)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    pass2_before = (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes()
    original = sample_transcript()
    remaining = [item for item in _word_timings(original) if item[0] not in {"and", "peace"}]

    corrected = sample_transcript()
    del corrected["segments"][0]["words"][1:3]
    save_corrected(folder, corrected)

    saved = load_corrected(folder)
    assert saved is not None
    assert _word_timings(saved) == remaining
    exported = (folder / TRANSCRIPT_TXT).read_text(encoding="utf-8")
    assert exported == "Grace\n\nfrom Paul\n"
    assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
    assert (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes() == pass2_before
