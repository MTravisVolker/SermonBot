from __future__ import annotations

from pathlib import Path

from sermonbot.transcript import load_machine, plain_text, save_corrected, to_srt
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
