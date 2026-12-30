from __future__ import annotations

from pathlib import Path

from sermonbot.audio import prepare_folder
from sermonbot.paths import MACHINE_PASS2_TRANSCRIPT, MACHINE_TRANSCRIPT
from sermonbot.transcribe import transcribe_folder
from sermonbot.transcript import load_machine, load_pass2, save_machine
from tests.conftest import add_sermon, sample_transcript


def fake_second_pass(audio_path, **kwargs):
    payload = sample_transcript(kwargs["sermon_id"])
    payload["segments"][0]["words"][2]["word"] = "Peace"
    payload["model"] = kwargs["model_name"]
    payload["language"] = kwargs["language"]
    payload["settings"] = {
        "model": kwargs["model_name"],
        "language": kwargs["language"],
        "device": kwargs.get("device") or "cpu",
        "compute_type": kwargs.get("compute_type") or "int8",
        "vad_filter": kwargs.get("vad_filter", True),
        "word_timestamps": kwargs.get("word_timestamps", True),
    }
    payload["kind"] = "machine-pass2"
    payload["pass"] = 2
    return payload


def test_second_pass_keeps_first_transcript_and_writes_pass2(archive: Path) -> None:
    folder = add_sermon(archive, with_transcript=True)
    prepare_folder(folder)
    first = sample_transcript()
    first["settings"] = {
        "model": "large-v3",
        "language": "en",
        "device": "cpu",
        "compute_type": "int8",
        "vad_filter": True,
        "word_timestamps": True,
    }
    save_machine(folder, first)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()

    saved = transcribe_folder(
        folder,
        model_name="tiny",
        language="fr",
        device="cpu",
        compute_type="int8",
        transcribe_fn=fake_second_pass,
        pass_number=2,
    )

    assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
    assert (folder / MACHINE_PASS2_TRANSCRIPT).is_file()
    assert saved["kind"] == "machine-pass2"
    assert saved["pass"] == 2
    assert saved["model"] == "large-v3"
    assert saved["language"] == "en"
    assert saved["segments"][0]["words"][2]["word"] == "Peace"
    machine = load_machine(folder)
    assert machine["segments"][0]["words"][2]["word"] == "peace"
    pass2 = load_pass2(folder)
    assert pass2 is not None
    assert pass2["segments"][0]["words"][2]["word"] == "Peace"

    again = transcribe_folder(folder, transcribe_fn=fake_second_pass, pass_number=2)
    assert again["segments"][0]["words"][2]["word"] == "Peace"
    assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
