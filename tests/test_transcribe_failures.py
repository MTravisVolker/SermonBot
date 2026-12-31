from __future__ import annotations

from pathlib import Path

from sermonbot.audio import prepare_folder
from sermonbot.cli import main
from sermonbot.paths import AUDIO_ASR, MACHINE_PASS2_TRANSCRIPT, MACHINE_TRANSCRIPT, find_sermon_folder
from sermonbot.pipeline import run_remaining_steps
from sermonbot.transcribe import transcribe_archive
from sermonbot.transcript import load_machine, save_machine
from tests.conftest import add_sermon, sample_transcript


def _fake_transcript(audio_path, **kwargs):
    payload = sample_transcript(kwargs["sermon_id"])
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
    if kwargs.get("pass_number") == 2:
        payload["kind"] = "machine-pass2"
        payload["pass"] = 2
        payload["segments"][0]["words"][2]["word"] = "Peace"
    payload["audio_name"] = Path(audio_path).name
    return payload


def _two_prepared(archive: Path) -> tuple[Path, Path]:
    first = add_sermon(archive, video_id="failfail001", title="Broken Sermon", upload_date="2026-03-15")
    second = add_sermon(archive, video_id="okokokok001", title="Working Sermon", upload_date="2026-03-16")
    prepare_folder(first)
    prepare_folder(second)
    return first, second


def test_one_sermon_error_does_not_stop_later_transcribe_archive(archive: Path) -> None:
    first, second = _two_prepared(archive)
    seen: list[str] = []

    def flaky(audio_path, **kwargs):
        sermon_id = kwargs["sermon_id"]
        seen.append(sermon_id)
        if sermon_id == "failfail001":
            raise RuntimeError("CUDA runtime error")
        return _fake_transcript(audio_path, **kwargs)

    batch = transcribe_archive(
        archive,
        model_name="tiny",
        device="cpu",
        transcribe_fn=flaky,
        verbose=False,
    )

    assert "okokokok001" in seen
    assert [item["id"] for item in batch.results] == ["okokokok001"]
    assert [item["id"] for item in batch.failures] == ["failfail001"]
    assert not (first / MACHINE_TRANSCRIPT).exists()
    assert (second / MACHINE_TRANSCRIPT).is_file()
    assert load_machine(second) is not None


def test_retryable_failure_is_attempted_three_times_then_next_sermon_runs(
    archive: Path, capsys
) -> None:
    first, second = _two_prepared(archive)
    attempts: dict[str, int] = {"failfail001": 0, "okokokok001": 0}

    def flaky(audio_path, **kwargs):
        sermon_id = kwargs["sermon_id"]
        attempts[sermon_id] = attempts.get(sermon_id, 0) + 1
        if sermon_id == "failfail001":
            raise RuntimeError("temporary GPU write error")
        return _fake_transcript(audio_path, **kwargs)

    batch = transcribe_archive(
        archive,
        model_name="tiny",
        device="cpu",
        transcribe_fn=flaky,
        verbose=True,
    )
    output = capsys.readouterr().out

    assert attempts["failfail001"] == 3
    assert attempts["okokokok001"] == 1
    assert [item["id"] for item in batch.results] == ["okokokok001"]
    assert batch.failures[0]["id"] == "failfail001"
    assert batch.failures[0]["attempts"] == 3
    assert not (first / MACHINE_TRANSCRIPT).exists()
    assert (second / MACHINE_TRANSCRIPT).is_file()
    assert "Attempt 1 of 3 failed for Broken Sermon (failfail001)" in output
    assert "Retrying Broken Sermon (failfail001), attempt 2 of 3" in output
    assert "Retrying Broken Sermon (failfail001), attempt 3 of 3" in output
    assert "Skipping Broken Sermon (failfail001) after 3 failed attempts" in output
    assert "Working Sermon" in output
    assert "1 succeeded" in output
    assert "Broken Sermon" in output


def test_missing_prepared_file_is_not_retried_three_times(archive: Path, monkeypatch, capsys) -> None:
    missing = add_sermon(archive, video_id="failfail001", title="Unprepared Sermon", upload_date="2026-03-15")
    ready = add_sermon(archive, video_id="okokokok001", title="Working Sermon", upload_date="2026-03-16")
    prepare_folder(ready)
    assert not (missing / AUDIO_ASR).exists()

    folder_calls: list[str] = []
    from sermonbot import transcribe as transcribe_mod

    real_transcribe_folder = transcribe_mod.transcribe_folder

    def counting_transcribe_folder(folder, **kwargs):
        folder_calls.append(folder.name)
        return real_transcribe_folder(folder, **kwargs)

    monkeypatch.setattr(transcribe_mod, "transcribe_folder", counting_transcribe_folder)

    transcribe_calls: list[str] = []

    def fake(audio_path, **kwargs):
        transcribe_calls.append(kwargs["sermon_id"])
        return _fake_transcript(audio_path, **kwargs)

    batch = transcribe_archive(
        archive,
        model_name="tiny",
        device="cpu",
        transcribe_fn=fake,
        verbose=True,
    )
    output = capsys.readouterr().out

    missing_calls = [name for name in folder_calls if name.endswith("failfail001")]
    assert missing_calls == ["2026-03-15_failfail001"]
    assert transcribe_calls == ["okokokok001"]
    assert [item["id"] for item in batch.failures] == ["failfail001"]
    assert batch.failures[0]["retryable"] is False
    assert batch.failures[0]["attempts"] == 1
    assert (ready / MACHINE_TRANSCRIPT).is_file()
    assert "Retrying Unprepared Sermon" not in output
    assert "Skipping Unprepared Sermon (failfail001)" in output
    assert "audio.asr.flac" in output


def test_cli_transcribe_exits_nonzero_after_finishing_failed_batch(archive: Path, capsys, monkeypatch) -> None:
    _two_prepared(archive)

    def flaky(audio_path, **kwargs):
        if kwargs["sermon_id"] == "failfail001":
            raise RuntimeError("CUDA runtime error")
        return _fake_transcript(audio_path, **kwargs)

    monkeypatch.setattr("sermonbot.transcribe.detect_device", lambda requested=None: "cpu")
    monkeypatch.setattr(
        "sermonbot.cli.transcribe_archive",
        lambda *args, **kwargs: transcribe_archive(*args, transcribe_fn=flaky, **kwargs),
    )
    code = main(["transcribe", "--archive", str(archive), "--device", "cpu", "--model", "tiny"])
    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert code == 1
    assert "Transcribed okokokok001" in output
    assert "1 succeeded" in output
    assert "Broken Sermon" in output
    assert find_sermon_folder(archive, "okokokok001") is not None
    assert (find_sermon_folder(archive, "okokokok001") / MACHINE_TRANSCRIPT).is_file()


def test_second_pass_failure_does_not_stop_later_sermons(archive: Path) -> None:
    first, second = _two_prepared(archive)
    save_machine(first, sample_transcript("failfail001"))
    save_machine(second, sample_transcript("okokokok001"))
    first_bytes = (first / MACHINE_TRANSCRIPT).read_bytes()
    attempts = {"failfail001": 0}

    def flaky(audio_path, **kwargs):
        sermon_id = kwargs["sermon_id"]
        if sermon_id == "failfail001":
            attempts["failfail001"] += 1
            raise RuntimeError("CUDA runtime error")
        return _fake_transcript(audio_path, **kwargs)

    batch = transcribe_archive(
        archive,
        model_name="tiny",
        device="cpu",
        transcribe_fn=flaky,
        pass_number=2,
        verbose=False,
    )

    assert attempts["failfail001"] == 3
    assert [item["id"] for item in batch.results] == ["okokokok001"]
    assert (first / MACHINE_TRANSCRIPT).read_bytes() == first_bytes
    assert not (first / MACHINE_PASS2_TRANSCRIPT).exists()
    assert (second / MACHINE_PASS2_TRANSCRIPT).is_file()


def test_failed_force_retry_does_not_overwrite_successful_transcript(archive: Path) -> None:
    folder = add_sermon(archive, video_id="failfail001", title="Broken Sermon")
    prepare_folder(folder)
    save_machine(folder, sample_transcript("failfail001"))
    before = (folder / MACHINE_TRANSCRIPT).read_bytes()

    def always_fail(audio_path, **kwargs):
        raise RuntimeError("CUDA runtime error")

    batch = transcribe_archive(
        archive,
        model_name="tiny",
        device="cpu",
        force=True,
        transcribe_fn=always_fail,
        verbose=False,
    )

    assert batch.failures
    assert (folder / MACHINE_TRANSCRIPT).read_bytes() == before


def test_remaining_steps_retries_transcription_then_runs_later_sermons(archive: Path) -> None:
    first, second = _two_prepared(archive)
    attempts: dict[str, int] = {"failfail001": 0, "okokokok001": 0}

    def flaky(audio_path, **kwargs):
        sermon_id = kwargs["sermon_id"]
        attempts[sermon_id] = attempts.get(sermon_id, 0) + 1
        if sermon_id == "failfail001":
            raise RuntimeError("fake transcription failed")
        return _fake_transcript(audio_path, **kwargs)

    messages: list[str] = []

    def progress(event: dict) -> None:
        message = str(event.get("message") or "")
        if message:
            messages.append(message)

    outcome = run_remaining_steps(
        archive,
        video_ids=["failfail001", "okokokok001"],
        transcribe_fn=flaky,
        device="cpu",
        progress=progress,
    )

    assert attempts["failfail001"] == 3
    assert attempts["okokokok001"] >= 1
    assert outcome["status"] == "error"
    assert any(item["id"] == "okokokok001" and item["status"] == "done" for item in outcome["results"])
    assert any(item["id"] == "failfail001" and item["status"] == "error" for item in outcome["results"])
    assert not (first / MACHINE_TRANSCRIPT).exists()
    assert (second / MACHINE_TRANSCRIPT).is_file()
    assert (second / MACHINE_PASS2_TRANSCRIPT).is_file()
    joined = "\n".join(messages)
    assert "Retrying Broken Sermon (failfail001), attempt 2 of 3" in joined
    assert "Retrying Broken Sermon (failfail001), attempt 3 of 3" in joined
    assert "Skipping Broken Sermon (failfail001) after 3 failed attempts" in joined
    assert "Working Sermon" in joined
