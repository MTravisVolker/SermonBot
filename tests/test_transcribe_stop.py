from __future__ import annotations

import signal
import threading
import time
from pathlib import Path

from sermonbot.audio import prepare_folder
from sermonbot.cli import main
from sermonbot.paths import MACHINE_TRANSCRIPT
from sermonbot.transcribe import (
    TranscribeStop,
    read_transcribe_status,
    request_transcribe_stop,
    stop_path,
    transcribe_archive,
    transcribe_stop_requested,
    write_transcribe_status,
)
from sermonbot.transcript import load_machine, load_pass2, save_machine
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
    payload["audio_name"] = Path(audio_path).name
    return payload


def _two_prepared(archive: Path) -> tuple[Path, Path]:
    first = add_sermon(archive, video_id="stopstop001", title="First Sermon", upload_date="2026-03-15")
    second = add_sermon(archive, video_id="stopstop002", title="Second Sermon", upload_date="2026-03-16")
    prepare_folder(first)
    prepare_folder(second)
    return first, second


def test_stop_file_finishes_current_sermon_then_skips_the_next(archive: Path) -> None:
    first, second = _two_prepared(archive)
    started = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def fake(audio_path, **kwargs):
        seen.append(kwargs["sermon_id"])
        started.set()
        assert release.wait(timeout=5)
        return _fake_transcript(audio_path, **kwargs)

    result: dict[str, object] = {}

    def run() -> None:
        result["batch"] = transcribe_archive(
            archive,
            device="cpu",
            transcribe_fn=fake,
            verbose=False,
        )

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(timeout=5)
        request_transcribe_stop(archive, 1)
        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        release.set()
        worker.join(timeout=5)

    batch = result["batch"]
    assert getattr(batch, "stopped") is True
    assert seen == ["stopstop001"]
    assert (first / MACHINE_TRANSCRIPT).is_file()
    assert load_machine(second) is None
    assert not transcribe_stop_requested(archive, 1)


def test_stop_request_updates_live_status_during_the_current_sermon(archive: Path) -> None:
    first, second = _two_prepared(archive)
    started = threading.Event()
    stop_seen = threading.Event()
    progressed = threading.Event()
    hold = threading.Event()
    seen: list[str] = []

    def fake(audio_path, **kwargs):
        seen.append(kwargs["sermon_id"])
        on_progress = kwargs.get("on_progress")
        if on_progress:
            on_progress(1.0, 4.0)
        started.set()
        assert stop_seen.wait(timeout=5)
        if on_progress:
            on_progress(2.0, 4.0)
        progressed.set()
        assert hold.wait(timeout=5)
        return _fake_transcript(audio_path, **kwargs)

    result: dict[str, object] = {}

    def run() -> None:
        result["batch"] = transcribe_archive(
            archive,
            device="cpu",
            transcribe_fn=fake,
            verbose=False,
        )

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(timeout=5)
        request_transcribe_stop(archive, 1)
        stop_seen.set()
        assert progressed.wait(timeout=5)
        deadline = time.time() + 5
        payload = read_transcribe_status(archive)
        while time.time() < deadline and not str(payload.get("last_message") or "").startswith(
            "Stop requested"
        ):
            time.sleep(0.05)
            payload = read_transcribe_status(archive)
        assert str(payload.get("last_message") or "").startswith("Stop requested for pass 1")
        hold.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        stop_seen.set()
        hold.set()
        worker.join(timeout=5)

    batch = result["batch"]
    assert getattr(batch, "stopped") is True
    assert seen == ["stopstop001"]
    assert load_machine(first) is not None
    assert load_machine(second) is None


def test_stop_request_for_pass_one_does_not_stop_pass_two(archive: Path) -> None:
    first, second = _two_prepared(archive)
    save_machine(first, sample_transcript("stopstop001"))
    save_machine(second, sample_transcript("stopstop002"))
    request_transcribe_stop(archive, 1)

    batch = transcribe_archive(
        archive,
        pass_number=2,
        device="cpu",
        transcribe_fn=_fake_transcript,
        verbose=False,
    )

    assert batch.stopped is False
    assert load_pass2(first) is not None
    assert load_pass2(second) is not None
    assert transcribe_stop_requested(archive, 1)


def test_leftover_stop_file_is_cleared_when_a_new_run_starts(archive: Path) -> None:
    first, second = _two_prepared(archive)
    request_transcribe_stop(archive, 1)

    batch = transcribe_archive(
        archive,
        device="cpu",
        transcribe_fn=_fake_transcript,
        verbose=False,
    )

    assert batch.stopped is False
    assert load_machine(first) is not None
    assert load_machine(second) is not None
    assert not stop_path(archive, 1).exists()


def test_second_pass_wait_honors_stop_request(archive: Path) -> None:
    pending = add_sermon(archive, video_id="stopstop003", title="Pending", upload_date="2026-03-17")
    prepare_folder(pending)
    write_transcribe_status(
        archive,
        {
            "status": "running",
            "pass_number": 1,
            "model": "large-v3",
            "device": "cpu",
            "sermon_id": "stopstop003",
            "title": "Pending",
            "index": 1,
            "total": 1,
            "audio_position": 0,
            "duration": 4,
            "last_message": "CPU first pass",
        },
    )
    result: dict[str, object] = {}

    def run() -> None:
        result["batch"] = transcribe_archive(
            archive,
            pass_number=2,
            device="cpu",
            transcribe_fn=_fake_transcript,
            verbose=False,
        )

    worker = threading.Thread(target=run)
    worker.start()
    try:
        time.sleep(0.3)
        assert worker.is_alive()
        request_transcribe_stop(archive, 2)
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        request_transcribe_stop(archive, 2)
        worker.join(timeout=5)

    batch = result["batch"]
    assert getattr(batch, "stopped") is True
    assert load_pass2(pending) is None


def test_cli_stop_writes_request_for_the_running_pass(archive: Path, capsys) -> None:
    write_transcribe_status(
        archive,
        {
            "status": "running",
            "pass_number": 1,
            "model": "large-v3",
            "device": "cpu",
            "sermon_id": "stopstop001",
            "title": "First Sermon",
            "index": 1,
            "total": 2,
            "audio_position": 1,
            "duration": 4,
            "last_message": "Transcribing",
        },
    )

    assert main(["transcribe", "--stop", "--archive", str(archive)]) == 0
    captured = capsys.readouterr()
    assert "Stop requested for pass 1" in captured.out
    assert transcribe_stop_requested(archive, 1)
    assert not transcribe_stop_requested(archive, 2)

    assert main(["transcribe", "--stop", "--second-pass", "--archive", str(archive)]) == 1
    captured = capsys.readouterr()
    assert "No second-pass transcription is running." in captured.err


def test_first_ctrl_c_requests_stop_and_second_ctrl_c_aborts(archive: Path) -> None:
    stop = TranscribeStop(archive, 1, verbose=False)
    previous = signal.getsignal(signal.SIGINT)
    stop.install()
    try:
        stop._handle_sigint(signal.SIGINT, None)
        assert stop.should_stop()
        assert transcribe_stop_requested(archive, 1)
        try:
            stop._handle_sigint(signal.SIGINT, None)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("second Ctrl+C should abort")
    finally:
        stop.restore()
        signal.signal(signal.SIGINT, previous)
