from __future__ import annotations

import threading
import time
from pathlib import Path

from sermonbot.audio import prepare_folder
from sermonbot.cli import build_parser
from sermonbot.transcribe import (
    read_pass_transcribe_status,
    read_transcribe_status,
    transcribe_archive,
    transcribe_folder,
    write_transcribe_status,
)
from sermonbot.transcript import load_machine, load_pass2, save_machine
from tests.conftest import add_sermon, sample_transcript


def test_second_pass_explicit_cuda_overrides_cpu_first_transcript(archive: Path) -> None:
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
    captured: dict[str, str | None] = {}

    def fake_second_pass(audio_path, **kwargs):
        captured["device"] = kwargs.get("device")
        captured["compute_type"] = kwargs.get("compute_type")
        payload = sample_transcript(kwargs["sermon_id"])
        payload["settings"] = {
            "model": kwargs["model_name"],
            "language": kwargs["language"],
            "device": kwargs.get("device"),
            "compute_type": kwargs.get("compute_type"),
            "vad_filter": kwargs.get("vad_filter", True),
            "word_timestamps": kwargs.get("word_timestamps", True),
        }
        payload["kind"] = "machine-pass2"
        payload["pass"] = 2
        return payload

    transcribe_folder(
        folder,
        device="cuda",
        transcribe_fn=fake_second_pass,
        pass_number=2,
    )
    assert captured["device"] == "cuda"
    assert captured["compute_type"] == "float16"


def test_second_pass_archive_picks_up_late_first_transcript(archive: Path) -> None:
    ready = add_sermon(archive, video_id="ready00000001", title="Ready", with_transcript=True)
    pending = add_sermon(archive, video_id="pending000001", title="Pending")
    prepare_folder(ready)
    prepare_folder(pending)
    save_machine(ready, sample_transcript("ready00000001"))

    gate = threading.Event()
    started = threading.Event()
    release = threading.Event()

    def fake_second_pass(audio_path, **kwargs):
        started.set()
        gate.wait(timeout=5)
        payload = sample_transcript(kwargs["sermon_id"])
        payload["settings"] = {
            "model": "large-v3",
            "language": "en",
            "device": "cuda",
            "compute_type": "float16",
            "vad_filter": True,
            "word_timestamps": True,
        }
        payload["kind"] = "machine-pass2"
        payload["pass"] = 2
        return payload

    def run_second_pass() -> None:
        transcribe_archive(
            archive,
            pass_number=2,
            device="cuda",
            transcribe_fn=fake_second_pass,
            verbose=False,
        )

    worker = threading.Thread(target=run_second_pass)
    worker.start()
    try:
        assert started.wait(timeout=5)
        save_machine(pending, sample_transcript("pending000001"))
        release.set()
        gate.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        release.set()
        gate.set()
        worker.join(timeout=5)

    from sermonbot.transcript import load_pass2

    assert load_pass2(ready) is not None
    assert load_pass2(pending) is not None


def test_second_pass_waits_for_first_transcript_while_cpu_pass_runs(archive: Path) -> None:
    ready = add_sermon(archive, video_id="ready00000001", title="Ready", with_transcript=True)
    pending = add_sermon(archive, video_id="pending000001", title="Pending")
    prepare_folder(ready)
    prepare_folder(pending)
    save_machine(ready, sample_transcript("ready00000001"))
    write_transcribe_status(
        archive,
        {
            "status": "running",
            "pass_number": 1,
            "model": "large-v3",
            "device": "cpu",
            "sermon_id": "pending000001",
            "title": "Pending",
            "index": 1,
            "total": 1,
            "audio_position": 0,
            "duration": 4,
            "last_message": "CPU first pass",
        },
    )

    ready_done = threading.Event()

    def fake_second_pass(audio_path, **kwargs):
        payload = sample_transcript(kwargs["sermon_id"])
        payload["settings"] = {
            "model": "large-v3",
            "language": "en",
            "device": "cuda",
            "compute_type": "float16",
            "vad_filter": True,
            "word_timestamps": True,
        }
        payload["kind"] = "machine-pass2"
        payload["pass"] = 2
        if kwargs["sermon_id"] == "ready00000001":
            ready_done.set()
        return payload

    worker = threading.Thread(
        target=lambda: transcribe_archive(
            archive,
            pass_number=2,
            device="cuda",
            transcribe_fn=fake_second_pass,
            verbose=False,
        )
    )
    worker.start()
    try:
        assert ready_done.wait(timeout=5)
        time.sleep(1.5)
        assert worker.is_alive(), "second pass exited before the CPU first pass finished"
        save_machine(pending, sample_transcript("pending000001"))
        write_transcribe_status(
            archive,
            {
                "status": "done",
                "pass_number": 1,
                "model": "large-v3",
                "device": "cpu",
                "sermon_id": "pending000001",
                "title": "Pending",
                "index": 1,
                "total": 1,
                "audio_position": None,
                "duration": None,
                "last_message": "CPU first pass finished",
            },
        )
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        write_transcribe_status(
            archive,
            {
                "status": "done",
                "pass_number": 1,
                "last_message": "CPU first pass finished",
            },
        )
        worker.join(timeout=5)

    from sermonbot.transcript import load_pass2

    assert load_pass2(ready) is not None
    assert load_pass2(pending) is not None


def test_read_transcribe_status_reports_both_running_passes(archive: Path) -> None:
    write_transcribe_status(
        archive,
        {
            "status": "running",
            "pass_number": 1,
            "model": "large-v3",
            "device": "cpu",
            "sermon_id": "cpu0000000001",
            "title": "CPU pass",
            "index": 2,
            "total": 5,
            "audio_position": 10,
            "duration": 100,
            "last_message": "pass 1",
        },
    )
    write_transcribe_status(
        archive,
        {
            "status": "running",
            "pass_number": 2,
            "model": "large-v3",
            "device": "cuda",
            "sermon_id": "cuda00000001",
            "title": "GPU pass",
            "index": 1,
            "total": 3,
            "audio_position": 20,
            "duration": 200,
            "last_message": "pass 2",
        },
    )
    payload = read_transcribe_status(archive)
    assert payload["status"] == "running"
    assert payload["passes"]["1"]["device"] == "cpu"
    assert payload["passes"]["2"]["device"] == "cuda"
    assert payload["passes"]["1"]["sermon_id"] == "cpu0000000001"
    assert payload["passes"]["2"]["sermon_id"] == "cuda00000001"


def test_cli_accepts_cpu_first_pass_and_cuda_second_pass() -> None:
    parser = build_parser()
    first = parser.parse_args(["transcribe", "--device", "cpu"])
    second = parser.parse_args(["transcribe", "--second-pass", "--device", "cuda"])
    assert first.device == "cpu"
    assert first.second_pass is False
    assert first.sermon_id is None
    assert second.device == "cuda"
    assert second.second_pass is True
    assert second.sermon_id is None


def test_cpu_first_pass_and_cuda_second_pass_run_together(archive: Path) -> None:
    first_folder = add_sermon(archive, video_id="together000001", title="Together one")
    second_folder = add_sermon(archive, video_id="together000002", title="Together two")
    prepare_folder(first_folder)
    prepare_folder(second_folder)
    devices: dict[int, list[str]] = {1: [], 2: []}
    first_started = threading.Event()
    release_first = threading.Event()

    def fake_transcribe(audio_path, **kwargs):
        devices[int(kwargs["pass_number"])].append(str(kwargs["device"]))
        if kwargs["pass_number"] == 1 and kwargs["sermon_id"] == "together000001":
            first_started.set()
            release_first.wait(timeout=5)
        payload = sample_transcript(kwargs["sermon_id"])
        payload["settings"] = {
            "model": kwargs["model_name"],
            "language": kwargs["language"],
            "device": kwargs["device"],
            "compute_type": kwargs["compute_type"],
            "vad_filter": True,
            "word_timestamps": True,
        }
        if kwargs["pass_number"] == 2:
            payload["kind"] = "machine-pass2"
            payload["pass"] = 2
        return payload

    cpu_worker = threading.Thread(
        target=lambda: transcribe_archive(
            archive,
            pass_number=1,
            device="cpu",
            transcribe_fn=fake_transcribe,
            verbose=False,
        )
    )
    gpu_worker = threading.Thread(
        target=lambda: transcribe_archive(
            archive,
            pass_number=2,
            device="cuda",
            transcribe_fn=fake_transcribe,
            verbose=False,
        )
    )
    cpu_worker.start()
    try:
        assert first_started.wait(timeout=5)
        assert read_pass_transcribe_status(archive, 1)["status"] == "running"
        gpu_worker.start()
        deadline = time.time() + 5
        while time.time() < deadline:
            if read_pass_transcribe_status(archive, 2)["status"] == "running":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("CUDA second pass did not start while the CPU first pass was running")
        release_first.set()
        cpu_worker.join(timeout=10)
        gpu_worker.join(timeout=10)
        assert not cpu_worker.is_alive()
        assert not gpu_worker.is_alive()
    finally:
        release_first.set()
        cpu_worker.join(timeout=5)
        gpu_worker.join(timeout=5)

    assert devices[1] == ["cpu", "cpu"]
    assert devices[2] == ["cuda", "cuda"]
    for folder in (first_folder, second_folder):
        first = load_machine(folder)
        second = load_pass2(folder)
        assert first is not None
        assert second is not None
        assert first["settings"]["device"] == "cpu"
        assert second["settings"]["device"] == "cuda"