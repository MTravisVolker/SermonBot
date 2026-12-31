from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sermonbot.audio import prepare_folder
from sermonbot.cli import main
from sermonbot.editor_server import make_server
from sermonbot.transcribe import (
    STATUS_IO_ATTEMPTS,
    read_transcribe_status,
    status_path,
    transcribe_archive,
    write_transcribe_status,
)
from sermonbot.transcript import load_machine
from tests.conftest import add_sermon, sample_transcript
from tests.test_editor import fetch, start_server


class FakeWord:
    def __init__(self, word: str, start: float, end: float, probability: float) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class FakeSegment:
    def __init__(self, start: float, end: float, text: str, words: list[FakeWord]) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.words = words
        self.avg_logprob = -0.2


class FakeInfo:
    duration = 4.0
    language = "en"
    language_probability = 0.99


def fake_segments() -> list[FakeSegment]:
    return [
        FakeSegment(
            0.0,
            2.0,
            "Grace and peace",
            [
                FakeWord("Grace", 0.0, 0.6, 0.97),
                FakeWord("and", 0.6, 0.9, 0.99),
                FakeWord("peace", 0.9, 1.8, 0.62),
            ],
        ),
        FakeSegment(
            2.0,
            4.0,
            "from Paul",
            [
                FakeWord("from", 2.0, 2.4, 0.91),
                FakeWord("Paul", 2.4, 3.2, 0.55),
            ],
        ),
    ]


class FakeModel:
    def __init__(
        self,
        gate: threading.Event | None = None,
        started: threading.Event | None = None,
        mid: threading.Event | None = None,
        hold: threading.Event | None = None,
    ) -> None:
        self.gate = gate
        self.started = started
        self.mid = mid
        self.hold = hold

    def transcribe(self, path, **kwargs):
        started = self.started
        gate = self.gate
        mid = self.mid
        hold = self.hold

        def generate():
            if started is not None:
                started.set()
            if gate is not None:
                gate.wait(timeout=5)
            segments = fake_segments()
            yield segments[0]
            if mid is not None:
                mid.set()
            if hold is not None:
                hold.wait(timeout=5)
            yield segments[1]

        return generate(), FakeInfo()


def test_cli_fake_transcription_prints_sermon_and_progress(archive: Path, capsys, monkeypatch) -> None:
    folder = add_sermon(archive, title="Moving Forward (week 4)")
    prepare_folder(folder)
    monkeypatch.setattr("sermonbot.transcribe.load_model", lambda *args, **kwargs: FakeModel())
    monkeypatch.setattr("sermonbot.transcribe.detect_device", lambda requested=None: "cpu")

    code = main(["transcribe", "--archive", str(archive), "--device", "cpu", "--model", "tiny"])
    captured = capsys.readouterr()
    output = captured.out

    assert code == 0
    assert "Transcribing 1 sermon(s) with tiny on cpu, pass 1" in output
    assert "Transcribing 1/1  Moving Forward (week 4) (dQw4w9WgXcQ)" in output
    assert "pass 1" in output
    assert "00:02 / 00:04" in output or "0:02 / 0:04" in output
    assert "00:04 / 00:04" in output or "0:04 / 0:04" in output
    assert "Finished Moving Forward (week 4) (dQw4w9WgXcQ): 2 segments" in output
    assert "Transcribed dQw4w9WgXcQ with tiny (2 segments)" in output

    status = json.loads(status_path(archive).read_text(encoding="utf-8"))
    assert status["status"] == "done"
    assert status["pass_number"] == 1
    assert status["model"] == "tiny"
    assert status["device"] == "cpu"


def test_status_file_tracks_current_sermon_and_audio_progress(archive: Path, monkeypatch) -> None:
    folder = add_sermon(archive, title="Grace and Peace")
    prepare_folder(folder)
    started = threading.Event()
    gate = threading.Event()
    mid = threading.Event()
    hold = threading.Event()
    monkeypatch.setattr(
        "sermonbot.transcribe.load_model",
        lambda *args, **kwargs: FakeModel(gate=gate, started=started, mid=mid, hold=hold),
    )
    monkeypatch.setattr("sermonbot.transcribe.detect_device", lambda requested=None: "cpu")

    def run() -> None:
        transcribe_archive(archive, model_name="tiny", device="cpu", verbose=False)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert started.wait(timeout=5)
        deadline = time.time() + 5
        payload = read_transcribe_status(archive)
        while time.time() < deadline and payload.get("sermon_id") != "dQw4w9WgXcQ":
            time.sleep(0.05)
            payload = read_transcribe_status(archive)
        assert payload["status"] == "running"
        assert payload["sermon_id"] == "dQw4w9WgXcQ"
        assert payload["title"] == "Grace and Peace"
        assert payload["index"] == 1
        assert payload["total"] == 1
        assert payload["pass_number"] == 1
        gate.set()
        assert mid.wait(timeout=5)
        deadline = time.time() + 5
        payload = read_transcribe_status(archive)
        while time.time() < deadline and float(payload.get("audio_position") or 0) < 2:
            time.sleep(0.05)
            payload = read_transcribe_status(archive)
        assert payload["status"] == "running"
        assert payload["audio_position"] == 2.0
        assert payload["duration"] == 4.0
        assert "Grace and Peace" in payload["last_message"]
        hold.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        gate.set()
        hold.set()
        worker.join(timeout=5)

    done = json.loads(status_path(archive).read_text(encoding="utf-8"))
    assert done["status"] == "done"
    assert "1 succeeded" in done["last_message"]


def test_status_endpoint_idle_and_active_payload(archive: Path) -> None:
    add_sermon(archive, with_audio=True, with_transcript=True)
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/transcribe/status")
        assert status == 200
        idle = json.loads(body)
        assert idle["status"] == "idle"

        write_transcribe_status(
            archive,
            {
                "status": "running",
                "pass_number": 1,
                "model": "large-v3",
                "device": "cuda",
                "sermon_id": "dQw4w9WgXcQ",
                "title": "Moving Forward (week 4)",
                "index": 6,
                "total": 29,
                "audio_position": 724,
                "duration": 2530,
                "last_message": "Transcribing 6/29  Moving Forward (week 4), 12:04 / 42:10, pass 1",
            },
        )
        status, _, body = fetch(f"{base}/api/transcribe/status")
        assert status == 200
        payload = json.loads(body)
        assert payload["status"] == "running"
        assert payload["sermon_id"] == "dQw4w9WgXcQ"
        assert payload["title"] == "Moving Forward (week 4)"
        assert payload["index"] == 6
        assert payload["total"] == 29
        assert payload["audio_position"] == 724
        assert payload["duration"] == 2530
        assert payload["pass_number"] == 1
        assert payload["model"] == "large-v3"
        assert payload["device"] == "cuda"
        assert "12:04 / 42:10" in payload["last_message"]
    finally:
        server.shutdown()
        server.server_close()


def test_stale_running_status_is_idle(archive: Path) -> None:
    add_sermon(archive)
    stale_at = datetime.now(timezone.utc) - timedelta(minutes=3)
    status_path(archive).write_text(
        json.dumps(
            {
                "status": "running",
                "pass_number": 1,
                "model": "large-v3",
                "device": "cuda",
                "sermon_id": "dQw4w9WgXcQ",
                "title": "Grace and Peace",
                "index": 1,
                "total": 1,
                "audio_position": 12,
                "duration": 40,
                "last_message": "Transcribing 1/1",
                "updated_at": stale_at.replace(microsecond=0).isoformat(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    payload = read_transcribe_status(archive)
    assert payload["status"] == "idle"

    server = make_server(archive, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        status, _, body = fetch(f"http://{host}:{port}/api/transcribe/status")
        assert status == 200
        assert json.loads(body)["status"] == "idle"
    finally:
        server.shutdown()
        server.server_close()


def test_skip_line_for_existing_transcript(archive: Path, capsys, monkeypatch) -> None:
    folder = add_sermon(archive, with_transcript=True)
    prepare_folder(folder)
    monkeypatch.setattr("sermonbot.transcribe.load_model", lambda *args, **kwargs: FakeModel())
    code = main(["transcribe", "--archive", str(archive), "--device", "cpu", "--model", "tiny"])
    output = capsys.readouterr().out
    assert code == 0
    assert "Skipped Grace and Peace (dQw4w9WgXcQ)" in output
    assert "already has transcript" in output
    assert "Transcribed dQw4w9WgXcQ" in output


def _status_payload(**overrides: object) -> dict:
    payload = {
        "status": "running",
        "pass_number": 1,
        "model": "large-v3",
        "device": "cpu",
        "sermon_id": "dQw4w9WgXcQ",
        "title": "Grace and Peace",
        "index": 1,
        "total": 1,
        "audio_position": 1,
        "duration": 4,
        "last_message": "Transcribing",
    }
    payload.update(overrides)
    return payload


def test_status_replace_retries_after_transient_permission_error(archive: Path, monkeypatch) -> None:
    write_transcribe_status(archive, _status_payload(last_message="first"))
    original = Path.replace
    failures = {"left": 2}

    def flaky_replace(self: Path, target: Path) -> Path:
        if self.name.endswith(".tmp") and failures["left"]:
            failures["left"] -= 1
            raise PermissionError("Access is denied")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    write_transcribe_status(archive, _status_payload(last_message="second"))
    payload = json.loads(status_path(archive).read_text(encoding="utf-8"))
    assert payload["last_message"] == "second"
    assert failures["left"] == 0


def test_status_replace_keeps_previous_file_after_retries_fail(archive: Path, monkeypatch) -> None:
    write_transcribe_status(archive, _status_payload(last_message="kept"))
    original = Path.replace

    def always_denied(self: Path, target: Path) -> Path:
        if self.name.endswith(".tmp"):
            raise PermissionError("Access is denied")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", always_denied)
    try:
        write_transcribe_status(archive, _status_payload(last_message="lost"))
    except PermissionError:
        pass
    else:
        raise AssertionError("exhausted status replace retries should raise")
    payload = json.loads(status_path(archive).read_text(encoding="utf-8"))
    assert payload["last_message"] == "kept"
    assert STATUS_IO_ATTEMPTS >= 2


def test_status_write_failure_does_not_fail_sermon(archive: Path, monkeypatch) -> None:
    folder = add_sermon(archive, title="Grace and Peace")
    prepare_folder(folder)
    original = write_transcribe_status

    def flaky_write(target_archive: Path, payload: dict) -> dict:
        if payload.get("audio_position"):
            raise PermissionError("Access is denied")
        return original(target_archive, payload)

    def fake_transcript(audio_path, **kwargs):
        on_progress = kwargs.get("on_progress")
        if on_progress:
            on_progress(2.0, 4.0)
            on_progress(4.0, 4.0)
        payload = sample_transcript(kwargs["sermon_id"])
        payload["model"] = kwargs["model_name"]
        payload["language"] = kwargs["language"]
        return payload

    monkeypatch.setattr("sermonbot.transcribe.write_transcribe_status", flaky_write)
    batch = transcribe_archive(
        archive,
        device="cpu",
        transcribe_fn=fake_transcript,
        verbose=False,
    )
    assert batch.failures == []
    assert [item["id"] for item in batch.results] == ["dQw4w9WgXcQ"]
    assert load_machine(folder) is not None


def test_transcription_error_writes_status(archive: Path) -> None:
    add_sermon(archive)
    batch = transcribe_archive(archive, model_name="tiny", device="cpu", verbose=False)
    assert batch.results == []
    assert len(batch.failures) == 1
    assert "audio.asr.flac" in batch.failures[0]["error"]
    payload = json.loads(status_path(archive).read_text(encoding="utf-8"))
    assert payload["status"] == "error"
    assert "0 succeeded" in payload["last_message"]
    assert "1 failed" in payload["last_message"]
    assert "Grace and Peace" in payload["last_message"]
