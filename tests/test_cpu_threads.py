from __future__ import annotations

import sys
import types

from sermonbot.cli import build_parser
from sermonbot.transcribe import CPU_WHISPER_THREADS, TranscribeError, load_model


def test_cpu_model_uses_twelve_whisper_threads(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setattr("sermonbot.transcribe.prepare_cuda_runtime", lambda: [])

    load_model("large-v3", "cpu", "int8")

    assert CPU_WHISPER_THREADS == 12
    assert captured["model_name"] == "large-v3"
    assert captured["device"] == "cpu"
    assert captured["compute_type"] == "int8"
    assert captured["cpu_threads"] == 12


def test_cuda_model_keeps_whisper_thread_default(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setattr("sermonbot.transcribe.prepare_cuda_runtime", lambda: [])

    load_model("large-v3", "cuda", "float16")

    assert captured["device"] == "cuda"
    assert "cpu_threads" not in captured


def test_cpu_model_uses_requested_thread_count(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setattr("sermonbot.transcribe.prepare_cuda_runtime", lambda: [])

    load_model("large-v3", "cpu", "int8", cpu_threads=16)

    assert captured["cpu_threads"] == 16


def test_cpu_model_rejects_thread_count_below_one(monkeypatch) -> None:
    monkeypatch.setattr("sermonbot.transcribe.prepare_cuda_runtime", lambda: [])
    try:
        load_model("large-v3", "cpu", "int8", cpu_threads=0)
    except TranscribeError as exc:
        assert "at least 1" in str(exc)
    else:
        raise AssertionError("expected TranscribeError")


def test_cli_cpu_threads_defaults_to_twelve_and_accepts_override() -> None:
    parser = build_parser()
    default = parser.parse_args(["transcribe", "--device", "cpu"])
    override = parser.parse_args(["transcribe", "--device", "cpu", "--cpu-threads", "16"])
    assert default.cpu_threads == 12
    assert override.cpu_threads == 16


def test_cli_rejects_cpu_threads_below_one() -> None:
    parser = build_parser()
    try:
        parser.parse_args(["transcribe", "--cpu-threads", "0"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected argparse to reject --cpu-threads 0")
