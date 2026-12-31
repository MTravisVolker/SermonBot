from __future__ import annotations

import threading
from pathlib import Path

import pytest

from sermonbot.cli import main
from sermonbot.paths import AUDIO_ASR, AUDIO_PLAY
from sermonbot.transcribe import TranscribeBatchResult, prepare_cuda_runtime
from tests.conftest import add_sermon


def test_cli_help() -> None:
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0


def test_prepare_cuda_runtime_returns_paths() -> None:
    paths = prepare_cuda_runtime()
    assert isinstance(paths, list)


def _fake_prepare(folder: Path, *, force: bool = False) -> dict:
    play = folder / AUDIO_PLAY
    asr = folder / AUDIO_ASR
    play.write_bytes(b"play")
    asr.write_bytes(b"asr")
    return {
        "source": folder / "audio.source.wav",
        "play": play,
        "asr": asr,
        "input": folder / "audio.source.wav",
    }


@pytest.mark.parametrize("command", ["process", "channel"])
def test_process_and_channel_start_prepare_before_later_download_finishes(
    archive: Path, monkeypatch, capsys, command: str
) -> None:
    first_prepare_started = threading.Event()
    later_download_started = threading.Event()
    transcribe_started = threading.Event()
    download_order: list[str] = []

    def fake_download(url, archive_path, *, on_result=None, progress=None, **kwargs):
        results = []
        videos = [
            ("dQw4w9WgXcQ", "First sermon"),
            ("abcdefghijk", "Second sermon"),
        ]
        for index, (video_id, title) in enumerate(videos):
            if index == 1:
                assert first_prepare_started.wait(5), (
                    f"{command} waited for every download before the first prepare"
                )
                later_download_started.set()
            if progress:
                progress({"message": f"Downloading {index + 1} of 2: {title}"})
            folder = add_sermon(
                archive_path,
                video_id=video_id,
                title=title,
                upload_date=f"2026-03-{15 + index:02d}",
            )
            item = {
                "id": video_id,
                "title": title,
                "status": "downloaded",
                "folder": str(folder),
            }
            results.append(item)
            download_order.append(video_id)
            if on_result:
                on_result(item)
        return results

    def overlapping_prepare(folder: Path, *, force: bool = False) -> dict:
        if folder.name.endswith("dQw4w9WgXcQ"):
            first_prepare_started.set()
            assert later_download_started.wait(5)
        assert not transcribe_started.is_set()
        return _fake_prepare(folder, force=force)

    def fake_transcribe(*args, **kwargs):
        transcribe_started.set()
        assert first_prepare_started.is_set()
        assert download_order == ["dQw4w9WgXcQ", "abcdefghijk"]
        return TranscribeBatchResult(
            results=[{"id": "dQw4w9WgXcQ", "model": "fake", "segments": 1}]
        )

    monkeypatch.setattr("sermonbot.cli.download_url", fake_download)
    monkeypatch.setattr("sermonbot.audio.prepare_folder", overlapping_prepare)
    monkeypatch.setattr("sermonbot.cli.transcribe_archive", fake_transcribe)

    code = main([command, "https://www.youtube.com/playlist?list=PLtest", "--archive", str(archive)])
    assert code == 0
    captured = capsys.readouterr()
    output = captured.out + captured.err
    preparing_at = output.find("Preparing First sermon.")
    later_download_at = output.find("Downloading 2 of 2: Second sermon")
    assert preparing_at != -1
    assert later_download_at != -1
    assert preparing_at < later_download_at
    assert "Leaving out" not in output
    assert transcribe_started.is_set()
