from __future__ import annotations

import threading
import time
from pathlib import Path

import shutil

import pytest

from sermonbot.audio import PREPARE_CONCURRENCY, audio_stream, prepare_archive, prepare_folder, probe
from sermonbot.catalog import list_sermons
from sermonbot.paths import AUDIO_ASR, AUDIO_PLAY, find_sermon_folder
from tests.conftest import add_sermon


def test_prepare_writes_playback_and_asr_copies(archive: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg is not available")

    folder = add_sermon(archive)
    outputs = prepare_folder(folder)
    play = folder / AUDIO_PLAY
    asr = folder / AUDIO_ASR
    assert play.is_file()
    assert asr.is_file()
    assert outputs["play"] == play
    assert outputs["asr"] == asr

    play_stream = audio_stream(play)
    asr_stream = audio_stream(asr)
    asr_info = probe(asr)

    assert play_stream["codec_name"] == "aac"
    assert int(asr_stream["sample_rate"]) == 16000
    assert int(asr_stream["channels"]) == 1
    assert asr_stream["codec_name"] == "flac"
    duration = float(asr_info["format"]["duration"])
    assert 0.8 <= duration <= 1.3

    # Second pass should keep the existing copies unless forced.
    play_mtime = play.stat().st_mtime
    prepare_folder(folder)
    assert play.stat().st_mtime == play_mtime


def _sermon_ids(count: int) -> list[str]:
    alphabet = "abcdefghijk"
    return [f"{index:02d}{alphabet[:9]}" for index in range(count)]


def test_prepare_archive_overlaps_at_least_two_prepares(archive: Path, monkeypatch) -> None:
    from sermonbot.audio import prepare_folder as real_prepare_folder

    ids = _sermon_ids(4)
    for index, video_id in enumerate(ids):
        add_sermon(archive, video_id=video_id, title=f"Sermon {index}", upload_date=f"2026-03-{10 + index:02d}")

    active = 0
    max_active = 0
    lock = threading.Lock()
    both_running = threading.Event()

    def overlapping_prepare(folder: Path, *, force: bool = False):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            if active >= 2:
                both_running.set()
        assert both_running.wait(5), "prepares stayed single-threaded"
        time.sleep(0.05)
        try:
            return real_prepare_folder(folder, force=force)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr("sermonbot.audio.prepare_folder", overlapping_prepare)
    results = prepare_archive(archive)
    assert {item["id"] for item in results} == set(ids)
    assert max_active >= 2
    assert max_active <= PREPARE_CONCURRENCY
    assert {row["id"] for row in list_sermons(archive)} == set(ids)
    for video_id in ids:
        folder = find_sermon_folder(archive, video_id)
        assert folder is not None
        assert (folder / AUDIO_PLAY).is_file()
        assert (folder / AUDIO_ASR).is_file()


def test_prepare_archive_keeps_a_small_concurrency_bound(archive: Path, monkeypatch) -> None:
    ids = _sermon_ids(8)
    for index, video_id in enumerate(ids):
        add_sermon(archive, video_id=video_id, title=f"Sermon {index}", upload_date=f"2026-04-{10 + index:02d}")

    active = 0
    max_active = 0
    lock = threading.Lock()
    filled = threading.Event()

    def counting_prepare(folder: Path, *, force: bool = False):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            if active >= 6:
                filled.set()
        assert filled.wait(5), "fewer than 6 prepares ran at once"
        time.sleep(0.15)
        play = folder / AUDIO_PLAY
        asr = folder / AUDIO_ASR
        play.write_bytes(b"play")
        asr.write_bytes(b"asr")
        with lock:
            active -= 1
        return {"source": folder / "audio.source.wav", "play": play, "asr": asr, "input": folder / "audio.source.wav"}

    monkeypatch.setattr("sermonbot.audio.prepare_folder", counting_prepare)
    results = prepare_archive(archive)
    assert len(results) == 8
    assert max_active >= 6
    assert max_active <= 6
    assert max_active <= PREPARE_CONCURRENCY
