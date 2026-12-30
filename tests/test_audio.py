from __future__ import annotations

from pathlib import Path

import shutil

import pytest

from sermonbot.audio import audio_stream, prepare_folder, probe
from sermonbot.paths import AUDIO_ASR, AUDIO_PLAY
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
