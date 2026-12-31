from __future__ import annotations

import os
import sys
from pathlib import Path

from sermonbot.transcribe import prepare_cuda_runtime


def _nvidia_dirs(root: Path, leaf: str) -> tuple[Path, Path]:
    cublas = root / "nvidia" / "cublas" / leaf
    cudnn = root / "nvidia" / "cudnn" / leaf
    cublas.mkdir(parents=True)
    cudnn.mkdir(parents=True)
    return cublas, cudnn


def test_windows_path_stays_stable_across_repeated_cuda_setup(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    cublas, cudnn = _nvidia_dirs(site, "bin")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "path", [str(site)])
    monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
    monkeypatch.setenv("PATH", r"C:\Windows\System32")

    found = prepare_cuda_runtime()
    path_after_first = os.environ["PATH"]
    for _ in range(40):
        prepare_cuda_runtime()

    entries = path_after_first.split(os.pathsep)
    assert found == [str(cublas), str(cudnn)] or set(found) == {str(cublas), str(cudnn)}
    assert os.environ["PATH"] == path_after_first
    assert entries.count(str(cublas)) == 1
    assert entries.count(str(cudnn)) == 1
    assert len(os.environ["PATH"]) < 32767
    assert prepare_cuda_runtime() == found


def test_linux_library_path_stays_stable_across_repeated_cuda_setup(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    cublas, cudnn = _nvidia_dirs(site, "lib")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "path", [str(site)])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")

    prepare_cuda_runtime()
    path_after_first = os.environ["LD_LIBRARY_PATH"]
    for _ in range(40):
        prepare_cuda_runtime()

    entries = path_after_first.split(os.pathsep)
    assert os.environ["LD_LIBRARY_PATH"] == path_after_first
    assert entries.count(str(cublas)) == 1
    assert entries.count(str(cudnn)) == 1
