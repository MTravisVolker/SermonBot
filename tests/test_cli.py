from __future__ import annotations

from sermonbot.cli import main
from sermonbot.transcribe import prepare_cuda_runtime


def test_cli_help() -> None:
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0


def test_prepare_cuda_runtime_returns_paths() -> None:
    paths = prepare_cuda_runtime()
    assert isinstance(paths, list)
