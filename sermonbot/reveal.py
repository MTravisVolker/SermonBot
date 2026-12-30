"""Reveal a sermon folder in the local file manager."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from sermonbot.paths import find_sermon_folder, is_video_id, sermons_root

Launcher = Callable[[list[str]], None]


class RevealError(RuntimeError):
    """The sermon folder could not be revealed."""


def folder_is_inside_archive(archive: Path, folder: Path) -> bool:
    try:
        resolved = folder.resolve()
        root = sermons_root(archive).resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return False
    return resolved != root and resolved.is_dir()


def windows_select_command_line(folder: Path) -> str:
    target = str(folder)
    if '"' in target:
        raise RevealError("sermon folder path is invalid")
    return f'explorer /select,"{target}"'


def reveal_command(folder: Path, *, platform: str | None = None) -> list[str]:
    system = platform or sys.platform
    target = str(folder)
    if system == "win32":
        if '"' in target:
            raise RevealError("sermon folder path is invalid")
        return ["explorer", "/select", target]
    if system == "darwin":
        return ["open", "-R", target]
    opener = shutil.which("xdg-open")
    if opener:
        return [opener, target]
    gio = shutil.which("gio")
    if gio:
        return [gio, "open", target]
    raise RevealError("No file manager command is available to open the sermon folder.")


def launch_reveal(command: list[str]) -> None:
    popen_arg: list[str] | str = command
    if (
        sys.platform == "win32"
        and len(command) == 3
        and command[0] == "explorer"
        and command[1] == "/select"
    ):
        popen_arg = windows_select_command_line(Path(command[2]))
    subprocess.Popen(
        popen_arg,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def resolve_sermon_folder(archive: Path, sermon_id: str) -> Path:
    if not is_video_id(sermon_id):
        raise RevealError("invalid sermon id")
    folder = find_sermon_folder(archive, sermon_id)
    if folder is None:
        raise RevealError("sermon folder not found")
    if not folder_is_inside_archive(archive, folder):
        raise RevealError("sermon folder is outside the archive")
    return folder.resolve()


def reveal_sermon_folder(
    archive: Path,
    sermon_id: str,
    *,
    launcher: Launcher | None = None,
    platform: str | None = None,
) -> Path:
    folder = resolve_sermon_folder(archive, sermon_id)
    command = reveal_command(folder, platform=platform)
    try:
        (launcher or launch_reveal)(command)
    except OSError as exc:
        raise RevealError(f"Could not open the sermon folder: {exc}") from exc
    return folder
