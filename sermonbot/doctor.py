"""Preflight checks for a new SermonBot machine."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sermonbot.download import detect_js_runtimes
from sermonbot.transcribe import prepare_cuda_runtime


MIN_PYTHON = (3, 11)
MIN_NODE = (22, 0)
MIN_DENO = (2, 3)
MAX_AV_MAJOR = 18


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str

    @property
    def failed(self) -> bool:
        return self.status == "fail"


def _version_tuple(text: str) -> tuple[int, ...]:
    digits: list[int] = []
    current = ""
    for char in text:
        if char.isdigit():
            current += char
        elif current:
            digits.append(int(current))
            current = ""
            if len(digits) >= 3:
                break
    if current and len(digits) < 3:
        digits.append(int(current))
    return tuple(digits)


def _run_version(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (completed.stdout or completed.stderr or "").strip()
    return output.splitlines()[0] if output else None


def check_python() -> CheckResult:
    version = sys.version_info[:3]
    label = ".".join(str(part) for part in version)
    if version[:2] < MIN_PYTHON:
        return CheckResult("Python", "fail", f"{label} is older than 3.11")
    return CheckResult("Python", "ok", f"{label} ({sys.executable})")


def check_tool(name: str, executable: str) -> CheckResult:
    path = shutil.which(executable)
    if not path:
        return CheckResult(name, "fail", f"{executable} is not on PATH")
    version = _run_version([path, "-version" if executable.startswith("ff") else "--version"])
    detail = path if not version else f"{version} [{path}]"
    return CheckResult(name, "ok", detail)


def check_js_runtime() -> CheckResult:
    runtimes = detect_js_runtimes()
    if not runtimes:
        return CheckResult(
            "JS runtime",
            "fail",
            "Install Deno 2.3+ or Node.js 22+ and put it on PATH",
        )

    details: list[str] = []
    usable = False
    if "deno" in runtimes:
        version_text = _run_version(["deno", "--version"]) or ""
        version = _version_tuple(version_text)
        details.append(version_text or "deno")
        if version >= MIN_DENO:
            usable = True
    if "node" in runtimes:
        version_text = _run_version(["node", "--version"]) or ""
        version = _version_tuple(version_text)
        details.append(f"node {version_text}".strip())
        if version >= MIN_NODE:
            usable = True
    if "quickjs" in runtimes:
        details.append("quickjs")
        usable = True

    detail = "; ".join(details)
    if not usable:
        return CheckResult(
            "JS runtime",
            "fail",
            f"{detail}. Need Deno 2.3+ or Node.js 22+",
        )
    return CheckResult("JS runtime", "ok", detail)


def check_ytdlp() -> CheckResult:
    try:
        import yt_dlp
    except ImportError:
        return CheckResult("yt-dlp", "fail", "yt-dlp is not installed")
    version = getattr(yt_dlp.version, "__version__", "unknown")
    if importlib.util.find_spec("yt_dlp_ejs") is None:
        return CheckResult(
            "yt-dlp",
            "fail",
            f"{version} is installed without yt-dlp-ejs. Run: pip install -e .",
        )
    return CheckResult("yt-dlp", "ok", f"{version} with EJS solver scripts")


def check_pyav() -> CheckResult:
    try:
        import av
    except ImportError:
        return CheckResult("PyAV", "fail", "av is not installed")
    version = getattr(av, "__version__", "unknown")
    major = _version_tuple(str(version))[:1]
    if major and major[0] > MAX_AV_MAJOR:
        return CheckResult(
            "PyAV",
            "fail",
            f"{version} is too new for faster-whisper 1.2.1. Install av>=11,<19",
        )
    return CheckResult("PyAV", "ok", str(version))


def check_faster_whisper() -> CheckResult:
    try:
        import faster_whisper
    except ImportError:
        return CheckResult("faster-whisper", "fail", "faster-whisper is not installed")
    version = getattr(faster_whisper, "__version__", None)
    if version is None:
        try:
            from importlib.metadata import version as package_version

            version = package_version("faster-whisper")
        except Exception:
            version = "installed"
    return CheckResult("faster-whisper", "ok", str(version))


def _cuda_library_available() -> bool:
    added = prepare_cuda_runtime()
    if sys.platform == "win32":
        return any((Path(folder) / "cublas64_12.dll").is_file() for folder in added) or any(
            (Path(folder) / "cublas64_12.dll").is_file()
            for folder in os.environ.get("PATH", "").split(os.pathsep)
            if folder
        )
    try:
        import ctypes.util

        if ctypes.util.find_library("cublas") is not None:
            return True
    except Exception:
        pass
    return any((Path(folder) / "libcublas.so.12").is_file() for folder in added)


def check_cuda() -> CheckResult:
    prepare_cuda_runtime()
    try:
        import ctranslate2
    except ImportError:
        return CheckResult("CUDA", "fail", "ctranslate2 is not installed")

    try:
        devices = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return CheckResult("CUDA", "warn", f"GPU probe failed ({exc}). CPU transcription still works")

    if devices <= 0:
        return CheckResult("CUDA", "warn", "No NVIDIA GPU detected. Use --device cpu")

    if not _cuda_library_available():
        return CheckResult(
            "CUDA",
            "fail",
            "GPU found, but CUDA 12 libraries are missing. Reinstall with pip install -e .",
        )
    return CheckResult("CUDA", "ok", f"{devices} GPU device(s), CUDA 12 libraries available")


CHECKS: tuple[Callable[[], CheckResult], ...] = (
    check_python,
    lambda: check_tool("ffmpeg", "ffmpeg"),
    lambda: check_tool("ffprobe", "ffprobe"),
    check_js_runtime,
    check_ytdlp,
    check_pyav,
    check_faster_whisper,
    check_cuda,
)


def run_checks() -> list[CheckResult]:
    return [check() for check in CHECKS]


def format_report(results: list[CheckResult]) -> str:
    width = max(len(item.name) for item in results)
    lines = [f"{item.name:<{width}}  {item.status:<4}  {item.detail}" for item in results]
    failed = sum(1 for item in results if item.failed)
    warned = sum(1 for item in results if item.status == "warn")
    if failed:
        lines.append(f"{failed} check(s) failed.")
    elif warned:
        lines.append("Ready, with warnings.")
    else:
        lines.append("All checks passed.")
    return "\n".join(lines)


def doctor() -> int:
    results = run_checks()
    print(format_report(results))
    return 1 if any(item.failed for item in results) else 0
