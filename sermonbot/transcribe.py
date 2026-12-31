"""Local faster-whisper transcription with word timestamps and probability."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sermonbot.audio import iter_sermon_folders
from sermonbot.catalog import get_sermon, refresh_from_folder
from sermonbot.paths import (
    AUDIO_ASR,
    SOURCE_INFO,
    TRANSCRIBE_STATUS,
    TRANSCRIBE_STATUS_PASS1,
    TRANSCRIBE_STATUS_PASS2,
    TRANSCRIBE_STOP_PASS1,
    TRANSCRIBE_STOP_PASS2,
)
from sermonbot.transcript import (
    build_machine_transcript,
    load_machine,
    load_pass2,
    save_machine,
    save_pass2,
    transcription_settings,
)

DEFAULT_MODEL = "large-v3"
DEFAULT_LANGUAGE = "en"
CPU_WHISPER_THREADS = 12
STATUS_STALE_SECONDS = 120
STATUS_IO_ATTEMPTS = 8
STATUS_IO_RETRY_SECONDS = 0.05
TRANSCRIBE_MAX_ATTEMPTS = 3

ProgressFn = Callable[[float, float | None], None]
LogFn = Callable[[str], None]
RetryFn = Callable[[int, int, BaseException], None]


class TranscribeError(RuntimeError):
    pass


@dataclass
class TranscribeBatchResult:
    results: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False

    def __bool__(self) -> bool:
        return bool(self.results)


def is_retryable_transcribe_error(exc: BaseException) -> bool:
    """Return True when another transcription attempt could succeed."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        return False
    if isinstance(
        exc,
        (
            FileNotFoundError,
            TranscribeError,
            PermissionError,
            IsADirectoryError,
            NotADirectoryError,
            FileExistsError,
            json.JSONDecodeError,
            UnicodeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
        ),
    ):
        return False
    if isinstance(exc, (RuntimeError, MemoryError, OSError)):
        return True
    module = type(exc).__module__ or ""
    if module.startswith("ctranslate2") or module.startswith("faster_whisper"):
        return True
    text = str(exc).lower()
    return any(token in text for token in ("cuda", "cudnn", "cublas", "gpu", "out of memory"))


def batch_summary_message(pass_number: int, succeeded: int, failures: list[dict[str, Any]]) -> str:
    if not failures:
        if succeeded:
            return f"Transcription pass {pass_number} finished: {succeeded} succeeded."
        return f"Transcription pass {pass_number} finished."
    names = ", ".join(
        f"{item.get('title') or item.get('id')} ({item.get('id')})" for item in failures
    )
    return (
        f"Transcription pass {pass_number} finished: {succeeded} succeeded, "
        f"{len(failures)} failed: {names}"
    )


WINDOWS_ENV_VAR_LIMIT = 32767
_DLL_DIRECTORIES_ADDED: set[str] = set()


def _path_key(entry: str) -> str:
    return os.path.normcase(os.path.normpath(entry))


def _split_env_path(value: str) -> list[str]:
    return [part for part in value.split(os.pathsep) if part]


def _prepend_missing_env_dirs(current: str, folders: list[str]) -> str:
    """Put library folders on an environment path without repeating them.

    Windows rejects an environment variable longer than 32767 characters.
    Transcription calls this once per sermon, so PATH must stay stable.
    """
    existing = {_path_key(part) for part in _split_env_path(current)}
    missing: list[str] = []
    seen = set(existing)
    for folder in folders:
        key = _path_key(folder)
        if not key or key in seen:
            continue
        seen.add(key)
        missing.append(folder)
    if not missing:
        return current
    prefix = os.pathsep.join(missing)
    updated = prefix if not current else prefix + os.pathsep + current
    if sys.platform == "win32" and len(updated) > WINDOWS_ENV_VAR_LIMIT:
        raise TranscribeError(
            "Windows PATH would exceed 32767 characters after adding NVIDIA library folders."
        )
    return updated


def prepare_cuda_runtime() -> list[str]:
    """Expose pip-installed NVIDIA libraries to CTranslate2.

    The nvidia-cublas-cu12 and nvidia-cudnn-cu12 wheels put libraries in
    site-packages/nvidia/*/bin on Windows and site-packages/nvidia/*/lib
    on Linux. Those folders are not on the loader path by default.
    """
    added: list[str] = []
    library_dirs: list[str] = []
    for entry in sys.path:
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        if sys.platform == "win32":
            candidates = sorted(nvidia_root.glob("*/bin"))
        else:
            candidates = sorted(nvidia_root.glob("*/lib"))
        for lib_dir in candidates:
            path = str(lib_dir)
            if path in added:
                continue
            if sys.platform == "win32":
                key = _path_key(path)
                if key not in _DLL_DIRECTORIES_ADDED:
                    try:
                        os.add_dll_directory(path)
                    except (AttributeError, OSError):
                        pass
                    else:
                        _DLL_DIRECTORIES_ADDED.add(key)
            library_dirs.append(path)
            added.append(path)
    if library_dirs:
        variable = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
        os.environ[variable] = _prepend_missing_env_dirs(os.environ.get(variable, ""), library_dirs)
    return added


def detect_device(requested: str | None = None) -> str:
    prepare_cuda_runtime()
    if requested and requested != "auto":
        return requested
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def compute_type_for(device: str, requested: str | None = None) -> str:
    if requested:
        return requested
    return "float16" if device == "cuda" else "int8"


def load_model(
    model_name: str,
    device: str,
    compute_type: str,
    cpu_threads: int = CPU_WHISPER_THREADS,
):
    prepare_cuda_runtime()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscribeError(
            "faster-whisper is not installed. Run: pip install -e ."
        ) from exc
    model_kwargs = {"device": device, "compute_type": compute_type}
    if device == "cpu":
        if cpu_threads < 1:
            raise TranscribeError("CPU thread count must be at least 1.")
        model_kwargs["cpu_threads"] = cpu_threads
    return WhisperModel(model_name, **model_kwargs)


def words_from_segment(segment: Any) -> list[dict[str, Any]]:
    words = []
    for word in getattr(segment, "words", None) or []:
        token = str(getattr(word, "word", "") or "").strip()
        if not token:
            continue
        words.append(
            {
                "word": token,
                "start": float(getattr(word, "start", 0.0) or 0.0),
                "end": float(getattr(word, "end", 0.0) or 0.0),
                "probability": float(getattr(word, "probability", 0.0) or 0.0),
            }
        )
    return words


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    total = max(0, int(float(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso(moment: datetime | None = None) -> str:
    value = moment or utc_now()
    return value.replace(microsecond=0).isoformat()


def status_path(archive: Path, pass_number: int = 1) -> Path:
    if pass_number == 2:
        return Path(archive) / TRANSCRIBE_STATUS_PASS2
    return Path(archive) / TRANSCRIBE_STATUS_PASS1


def _legacy_status_path(archive: Path) -> Path:
    return Path(archive) / TRANSCRIBE_STATUS


def resolve_pass2_runtime(
    device: str | None,
    compute_type: str | None,
    saved: dict[str, Any],
) -> tuple[str, str]:
    """Choose device and compute type for a second transcription pass."""
    if device is None:
        resolved_device = detect_device(saved.get("device"))
        resolved_compute = compute_type_for(resolved_device, saved.get("compute_type") or compute_type)
    else:
        resolved_device = detect_device(device)
        resolved_compute = compute_type_for(resolved_device, compute_type)
    return resolved_device, resolved_compute


def idle_status() -> dict[str, Any]:
    return {
        "status": "idle",
        "pass_number": None,
        "model": None,
        "device": None,
        "sermon_id": None,
        "title": None,
        "index": None,
        "total": None,
        "audio_position": None,
        "duration": None,
        "last_message": "",
        "updated_at": None,
    }


def _retry_status_io(action: Callable[[], Any]) -> Any:
    last_error: OSError | None = None
    for attempt in range(STATUS_IO_ATTEMPTS):
        try:
            return action()
        except OSError as exc:
            last_error = exc
            if attempt + 1 >= STATUS_IO_ATTEMPTS:
                break
            time.sleep(STATUS_IO_RETRY_SECONDS)
    assert last_error is not None
    raise last_error


def write_transcribe_status(archive: Path, payload: dict[str, Any]) -> dict[str, Any]:
    record = dict(payload)
    record["updated_at"] = utc_now_iso()
    pass_number = int(record.get("pass_number") or 1)
    path = status_path(archive, pass_number)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"

    def _write() -> None:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    _retry_status_io(_write)
    return record


def _parse_updated_at(raw: Any) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def status_is_stale(payload: dict[str, Any], *, now: datetime | None = None, max_age: float = STATUS_STALE_SECONDS) -> bool:
    if payload.get("status") != "running":
        return False
    updated = _parse_updated_at(payload.get("updated_at"))
    if updated is None:
        return True
    current = now or utc_now()
    return (current - updated).total_seconds() > max_age


def _read_status_text(path: Path) -> str | None:
    missing_tries = 0
    last_error: OSError | None = None
    for attempt in range(STATUS_IO_ATTEMPTS):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            missing_tries += 1
            if missing_tries >= 2:
                return None
            time.sleep(STATUS_IO_RETRY_SECONDS)
        except OSError as exc:
            last_error = exc
            if attempt + 1 >= STATUS_IO_ATTEMPTS:
                break
            time.sleep(STATUS_IO_RETRY_SECONDS)
    if last_error is not None:
        raise last_error
    return None


def _read_one_transcribe_status_file(
    path: Path,
    *,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    try:
        text = _read_status_text(path)
        if text is None:
            return None
        payload = json.loads(text)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if status_is_stale(payload, now=now):
        return None
    return payload


def read_pass_transcribe_status(
    archive: Path,
    pass_number: int,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    payload = _read_one_transcribe_status_file(status_path(archive, pass_number), now=now)
    if payload is not None:
        return payload
    if pass_number == 1:
        legacy = _read_one_transcribe_status_file(_legacy_status_path(archive), now=now)
        if legacy is not None:
            return legacy
    idle = idle_status()
    idle["pass_number"] = pass_number
    return idle


def stop_path(archive: Path, pass_number: int = 1) -> Path:
    if pass_number == 2:
        return Path(archive) / TRANSCRIBE_STOP_PASS2
    return Path(archive) / TRANSCRIBE_STOP_PASS1


def request_transcribe_stop(archive: Path, pass_number: int = 1) -> Path:
    path = stop_path(archive, pass_number)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stop\n", encoding="utf-8")
    return path


def clear_transcribe_stop(archive: Path, pass_number: int = 1) -> None:
    try:
        stop_path(archive, pass_number).unlink()
    except FileNotFoundError:
        pass


def transcribe_stop_requested(archive: Path, pass_number: int = 1) -> bool:
    return stop_path(archive, pass_number).is_file()


def stop_request_message(pass_number: int) -> str:
    return (
        f"Stop requested for pass {pass_number}. "
        "Finishing the current sermon, then stopping."
    )


def pass_is_running(archive: Path, pass_number: int, *, now: datetime | None = None) -> bool:
    return read_pass_transcribe_status(archive, pass_number, now=now).get("status") == "running"


def first_pass_is_running(archive: Path, *, now: datetime | None = None) -> bool:
    return pass_is_running(archive, 1, now=now)


class TranscribeStop:
    """Finish the current sermon, then stop. A second Ctrl+C still aborts now."""

    def __init__(self, archive: Path, pass_number: int, *, verbose: bool = True) -> None:
        self.archive = Path(archive)
        self.pass_number = pass_number
        self.verbose = verbose
        self.requested = threading.Event()
        self._announced = False
        self._previous = None
        self._installed = False

    def install(self) -> None:
        try:
            self._previous = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)
            self._installed = True
        except (ValueError, OSError):
            self._installed = False

    def restore(self) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._previous if self._previous is not None else signal.SIG_DFL)
            self._installed = False

    def announce(self) -> None:
        if self._announced:
            return
        self._announced = True
        if self.verbose:
            _print(
                f"{stop_request_message(self.pass_number)} "
                "Press Ctrl+C again to abort now."
            )

    def should_stop(self) -> bool:
        if transcribe_stop_requested(self.archive, self.pass_number):
            self.requested.set()
        if self.requested.is_set():
            self.announce()
            return True
        return False

    def _handle_sigint(self, signum: int, frame: Any) -> None:
        if self.requested.is_set() or transcribe_stop_requested(self.archive, self.pass_number):
            self.restore()
            raise KeyboardInterrupt
        self.requested.set()
        try:
            request_transcribe_stop(self.archive, self.pass_number)
        except OSError:
            pass
        self.announce()


def read_transcribe_status(archive: Path, *, now: datetime | None = None) -> dict[str, Any]:
    first = read_pass_transcribe_status(archive, 1, now=now)
    second = read_pass_transcribe_status(archive, 2, now=now)
    first_running = first.get("status") == "running"
    second_running = second.get("status") == "running"
    if first_running and second_running:
        return {
            "status": "running",
            "passes": {"1": first, "2": second},
        }
    if first_running:
        return first
    if second_running:
        return second
    # Neither pass is running; surface the most recently updated terminal state if any.
    candidates = [first, second]
    recent: dict[str, Any] | None = None
    recent_at: datetime | None = None
    for item in candidates:
        if item.get("status") in {"idle", None}:
            continue
        updated = _parse_updated_at(item.get("updated_at"))
        if recent is None or (updated is not None and (recent_at is None or updated > recent_at)):
            recent = item
            recent_at = updated
    if recent is not None:
        return recent
    idle = idle_status()
    idle["last_message"] = "No transcription is running."
    return idle


def _print(message: str, *, end: str = "\n") -> None:
    sys.stdout.write(message + end)
    sys.stdout.flush()


def _folder_info(folder: Path) -> dict[str, Any]:
    info_path = folder / SOURCE_INFO
    if not info_path.is_file():
        return {}
    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def sermon_identity(folder: Path) -> tuple[str, str, dict[str, Any]]:
    info = _folder_info(folder)
    video_id = str(info.get("id") or folder.name.split("_", 1)[-1])
    title = str(info.get("title") or "").strip() or video_id
    return video_id, title, info


def sermon_duration(archive: Path, folder: Path, info: dict[str, Any] | None = None) -> float | None:
    info = info if info is not None else _folder_info(folder)
    asr = folder / AUDIO_ASR
    if asr.is_file():
        try:
            from sermonbot.trim import audio_duration

            value = audio_duration(asr)
            if value is not None:
                return float(value)
        except Exception:
            pass
    raw = info.get("duration")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    video_id = str(info.get("id") or folder.name.split("_", 1)[-1])
    row = get_sermon(archive, video_id)
    if row and row.get("duration") is not None:
        try:
            return float(row["duration"])
        except (TypeError, ValueError):
            pass
    return None


def transcribe_file(
    audio_path: Path,
    *,
    sermon_id: str,
    model_name: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    compute_type: str | None = None,
    cpu_threads: int = CPU_WHISPER_THREADS,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    model: Any = None,
    pass_number: int = 1,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    resolved_device = detect_device(device)
    resolved_compute = compute_type_for(resolved_device, compute_type)
    whisper = model or load_model(
        model_name,
        resolved_device,
        resolved_compute,
        cpu_threads=cpu_threads,
    )
    segments_iter, info = whisper.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
    )
    duration = getattr(info, "duration", None)
    duration_value = float(duration) if duration is not None else None
    if on_progress:
        on_progress(0.0, duration_value)
    segments: list[dict[str, Any]] = []
    for index, segment in enumerate(segments_iter):
        words = words_from_segment(segment)
        end = float(getattr(segment, "end", 0.0) or 0.0)
        segments.append(
            {
                "id": index,
                "start": float(getattr(segment, "start", 0.0) or 0.0),
                "end": end,
                "text": str(getattr(segment, "text", "") or "").strip(),
                "avg_logprob": getattr(segment, "avg_logprob", None),
                "words": words,
            }
        )
        if on_progress:
            on_progress(end, duration_value)
    language_probability = getattr(info, "language_probability", None)
    detected = getattr(info, "language", None) or language
    if on_progress and duration_value is not None:
        on_progress(duration_value, duration_value)
    return build_machine_transcript(
        sermon_id=sermon_id,
        model=model_name,
        language=detected,
        language_probability=float(language_probability) if language_probability is not None else None,
        duration=duration_value,
        segments=segments,
        settings={
            "model": model_name,
            "language": language,
            "device": resolved_device,
            "compute_type": resolved_compute,
            "vad_filter": vad_filter,
            "word_timestamps": word_timestamps,
        },
        pass_number=pass_number,
    )


def transcribe_folder(
    folder: Path,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    compute_type: str | None = None,
    cpu_threads: int = CPU_WHISPER_THREADS,
    force: bool = False,
    model: Any = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    pass_number: int = 1,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    if pass_number not in {1, 2}:
        raise TranscribeError("Transcription pass must be 1 or 2.")
    if pass_number == 1:
        if load_machine(folder) is not None and not force:
            existing = load_machine(folder)
            assert existing is not None
            return existing
    else:
        first = load_machine(folder)
        if first is None:
            raise TranscribeError(
                f"No first machine transcript in {folder}. Run the first transcription before the second pass."
            )
        if load_pass2(folder) is not None and not force:
            existing = load_pass2(folder)
            assert existing is not None
            return existing
        saved = transcription_settings(first)
        model_name = str(saved.get("model") or first.get("model") or model_name)
        language = str(saved.get("language") or first.get("language") or language)
        device, compute_type = resolve_pass2_runtime(device, compute_type, saved)
    asr = folder / AUDIO_ASR
    if not asr.is_file():
        raise FileNotFoundError(f"Missing {AUDIO_ASR} in {folder}. Run prepare first.")
    info = {}
    info_path = folder / SOURCE_INFO
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    sermon_id = str(info.get("id") or folder.name.split("_", 1)[-1])
    worker = transcribe_fn or transcribe_file
    first = load_machine(folder) if pass_number == 2 else None
    saved = transcription_settings(first) if first else {}
    vad_filter = bool(saved.get("vad_filter", True))
    word_timestamps = bool(saved.get("word_timestamps", True))
    worker_kwargs: dict[str, Any] = {
        "sermon_id": sermon_id,
        "model_name": model_name,
        "language": language,
        "device": device,
        "compute_type": compute_type,
        "cpu_threads": cpu_threads,
        "vad_filter": vad_filter,
        "word_timestamps": word_timestamps,
        "model": model,
        "pass_number": pass_number,
    }
    if on_progress is not None:
        worker_kwargs["on_progress"] = on_progress
    transcript = worker(asr, **worker_kwargs)
    if pass_number == 2:
        return save_pass2(folder, transcript)
    return save_machine(folder, transcript)


def transcribe_folder_with_retries(
    folder: Path,
    *,
    title: str,
    video_id: str,
    pass_number: int = 1,
    max_attempts: int = TRANSCRIBE_MAX_ATTEMPTS,
    log: LogFn | None = None,
    on_retry: RetryFn | None = None,
    model_name: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    compute_type: str | None = None,
    cpu_threads: int = CPU_WHISPER_THREADS,
    force: bool = False,
    model: Any = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        if log:
            log(
                f"Attempt {attempt} of {max_attempts} for {title} ({video_id}), pass {pass_number}"
            )
        try:
            return transcribe_folder(
                folder,
                model_name=model_name,
                language=language,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                force=force,
                model=model,
                transcribe_fn=transcribe_fn,
                pass_number=pass_number,
                on_progress=on_progress,
            )
        except Exception as exc:
            last_error = exc
            retryable = is_retryable_transcribe_error(exc)
            if log:
                log(f"Attempt {attempt} of {max_attempts} failed for {title} ({video_id}): {exc}")
            if not retryable:
                if log:
                    log(
                        f"Skipping {title} ({video_id}), pass {pass_number}: {exc}"
                    )
                raise
            if attempt >= max_attempts:
                if log:
                    log(
                        f"Skipping {title} ({video_id}) after {max_attempts} failed attempts, "
                        f"pass {pass_number}: {exc}"
                    )
                raise
            next_attempt = attempt + 1
            if on_retry:
                on_retry(next_attempt, max_attempts, exc)
            if log:
                log(
                    f"Retrying {title} ({video_id}), attempt {next_attempt} of {max_attempts}, "
                    f"pass {pass_number}: {exc}"
                )
    assert last_error is not None
    raise last_error


def _pass_needed(folder: Path, pass_number: int, force: bool) -> bool:
    return load_pass2_needed(folder, force) if pass_number == 2 else load_machine_needed(folder, force)


def _banner_message(
    *,
    index: int,
    total: int,
    title: str,
    audio_position: float | None,
    duration: float | None,
    pass_number: int,
) -> str:
    return (
        f"Transcribing {index}/{total}  {title}, "
        f"{format_clock(audio_position)} / {format_clock(duration)}, pass {pass_number}"
    )


def _folders_needing_pass(
    archive: Path,
    sermon_id: str | None,
    pass_number: int,
    force: bool,
    *,
    verbose: bool,
) -> list[Path]:
    folders: list[Path] = []
    for folder in iter_sermon_folders(archive, sermon_id):
        if pass_number == 2 and load_machine(folder) is None:
            if sermon_id:
                video_id, title, _info = sermon_identity(folder)
                skip_message = (
                    f"Skipping {title} ({video_id}), pass {pass_number}: "
                    f"No first machine transcript in {folder}. "
                    "Run the first transcription before the second pass."
                )
                if verbose:
                    _print(skip_message)
            continue
        if _pass_needed(folder, pass_number, force):
            folders.append(folder)
    return folders


def transcribe_archive(
    archive: Path,
    sermon_id: str | None = None,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    compute_type: str | None = None,
    cpu_threads: int = CPU_WHISPER_THREADS,
    force: bool = False,
    pass_number: int = 1,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    verbose: bool = True,
) -> TranscribeBatchResult:
    batch = TranscribeBatchResult()
    shared_model = None
    resolved_device = detect_device(device)
    resolved_compute = compute_type_for(resolved_device, compute_type)
    rescan_second_pass = pass_number == 2 and sermon_id is None
    status_lock = threading.Lock()
    latest_status: dict[str, Any] = {}
    stop_heartbeat = threading.Event()

    def publish_status(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal latest_status
        with status_lock:
            try:
                saved = write_transcribe_status(archive, payload)
            except OSError as exc:
                saved = dict(payload)
                saved["updated_at"] = utc_now_iso()
                if verbose:
                    _print(f"Could not update transcription status: {exc}")
            latest_status = dict(saved)
            return saved

    def publish_stop_request() -> None:
        if not stop.should_stop():
            return
        with status_lock:
            current = dict(latest_status) if latest_status else {}
        if current.get("status") != "running":
            return
        current["last_message"] = stop_request_message(pass_number)
        publish_status(current)

    def heartbeat() -> None:
        while not stop_heartbeat.wait(20):
            if stop.should_stop():
                publish_stop_request()
                continue
            with status_lock:
                if latest_status.get("status") == "running":
                    try:
                        write_transcribe_status(archive, latest_status)
                    except OSError as exc:
                        if verbose:
                            _print(f"Could not update transcription status: {exc}")

    heartbeat_thread = threading.Thread(
        target=heartbeat,
        name=f"transcribe-status-pass{pass_number}",
        daemon=True,
    )
    clear_transcribe_stop(archive, pass_number)
    stop = TranscribeStop(archive, pass_number, verbose=verbose)
    stop.install()
    try:
        need_total = len(_folders_needing_pass(archive, sermon_id, pass_number, force, verbose=verbose))
        start_message = (
            f"Transcribing {need_total} sermon(s) with {model_name} on {resolved_device}, pass {pass_number}"
        )
        if verbose:
            _print(start_message)
        publish_status(
            {
                "status": "running",
                "pass_number": pass_number,
                "model": model_name,
                "device": resolved_device,
                "sermon_id": None,
                "title": None,
                "index": 0,
                "total": need_total,
                "audio_position": None,
                "duration": None,
                "last_message": start_message,
            },
        )
        heartbeat_thread.start()
        current_index = 0
        attempted: set[Path] = set()
        last_printed_second: int | None = None
        tty = sys.stdout.isatty()

        def log_line(message: str) -> None:
            if verbose:
                _print(message)

        def resolve_folder_runtime(folder: Path) -> tuple[str, str, str, str]:
            folder_model = model_name
            folder_language = language
            folder_device = resolved_device
            folder_compute = resolved_compute
            if pass_number == 2:
                first = load_machine(folder)
                assert first is not None
                saved = transcription_settings(first)
                folder_model = str(saved.get("model") or first.get("model") or model_name)
                folder_language = str(saved.get("language") or first.get("language") or language)
                folder_device, folder_compute = resolve_pass2_runtime(device, compute_type, saved)
            return folder_model, folder_language, folder_device, folder_compute

        while True:
            if stop.should_stop():
                publish_stop_request()
                batch.stopped = True
                break
            if pass_number == 1:
                pending = list(iter_sermon_folders(archive, sermon_id))
            else:
                pending = [
                    folder
                    for folder in _folders_needing_pass(
                        archive,
                        sermon_id,
                        pass_number,
                        force,
                        verbose=verbose and current_index == 0,
                    )
                    if folder not in attempted
                ]
            if pass_number == 2:
                need_total = max(need_total, current_index + len(pending))
            if not pending:
                if rescan_second_pass and first_pass_is_running(archive):
                    wait_message = "Waiting for the first transcription pass to finish the next sermon"
                    if verbose and latest_status.get("last_message") != wait_message:
                        _print(wait_message)
                    publish_status(
                        {
                            "status": "running",
                            "pass_number": pass_number,
                            "model": model_name,
                            "device": resolved_device,
                            "sermon_id": None,
                            "title": None,
                            "index": current_index,
                            "total": need_total,
                            "audio_position": None,
                            "duration": None,
                            "last_message": wait_message,
                        },
                    )
                    time.sleep(1)
                    continue
                break

            for folder in pending:
                if stop.should_stop():
                    publish_stop_request()
                    batch.stopped = True
                    break
                if folder in attempted:
                    continue
                if pass_number == 2 and load_machine(folder) is None:
                    continue
                folder_model, folder_language, folder_device, folder_compute = resolve_folder_runtime(folder)
                video_id, title, info = sermon_identity(folder)
                duration = sermon_duration(archive, folder, info)
                needed = _pass_needed(folder, pass_number, force)
                if pass_number == 2 and not needed:
                    continue
                if not needed:
                    skip_kind = "second-pass transcript" if pass_number == 2 else "transcript"
                    skip_message = (
                        f"Skipped {title} ({video_id}), already has {skip_kind}, pass {pass_number}"
                    )
                    if verbose:
                        _print(skip_message)
                    publish_status(
                        {
                            "status": "running",
                            "pass_number": pass_number,
                            "model": folder_model,
                            "device": folder_device,
                            "sermon_id": video_id,
                            "title": title,
                            "index": current_index,
                            "total": need_total,
                            "audio_position": None,
                            "duration": duration,
                            "last_message": skip_message,
                        },
                    )
                    try:
                        transcript = transcribe_folder(
                            folder,
                            model_name=folder_model,
                            language=folder_language,
                            device=folder_device,
                            compute_type=folder_compute,
                            cpu_threads=cpu_threads,
                            force=force,
                            model=shared_model,
                            transcribe_fn=transcribe_fn,
                            pass_number=pass_number,
                        )
                        batch.results.append(_result_row(archive, folder, transcript, info))
                    except Exception as exc:
                        fail_message = f"Skipping {title} ({video_id}), pass {pass_number}: {exc}"
                        if verbose:
                            _print(fail_message)
                        publish_status(
                            {
                                "status": "running",
                                "pass_number": pass_number,
                                "model": folder_model,
                                "device": folder_device,
                                "sermon_id": video_id,
                                "title": title,
                                "index": current_index,
                                "total": need_total,
                                "audio_position": None,
                                "duration": duration,
                                "last_message": fail_message,
                            },
                        )
                        batch.failures.append(
                            {
                                "id": video_id,
                                "title": title,
                                "folder": str(folder),
                                "error": str(exc),
                                "pass_number": pass_number,
                                "attempts": 1,
                                "retryable": is_retryable_transcribe_error(exc),
                            }
                        )
                    attempted.add(folder)
                    continue

                if not _pass_needed(folder, pass_number, force):
                    attempted.add(folder)
                    continue

                current_index += 1
                last_printed_second = None
                start_line = (
                    f"Transcribing {current_index}/{need_total}  {title} ({video_id}), "
                    f"{format_clock(duration)}, pass {pass_number}"
                )
                if verbose:
                    _print(start_line)
                banner = _banner_message(
                    index=current_index,
                    total=need_total,
                    title=title,
                    audio_position=0.0,
                    duration=duration,
                    pass_number=pass_number,
                )
                status_base = {
                    "status": "running",
                    "pass_number": pass_number,
                    "model": folder_model,
                    "device": folder_device,
                    "sermon_id": video_id,
                    "title": title,
                    "index": current_index,
                    "total": need_total,
                    "audio_position": 0.0,
                    "duration": duration,
                    "last_message": banner,
                }
                publish_status(status_base)

                def on_progress(position: float, reported_duration: float | None, *, _base=status_base) -> None:
                    nonlocal last_printed_second
                    live_duration = reported_duration if reported_duration is not None else _base.get("duration")
                    progress_line = f"{format_clock(position)} / {format_clock(live_duration)}"
                    second = int(position)
                    if verbose and second != last_printed_second:
                        if tty:
                            _print(progress_line, end="\r")
                        else:
                            _print(progress_line)
                        last_printed_second = second
                    payload = dict(_base)
                    payload["audio_position"] = float(position)
                    payload["duration"] = live_duration
                    if stop.should_stop():
                        payload["last_message"] = stop_request_message(pass_number)
                    else:
                        payload["last_message"] = _banner_message(
                            index=int(_base["index"]),
                            total=int(_base["total"]),
                            title=str(_base["title"]),
                            audio_position=float(position),
                            duration=live_duration if isinstance(live_duration, (int, float)) else None,
                            pass_number=pass_number,
                        )
                    publish_status(payload)

                def on_retry(
                    next_attempt: int,
                    max_attempts: int,
                    exc: BaseException,
                    *,
                    _base=status_base,
                ) -> None:
                    retry_message = (
                        f"Retrying {_base['title']} ({_base['sermon_id']}), "
                        f"attempt {next_attempt} of {max_attempts}, pass {pass_number}: {exc}"
                    )
                    payload = dict(_base)
                    payload["last_message"] = retry_message
                    publish_status(payload)

                if transcribe_fn is None:
                    if shared_model is None:
                        shared_model = load_model(
                            folder_model,
                            folder_device,
                            folder_compute,
                            cpu_threads=cpu_threads,
                        )
                started = time.monotonic()
                try:
                    transcript = transcribe_folder_with_retries(
                        folder,
                        title=title,
                        video_id=video_id,
                        model_name=folder_model,
                        language=folder_language,
                        device=folder_device,
                        compute_type=folder_compute,
                        cpu_threads=cpu_threads,
                        force=force,
                        model=shared_model,
                        transcribe_fn=transcribe_fn,
                        pass_number=pass_number,
                        on_progress=on_progress,
                        log=log_line,
                        on_retry=on_retry,
                    )
                except Exception as exc:
                    if verbose and tty:
                        _print("")
                    fail_message = f"Skipping {title} ({video_id}), pass {pass_number}: {exc}"
                    publish_status(
                        {
                            "status": "running",
                            "pass_number": pass_number,
                            "model": folder_model,
                            "device": folder_device,
                            "sermon_id": video_id,
                            "title": title,
                            "index": current_index,
                            "total": need_total,
                            "audio_position": None,
                            "duration": duration,
                            "last_message": fail_message,
                        },
                    )
                    batch.failures.append(
                        {
                            "id": video_id,
                            "title": title,
                            "folder": str(folder),
                            "error": str(exc),
                            "pass_number": pass_number,
                            "attempts": TRANSCRIBE_MAX_ATTEMPTS if is_retryable_transcribe_error(exc) else 1,
                            "retryable": is_retryable_transcribe_error(exc),
                        }
                    )
                    attempted.add(folder)
                    continue
                elapsed = time.monotonic() - started
                if verbose and tty:
                    _print("")
                segment_count = len(transcript.get("segments") or [])
                finish_message = (
                    f"Finished {title} ({video_id}): {segment_count} segments in {elapsed:.1f}s"
                )
                if verbose:
                    _print(finish_message)
                publish_status(
                    {
                        "status": "running",
                        "pass_number": pass_number,
                        "model": folder_model,
                        "device": folder_device,
                        "sermon_id": video_id,
                        "title": title,
                        "index": current_index,
                        "total": need_total,
                        "audio_position": transcript.get("duration") or duration,
                        "duration": transcript.get("duration") or duration,
                        "last_message": finish_message,
                    },
                )
                batch.results.append(_result_row(archive, folder, transcript, info))
                attempted.add(folder)
                if stop.should_stop():
                    publish_stop_request()
                    batch.stopped = True
                    break

            if batch.stopped or pass_number == 1 or not rescan_second_pass:
                break
        stop_heartbeat.set()
        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1)
        if batch.stopped:
            done_message = (
                f"Transcription pass {pass_number} stopped after the current sermon: "
                f"{len(batch.results)} succeeded."
            )
            if batch.failures:
                done_message = (
                    batch_summary_message(pass_number, len(batch.results), batch.failures)
                    + " Stopped after the current sermon."
                )
            status_name = "stopped"
        else:
            done_message = batch_summary_message(pass_number, len(batch.results), batch.failures)
            status_name = "error" if batch.failures else "done"
        if verbose:
            _print(done_message)
        publish_status(
            {
                "status": status_name,
                "pass_number": pass_number,
                "model": model_name,
                "device": resolved_device,
                "sermon_id": batch.results[-1]["id"] if batch.results else None,
                "title": None,
                "index": need_total,
                "total": need_total,
                "audio_position": None,
                "duration": None,
                "last_message": done_message,
            },
        )
    except KeyboardInterrupt:
        stop_heartbeat.set()
        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1)
        publish_status(
            {
                "status": "error",
                "pass_number": pass_number,
                "model": model_name,
                "device": resolved_device,
                "sermon_id": None,
                "title": None,
                "index": None,
                "total": None,
                "audio_position": None,
                "duration": None,
                "last_message": "Transcription interrupted.",
            },
        )
        raise
    except Exception as exc:
        stop_heartbeat.set()
        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1)
        publish_status(
            {
                "status": "error",
                "pass_number": pass_number,
                "model": model_name,
                "device": resolved_device,
                "sermon_id": None,
                "title": None,
                "index": None,
                "total": None,
                "audio_position": None,
                "duration": None,
                "last_message": str(exc),
            },
        )
        raise
    finally:
        stop.restore()
        clear_transcribe_stop(archive, pass_number)
        stop_heartbeat.set()
        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1)
    return batch


def _result_row(archive: Path, folder: Path, transcript: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    video_id = str(info.get("id") or folder.name.split("_", 1)[-1])
    refresh_from_folder(
        archive,
        video_id,
        folder,
        title=info.get("title"),
        channel=info.get("channel"),
        url=info.get("url"),
        upload_date=info.get("upload_date"),
        duration=info.get("duration") or transcript.get("duration"),
        language=transcript.get("language"),
        model=transcript.get("model"),
    )
    return {
        "id": video_id,
        "folder": str(folder),
        "language": transcript.get("language"),
        "model": transcript.get("model"),
        "segments": len(transcript.get("segments") or []),
    }


def load_machine_needed(folder: Path, force: bool) -> bool:
    return force or load_machine(folder) is None


def load_pass2_needed(folder: Path, force: bool) -> bool:
    return force or load_pass2(folder) is None
