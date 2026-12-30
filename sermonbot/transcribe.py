"""Local faster-whisper transcription with word timestamps and probability."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sermonbot.audio import iter_sermon_folders
from sermonbot.catalog import get_sermon, refresh_from_folder
from sermonbot.paths import AUDIO_ASR, SOURCE_INFO, TRANSCRIBE_STATUS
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
STATUS_STALE_SECONDS = 120

ProgressFn = Callable[[float, float | None], None]


class TranscribeError(RuntimeError):
    pass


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
                try:
                    os.add_dll_directory(path)
                except (AttributeError, OSError):
                    pass
                os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            else:
                library_dirs.append(path)
            added.append(path)
    if library_dirs:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        prefix = os.pathsep.join(library_dirs)
        os.environ["LD_LIBRARY_PATH"] = prefix if not current else prefix + os.pathsep + current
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


def load_model(model_name: str, device: str, compute_type: str):
    prepare_cuda_runtime()
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscribeError(
            "faster-whisper is not installed. Run: pip install -e ."
        ) from exc
    return WhisperModel(model_name, device=device, compute_type=compute_type)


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


def status_path(archive: Path) -> Path:
    return Path(archive) / TRANSCRIBE_STATUS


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


def write_transcribe_status(archive: Path, payload: dict[str, Any]) -> dict[str, Any]:
    record = dict(payload)
    record["updated_at"] = utc_now_iso()
    path = status_path(archive)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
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


def read_transcribe_status(archive: Path, *, now: datetime | None = None) -> dict[str, Any]:
    path = status_path(archive)
    if not path.is_file():
        return idle_status()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return idle_status()
    if not isinstance(payload, dict):
        return idle_status()
    if status_is_stale(payload, now=now):
        idle = idle_status()
        idle["last_message"] = "No transcription is running."
        return idle
    return payload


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
    vad_filter: bool = True,
    word_timestamps: bool = True,
    model: Any = None,
    pass_number: int = 1,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    resolved_device = detect_device(device)
    resolved_compute = compute_type_for(resolved_device, compute_type)
    whisper = model or load_model(model_name, resolved_device, resolved_compute)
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
        device = saved.get("device") or device
        compute_type = saved.get("compute_type") or compute_type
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


def transcribe_archive(
    archive: Path,
    sermon_id: str | None = None,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    device: str | None = None,
    compute_type: str | None = None,
    force: bool = False,
    pass_number: int = 1,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    results = []
    shared_model = None
    resolved_device = detect_device(device)
    resolved_compute = compute_type_for(resolved_device, compute_type)
    planned: list[tuple[Path, bool]] = []
    try:
        for folder in iter_sermon_folders(archive, sermon_id):
            if pass_number == 2 and load_machine(folder) is None:
                if sermon_id:
                    raise TranscribeError(
                        f"No first machine transcript in {folder}. Run the first transcription before the second pass."
                    )
                continue
            planned.append((folder, _pass_needed(folder, pass_number, force)))
        need_total = sum(1 for _, needed in planned if needed)
        start_message = (
            f"Transcribing {need_total} sermon(s) with {model_name} on {resolved_device}, pass {pass_number}"
        )
        if verbose:
            _print(start_message)
        write_transcribe_status(
            archive,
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
        current_index = 0
        last_printed_second: int | None = None
        tty = sys.stdout.isatty()

        for folder, needed in planned:
            folder_model = model_name
            folder_language = language
            folder_device = resolved_device
            folder_compute = resolved_compute
            if pass_number == 2:
                first = load_machine(folder)
                if first is None:
                    continue
                saved = transcription_settings(first)
                folder_model = str(saved.get("model") or first.get("model") or model_name)
                folder_language = str(saved.get("language") or first.get("language") or language)
                folder_device = detect_device(saved.get("device") or device)
                folder_compute = compute_type_for(folder_device, saved.get("compute_type") or compute_type)
            video_id, title, info = sermon_identity(folder)
            duration = sermon_duration(archive, folder, info)
            if not needed:
                skip_kind = "second-pass transcript" if pass_number == 2 else "transcript"
                skip_message = f"Skipped {title} ({video_id}), already has {skip_kind}, pass {pass_number}"
                if verbose:
                    _print(skip_message)
                write_transcribe_status(
                    archive,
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
            else:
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
                write_transcribe_status(archive, status_base)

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
                    payload["last_message"] = _banner_message(
                        index=int(_base["index"]),
                        total=int(_base["total"]),
                        title=str(_base["title"]),
                        audio_position=float(position),
                        duration=live_duration if isinstance(live_duration, (int, float)) else None,
                        pass_number=pass_number,
                    )
                    write_transcribe_status(archive, payload)

                if needed and transcribe_fn is None:
                    if shared_model is None:
                        shared_model = load_model(folder_model, folder_device, folder_compute)
                started = time.monotonic()
                transcript = transcribe_folder(
                    folder,
                    model_name=folder_model,
                    language=folder_language,
                    device=folder_device,
                    compute_type=folder_compute,
                    force=force,
                    model=shared_model,
                    transcribe_fn=transcribe_fn,
                    pass_number=pass_number,
                    on_progress=on_progress,
                )
                elapsed = time.monotonic() - started
                if verbose and tty:
                    _print("")
                segment_count = len(transcript.get("segments") or [])
                finish_message = (
                    f"Finished {title} ({video_id}): {segment_count} segments in {elapsed:.1f}s"
                )
                if verbose:
                    _print(finish_message)
                write_transcribe_status(
                    archive,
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
                results.append(_result_row(archive, folder, transcript, info))
                continue
            transcript = transcribe_folder(
                folder,
                model_name=folder_model,
                language=folder_language,
                device=folder_device,
                compute_type=folder_compute,
                force=force,
                model=shared_model,
                transcribe_fn=transcribe_fn,
                pass_number=pass_number,
            )
            results.append(_result_row(archive, folder, transcript, info))
        done_message = f"Transcription pass {pass_number} finished."
        write_transcribe_status(
            archive,
            {
                "status": "done",
                "pass_number": pass_number,
                "model": model_name,
                "device": resolved_device,
                "sermon_id": results[-1]["id"] if results else None,
                "title": None,
                "index": need_total,
                "total": need_total,
                "audio_position": None,
                "duration": None,
                "last_message": done_message,
            },
        )
    except Exception as exc:
        write_transcribe_status(
            archive,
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
    return results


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
