"""Local faster-whisper transcription with word timestamps and probability."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from sermonbot.audio import iter_sermon_folders
from sermonbot.catalog import refresh_from_folder
from sermonbot.paths import AUDIO_ASR, SOURCE_INFO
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
    segments: list[dict[str, Any]] = []
    for index, segment in enumerate(segments_iter):
        words = words_from_segment(segment)
        segments.append(
            {
                "id": index,
                "start": float(getattr(segment, "start", 0.0) or 0.0),
                "end": float(getattr(segment, "end", 0.0) or 0.0),
                "text": str(getattr(segment, "text", "") or "").strip(),
                "avg_logprob": getattr(segment, "avg_logprob", None),
                "words": words,
            }
        )
    duration = getattr(info, "duration", None)
    language_probability = getattr(info, "language_probability", None)
    detected = getattr(info, "language", None) or language
    return build_machine_transcript(
        sermon_id=sermon_id,
        model=model_name,
        language=detected,
        language_probability=float(language_probability) if language_probability is not None else None,
        duration=float(duration) if duration is not None else None,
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
    transcript = worker(
        asr,
        sermon_id=sermon_id,
        model_name=model_name,
        language=language,
        device=device,
        compute_type=compute_type,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        model=model,
        pass_number=pass_number,
    )
    if pass_number == 2:
        return save_pass2(folder, transcript)
    return save_machine(folder, transcript)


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
) -> list[dict[str, Any]]:
    results = []
    shared_model = None
    resolved_device = detect_device(device)
    resolved_compute = compute_type_for(resolved_device, compute_type)
    for folder in iter_sermon_folders(archive, sermon_id):
        folder_model = model_name
        folder_language = language
        folder_device = resolved_device
        folder_compute = resolved_compute
        if pass_number == 2:
            first = load_machine(folder)
            if first is None:
                if sermon_id:
                    raise TranscribeError(
                        f"No first machine transcript in {folder}. Run the first transcription before the second pass."
                    )
                continue
            saved = transcription_settings(first)
            folder_model = str(saved.get("model") or first.get("model") or model_name)
            folder_language = str(saved.get("language") or first.get("language") or language)
            folder_device = detect_device(saved.get("device") or device)
            folder_compute = compute_type_for(folder_device, saved.get("compute_type") or compute_type)
        needed = (
            load_pass2_needed(folder, force)
            if pass_number == 2
            else load_machine_needed(folder, force)
        )
        if needed and transcribe_fn is None:
            if shared_model is None:
                shared_model = load_model(folder_model, folder_device, folder_compute)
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
        info = {}
        info_path = folder / SOURCE_INFO
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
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
        results.append(
            {
                "id": video_id,
                "folder": str(folder),
                "language": transcript.get("language"),
                "model": transcript.get("model"),
                "segments": len(transcript.get("segments") or []),
            }
        )
    return results


def load_machine_needed(folder: Path, force: bool) -> bool:
    return force or load_machine(folder) is None


def load_pass2_needed(folder: Path, force: bool) -> bool:
    return force or load_pass2(folder) is None
