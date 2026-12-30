"""Machine and corrected transcripts, plus plain-text and SRT exports."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sermonbot.paths import (
    CORRECTED_TRANSCRIPT,
    MACHINE_PASS2_TRANSCRIPT,
    MACHINE_TRANSCRIPT,
    TRANSCRIPT_SRT,
    TRANSCRIPT_TXT,
)

WORD_SPLIT = re.compile(r"\s+")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp.replace(path)


def machine_path(folder: Path) -> Path:
    return folder / MACHINE_TRANSCRIPT


def pass2_path(folder: Path) -> Path:
    return folder / MACHINE_PASS2_TRANSCRIPT


def corrected_path(folder: Path) -> Path:
    return folder / CORRECTED_TRANSCRIPT


def load_machine(folder: Path) -> dict[str, Any] | None:
    path = machine_path(folder)
    return load_json(path) if path.is_file() else None


def load_pass2(folder: Path) -> dict[str, Any] | None:
    path = pass2_path(folder)
    return load_json(path) if path.is_file() else None


def load_corrected(folder: Path) -> dict[str, Any] | None:
    path = corrected_path(folder)
    return load_json(path) if path.is_file() else None


def working_transcript(folder: Path) -> dict[str, Any] | None:
    return load_corrected(folder) or load_machine(folder)


def iter_words(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for segment in transcript.get("segments") or []:
        for word in segment.get("words") or []:
            words.append(word)
    return words


def flatten_words(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for seg_index, segment in enumerate(transcript.get("segments") or []):
        for word_index, word in enumerate(segment.get("words") or []):
            item = dict(word)
            item["segment_index"] = seg_index
            item["word_index"] = word_index
            flat.append(item)
    return flat


def segment_text(segment: dict[str, Any]) -> str:
    words = segment.get("words") or []
    if words:
        return " ".join(str(word.get("word") or "").strip() for word in words if str(word.get("word") or "").strip())
    return str(segment.get("text") or "").strip()


def rebuild_segment_texts(transcript: dict[str, Any]) -> dict[str, Any]:
    updated = deepcopy(transcript)
    for segment in updated.get("segments") or []:
        segment["text"] = segment_text(segment)
        words = segment.get("words") or []
        if words:
            segment["start"] = words[0].get("start", segment.get("start"))
            segment["end"] = words[-1].get("end", segment.get("end"))
    return updated


def plain_text(transcript: dict[str, Any]) -> str:
    paragraphs = [segment_text(segment) for segment in transcript.get("segments") or []]
    return "\n\n".join(part for part in paragraphs if part).strip() + ("\n" if paragraphs else "")


def srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    millis_total = int(round(seconds * 1000))
    hours, rem = divmod(millis_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def to_srt(transcript: dict[str, Any]) -> str:
    blocks: list[str] = []
    index = 1
    for segment in transcript.get("segments") or []:
        text = segment_text(segment)
        if not text:
            continue
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or start)
        if end < start:
            end = start
        blocks.append(
            f"{index}\n{srt_timestamp(start)} --> {srt_timestamp(end)}\n{text}\n"
        )
        index += 1
    return "\n".join(blocks)


def write_exports(folder: Path, transcript: dict[str, Any]) -> None:
    rebuilt = rebuild_segment_texts(transcript)
    (folder / TRANSCRIPT_TXT).write_text(plain_text(rebuilt), encoding="utf-8")
    (folder / TRANSCRIPT_SRT).write_text(to_srt(rebuilt), encoding="utf-8")


def save_machine(folder: Path, transcript: dict[str, Any]) -> dict[str, Any]:
    rebuilt = rebuild_segment_texts(transcript)
    rebuilt["kind"] = "machine"
    rebuilt["pass"] = 1
    rebuilt["updated_at"] = utc_now()
    save_json(machine_path(folder), rebuilt)
    if load_corrected(folder) is None:
        write_exports(folder, rebuilt)
    return rebuilt


def save_pass2(folder: Path, transcript: dict[str, Any]) -> dict[str, Any]:
    machine_file = machine_path(folder)
    if not machine_file.is_file():
        raise FileNotFoundError(f"No first machine transcript in {folder}")
    machine_before = machine_file.read_bytes()
    rebuilt = rebuild_segment_texts(transcript)
    rebuilt["kind"] = "machine-pass2"
    rebuilt["pass"] = 2
    rebuilt["updated_at"] = utc_now()
    save_json(pass2_path(folder), rebuilt)
    if machine_file.read_bytes() != machine_before:
        raise RuntimeError("First machine transcript changed during second-pass save")
    return rebuilt


def normalize_corrected(payload: dict[str, Any], machine: dict[str, Any] | None) -> dict[str, Any]:
    corrected = rebuild_segment_texts(payload)
    corrected["kind"] = "corrected"
    corrected["updated_at"] = utc_now()
    if machine:
        corrected.setdefault("sermon_id", machine.get("sermon_id"))
        corrected.setdefault("model", machine.get("model"))
        corrected.setdefault("language", machine.get("language"))
        corrected.setdefault("duration", machine.get("duration"))
    for segment in corrected.get("segments") or []:
        for word in segment.get("words") or []:
            word["word"] = str(word.get("word") or "").strip()
            # Edited words are the reviewer's text. Do not treat the old
            # probability as a new score for the corrected wording.
            if word.get("edited"):
                word.pop("probability", None)
    return corrected


def save_corrected(folder: Path, payload: dict[str, Any]) -> dict[str, Any]:
    machine = load_machine(folder)
    if machine is None:
        raise FileNotFoundError(f"No machine transcript in {folder}")
    machine_before = machine_path(folder).read_bytes()
    corrected = normalize_corrected(payload, machine)
    save_json(corrected_path(folder), corrected)
    write_exports(folder, corrected)
    if machine_path(folder).read_bytes() != machine_before:
        raise RuntimeError("Machine transcript changed during corrected save")
    return corrected


def transcript_search_text(folder: Path) -> str:
    working = working_transcript(folder)
    if working:
        return plain_text(working)
    txt = folder / TRANSCRIPT_TXT
    if txt.is_file():
        return txt.read_text(encoding="utf-8")
    return ""


def build_machine_transcript(
    *,
    sermon_id: str,
    model: str,
    language: str,
    language_probability: float | None,
    duration: float | None,
    segments: list[dict[str, Any]],
    settings: dict[str, Any] | None = None,
    pass_number: int = 1,
) -> dict[str, Any]:
    payload = {
        "version": 1,
        "kind": "machine" if pass_number == 1 else "machine-pass2",
        "pass": pass_number,
        "sermon_id": sermon_id,
        "model": model,
        "language": language,
        "language_probability": language_probability,
        "duration": duration,
        "created_at": utc_now(),
        "segments": segments,
    }
    if settings:
        payload["settings"] = settings
    return rebuild_segment_texts(payload)


def transcription_settings(transcript: dict[str, Any] | None) -> dict[str, Any]:
    transcript = transcript or {}
    stored = dict(transcript.get("settings") or {})
    return {
        "model": stored.get("model") or transcript.get("model"),
        "language": stored.get("language") or transcript.get("language"),
        "device": stored.get("device"),
        "compute_type": stored.get("compute_type"),
        "vad_filter": stored.get("vad_filter", True),
        "word_timestamps": stored.get("word_timestamps", True),
    }
