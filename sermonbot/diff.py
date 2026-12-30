"""Compare two machine transcripts and write a reviewable difference list."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from sermonbot.paths import TRANSCRIPT_DIFF_JSON, TRANSCRIPT_DIFF_TXT
from sermonbot.transcript import flatten_words, load_json, load_machine, load_pass2, save_json, utc_now

TOKEN_CLEAN = re.compile(r"[^\w']+", re.UNICODE)


class DiffError(RuntimeError):
    pass


def token_key(word: str) -> str:
    return TOKEN_CLEAN.sub("", str(word or ""))


def comparable_words(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    words = []
    for item in flatten_words(transcript):
        text = str(item.get("word") or "").strip()
        if not text:
            continue
        words.append(item)
    if words:
        return words
    # Fall back to segment text when a transcript has no word timings.
    fallback: list[dict[str, Any]] = []
    for segment in transcript.get("segments") or []:
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or start)
        tokens = str(segment.get("text") or "").split()
        if not tokens:
            continue
        step = (end - start) / len(tokens) if end > start else 0.0
        for index, token in enumerate(tokens):
            fallback.append(
                {
                    "word": token,
                    "start": start + step * index,
                    "end": start + step * (index + 1) if step else end,
                }
            )
    return fallback


def _span_text(words: list[dict[str, Any]]) -> str:
    return " ".join(str(word.get("word") or "").strip() for word in words if str(word.get("word") or "").strip())


def _span_time(words: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    timed = [word for word in words if word.get("start") is not None]
    if not timed:
        return None, None
    start = float(timed[0].get("start") or 0.0)
    end = float(timed[-1].get("end") or start)
    return start, end


def format_timestamp(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    if seconds < 0:
        seconds = 0.0
    millis_total = int(round(seconds * 1000))
    hours, rem = divmod(millis_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def _span_block(
    tag: str,
    first_span: list[dict[str, Any]],
    second_span: list[dict[str, Any]],
    *,
    first_index: int,
    second_index: int,
) -> dict[str, Any]:
    first_start, first_end = _span_time(first_span)
    second_start, second_end = _span_time(second_span)
    start = first_start if first_start is not None else second_start
    end = first_end if first_end is not None else second_end
    return {
        "op": tag,
        "first": _span_text(first_span),
        "second": _span_text(second_span),
        "start": start,
        "end": end,
        "timestamp": format_timestamp(start),
        "first_start": first_start,
        "first_end": first_end,
        "second_start": second_start,
        "second_end": second_end,
        "first_index": first_index,
        "second_index": second_index,
    }


def _transcript_matcher(
    first: dict[str, Any],
    second: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], difflib.SequenceMatcher]:
    left = comparable_words(first)
    right = comparable_words(second)
    left_keys = [token_key(word.get("word") or "") for word in left]
    right_keys = [token_key(word.get("word") or "") for word in right]
    matcher = difflib.SequenceMatcher(a=left_keys, b=right_keys, autojunk=False)
    return left, right, matcher


def align_transcripts(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    sermon_id: str | None = None,
) -> dict[str, Any]:
    left, right, matcher = _transcript_matcher(first, second)
    blocks: list[dict[str, Any]] = []
    difference_count = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        block = _span_block(
            tag,
            left[i1:i2],
            right[j1:j2],
            first_index=i1,
            second_index=j1,
        )
        block["first_length"] = i2 - i1
        block["second_length"] = j2 - j1
        block["first_words"] = _span_words(left[i1:i2])
        block["second_words"] = _span_words(right[j1:j2])
        blocks.append(block)
        if tag != "equal":
            difference_count += 1
    return {
        "version": 1,
        "kind": "transcript-align",
        "sermon_id": sermon_id or first.get("sermon_id") or second.get("sermon_id"),
        "first_kind": first.get("kind") or "machine",
        "second_kind": second.get("kind") or "machine-pass2",
        "first_model": first.get("model"),
        "second_model": second.get("model"),
        "difference_count": difference_count,
        "remaining_count": difference_count,
        "resolved_count": 0,
        "blocks": blocks,
    }


def _span_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for word in words:
        text = str(word.get("word") or "").strip()
        if not text:
            continue
        item: dict[str, Any] = {"word": text}
        if word.get("start") is not None:
            item["start"] = float(word.get("start") or 0.0)
        if word.get("end") is not None:
            item["end"] = float(word.get("end") or item.get("start") or 0.0)
        items.append(item)
    return items


def compare_transcripts(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    sermon_id: str | None = None,
) -> dict[str, Any]:
    left, right, matcher = _transcript_matcher(first, second)
    differences: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        differences.append(
            _span_block(
                tag,
                left[i1:i2],
                right[j1:j2],
                first_index=i1,
                second_index=j1,
            )
        )
    return {
        "version": 1,
        "kind": "transcript-diff",
        "sermon_id": sermon_id or first.get("sermon_id") or second.get("sermon_id"),
        "first_kind": first.get("kind") or "machine",
        "second_kind": second.get("kind") or "machine-pass2",
        "first_model": first.get("model"),
        "second_model": second.get("model"),
        "created_at": utc_now(),
        "difference_count": len(differences),
        "differences": differences,
    }


def diff_text(payload: dict[str, Any]) -> str:
    lines = [
        "Transcript differences",
        "These are spans where the first and second machine transcripts disagree.",
        "Review only these spans. Matching words are omitted.",
        "",
    ]
    differences = payload.get("differences") or []
    if not differences:
        lines.append("The two transcripts match.")
        lines.append("")
        return "\n".join(lines)
    for index, item in enumerate(differences, start=1):
        stamp = item.get("timestamp") or "no timestamp"
        op = item.get("op") or "replace"
        first = item.get("first") or "—"
        second = item.get("second") or "—"
        lines.append(f"{index}. [{stamp}] {op}")
        lines.append(f"   first:  {first}")
        lines.append(f"   second: {second}")
        lines.append("")
    return "\n".join(lines)


def diff_paths(folder: Path) -> tuple[Path, Path]:
    return folder / TRANSCRIPT_DIFF_JSON, folder / TRANSCRIPT_DIFF_TXT


def load_diff(folder: Path) -> dict[str, Any] | None:
    path = folder / TRANSCRIPT_DIFF_JSON
    return load_json(path) if path.is_file() else None


def write_diff(folder: Path, payload: dict[str, Any]) -> dict[str, Any]:
    json_path, txt_path = diff_paths(folder)
    save_json(json_path, payload)
    txt_path.write_text(diff_text(payload), encoding="utf-8")
    return payload


def diff_folder(folder: Path) -> dict[str, Any]:
    first = load_machine(folder)
    second = load_pass2(folder)
    if first is None:
        raise DiffError(f"Missing first machine transcript in {folder}")
    if second is None:
        raise DiffError(
            f"Missing second-pass transcript in {folder}. Run sermonbot transcribe --second-pass first."
        )
    payload = compare_transcripts(first, second, sermon_id=first.get("sermon_id"))
    return write_diff(folder, payload)


def diff_archive(archive: Path, sermon_id: str | None = None) -> list[dict[str, Any]]:
    from sermonbot.audio import iter_sermon_folders

    results = []
    for folder in iter_sermon_folders(archive, sermon_id):
        if load_machine(folder) is None or load_pass2(folder) is None:
            if sermon_id:
                diff_folder(folder)
            continue
        payload = diff_folder(folder)
        results.append(
            {
                "id": payload.get("sermon_id") or folder.name.split("_", 1)[-1],
                "folder": str(folder),
                "difference_count": payload.get("difference_count") or 0,
            }
        )
    return results
