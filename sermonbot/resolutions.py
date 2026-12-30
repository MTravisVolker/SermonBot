"""Save pass-disagreement choices into the corrected transcript."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from sermonbot.diff import align_transcripts, comparable_words, token_key
from sermonbot.paths import TRANSCRIPT_RESOLUTIONS
from sermonbot.transcript import (
    flatten_words,
    load_corrected,
    load_json,
    load_machine,
    load_pass2,
    save_corrected,
    save_json,
    utc_now,
    working_transcript,
)

WORD_SPLIT_SOURCES = {"first", "second", "custom"}


class ResolutionError(ValueError):
    pass


def resolutions_path(folder: Path) -> Path:
    return folder / TRANSCRIPT_RESOLUTIONS


def load_resolutions(folder: Path) -> dict[str, Any]:
    path = resolutions_path(folder)
    if path.is_file():
        payload = load_json(path)
        payload.setdefault("resolutions", [])
        return payload
    return {
        "version": 1,
        "kind": "transcript-resolutions",
        "resolutions": [],
    }


def save_resolutions(folder: Path, payload: dict[str, Any]) -> dict[str, Any]:
    stored = {
        "version": 1,
        "kind": "transcript-resolutions",
        "sermon_id": payload.get("sermon_id"),
        "updated_at": utc_now(),
        "resolutions": list(payload.get("resolutions") or []),
    }
    save_json(resolutions_path(folder), stored)
    return stored


def _span_key(item: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (item.get("op"), item.get("first_index"), item.get("second_index"))


def _find_resolution(payload: dict[str, Any], block: dict[str, Any]) -> dict[str, Any] | None:
    key = _span_key(block)
    for item in payload.get("resolutions") or []:
        if _span_key(item) == key:
            return item
    return None


def _split_words(text: str) -> list[str]:
    return [part for part in str(text or "").split() if part]


def _join_words(words: list[str]) -> str:
    return " ".join(words)


def overlay_resolutions(align: dict[str, Any], resolutions: dict[str, Any] | None) -> dict[str, Any]:
    payload = deepcopy(align)
    stored = resolutions or {"resolutions": []}
    remaining = 0
    resolved = 0
    for block in payload.get("blocks") or []:
        if block.get("op") == "equal":
            block["resolved"] = False
            continue
        match = _find_resolution(stored, block)
        if match is None:
            block["resolved"] = False
            remaining += 1
            continue
        block["resolved"] = True
        block["chosen"] = match.get("text") or ""
        block["source"] = match.get("source")
        block["chosen_words"] = _display_words(block, str(match.get("text") or ""))
        resolved += 1
    payload["difference_count"] = remaining + resolved
    payload["remaining_count"] = remaining
    payload["resolved_count"] = resolved
    payload["resolutions"] = list(stored.get("resolutions") or [])
    return payload


def _display_words(block: dict[str, Any], text: str) -> list[dict[str, Any]]:
    tokens = _split_words(text)
    if not tokens:
        return []
    start = block.get("first_start")
    end = block.get("first_end")
    if start is None:
        start = block.get("second_start")
        end = block.get("second_end")
    if start is None:
        start = block.get("start") or 0.0
        end = block.get("end") if block.get("end") is not None else start
    start_f = float(start)
    end_f = float(end if end is not None else start_f)
    return _timed_words(tokens, start_f, end_f)


def aligned_with_resolutions(folder: Path, sermon_id: str | None = None) -> dict[str, Any]:
    first = load_machine(folder)
    second = load_pass2(folder)
    if first is None:
        raise FileNotFoundError(f"No machine transcript in {folder}")
    if second is None:
        raise FileNotFoundError(f"No second-pass transcript in {folder}")
    align = align_transcripts(first, second, sermon_id=sermon_id or first.get("sermon_id"))
    return overlay_resolutions(align, load_resolutions(folder))


def _find_block(align: dict[str, Any], op: str, first_index: int, second_index: int) -> dict[str, Any]:
    for block in align.get("blocks") or []:
        if (
            block.get("op") == op
            and int(block.get("first_index") or 0) == first_index
            and int(block.get("second_index") or 0) == second_index
        ):
            return block
    raise ResolutionError("That disagreement is no longer in the alignment.")


def _chosen_text(block: dict[str, Any], source: str, text: str | None) -> str:
    if source == "first":
        return str(block.get("first") or "")
    if source == "second":
        return str(block.get("second") or "")
    if source == "custom":
        if text is None:
            raise ResolutionError("Type the corrected wording for this span.")
        return str(text).strip()
    raise ResolutionError("Choose first, second, or a typed correction.")


def _working_copy(folder: Path) -> dict[str, Any]:
    corrected = load_corrected(folder)
    if corrected is not None:
        return deepcopy(corrected)
    machine = load_machine(folder)
    if machine is None:
        raise FileNotFoundError(f"No machine transcript in {folder}")
    return deepcopy(machine)


def _same_structure(working: dict[str, Any], first: dict[str, Any]) -> bool:
    return len(comparable_words(working)) == len(comparable_words(first))


def _word_text(word: dict[str, Any]) -> str:
    return str(word.get("word") or "").strip()


def _span_matches(words: list[dict[str, Any]], start: int, length: int, expected: str) -> bool:
    if start < 0 or length < 0 or start + length > len(words):
        return False
    actual = _join_words([_word_text(word) for word in words[start : start + length]])
    if not expected:
        return length == 0
    return token_key(actual) == token_key(expected) or actual == expected


def _search_span(
    words: list[dict[str, Any]],
    expected: str,
    timestamp: float | None,
    length: int,
) -> int | None:
    tokens = _split_words(expected)
    if not tokens:
        return None
    needle = [token_key(token) for token in tokens]
    width = length if length > 0 else len(tokens)
    best: tuple[float, int] | None = None
    for index in range(0, len(words) - width + 1):
        window = words[index : index + width]
        keys = [token_key(_word_text(word)) for word in window]
        joined = token_key(_join_words([_word_text(word) for word in window]))
        if keys != needle and joined != token_key(expected):
            continue
        start = window[0].get("start")
        distance = abs(float(start) - timestamp) if start is not None and timestamp is not None else 0.0
        if best is None or distance < best[0]:
            best = (distance, index)
    return None if best is None else best[1]


def _insert_index_by_time(words: list[dict[str, Any]], timestamp: float | None) -> int:
    if timestamp is None:
        return len(words)
    for index, word in enumerate(words):
        start = word.get("start")
        if start is not None and float(start) >= timestamp:
            return index
    return len(words)


def _locate_span(
    working: dict[str, Any],
    first: dict[str, Any],
    block: dict[str, Any],
    previous: dict[str, Any] | None,
) -> tuple[int, int]:
    words = comparable_words(working)
    first_index = int(block.get("first_index") or 0)
    first_length = int(block.get("first_length") or 0)
    timestamp = block.get("first_start")
    if timestamp is None:
        timestamp = block.get("start")
    timestamp_f = float(timestamp) if timestamp is not None else None

    if previous is not None:
        previous_text = str(previous.get("text") or "")
        previous_tokens = _split_words(previous_text)
        previous_length = len(previous_tokens)
        if _same_structure(working, first) and first_length == previous_length:
            if _span_matches(words, first_index, first_length, previous_text) or previous_length == 0:
                return first_index, previous_length
        found = _search_span(words, previous_text, timestamp_f, previous_length)
        if found is not None:
            return found, previous_length
        if previous_length == 0:
            if _same_structure(working, first):
                return min(first_index, len(words)), 0
            return _insert_index_by_time(words, timestamp_f), 0

    if _same_structure(working, first):
        return min(first_index, len(words)), first_length

    if first_length == 0:
        return _insert_index_by_time(words, timestamp_f), 0

    found = _search_span(words, str(block.get("first") or ""), timestamp_f, first_length)
    if found is not None:
        return found, first_length
    # The disagreed words may have been deleted from the corrected transcript.
    # Place the chosen wording at the original time instead of refusing the choice.
    return _insert_index_by_time(words, timestamp_f), 0


def _timed_words(tokens: list[str], start: float, end: float) -> list[dict[str, Any]]:
    if not tokens:
        return []
    if end < start:
        end = start
    step = (end - start) / len(tokens) if tokens else 0.0
    words = []
    for index, token in enumerate(tokens):
        word_start = start + step * index
        word_end = start + step * (index + 1) if step else end
        words.append(
            {
                "word": token,
                "start": word_start,
                "end": word_end,
                "edited": True,
            }
        )
    return words


def _span_time_range(
    current_words: list[dict[str, Any]],
    block: dict[str, Any],
) -> tuple[float, float]:
    timed = [word for word in current_words if word.get("start") is not None]
    if timed:
        start = float(timed[0].get("start") or 0.0)
        end = float(timed[-1].get("end") or start)
        return start, end
    start = block.get("first_start")
    end = block.get("first_end")
    if start is None:
        start = block.get("second_start")
        end = block.get("second_end")
    if start is None:
        start = block.get("start") or 0.0
        end = block.get("end") if block.get("end") is not None else start
    return float(start), float(end if end is not None else start)


def _replacement_words(
    current_words: list[dict[str, Any]],
    tokens: list[str],
    block: dict[str, Any],
    source: str,
) -> list[dict[str, Any]]:
    if not tokens:
        return []
    if source == "first" and len(tokens) == len(current_words):
        kept = []
        for word, token in zip(current_words, tokens, strict=True):
            item = {
                "word": token,
                "start": word.get("start"),
                "end": word.get("end"),
                "edited": True,
            }
            kept.append(item)
        return kept
    if len(tokens) == len(current_words) and current_words:
        kept = []
        for word, token in zip(current_words, tokens, strict=True):
            kept.append(
                {
                    "word": token,
                    "start": word.get("start"),
                    "end": word.get("end"),
                    "edited": True,
                }
            )
        return kept
    start, end = _span_time_range(current_words, block)
    if source == "second" and len(tokens) == len(block.get("second_words") or []):
        second_words = block.get("second_words") or []
        if second_words and all(item.get("start") is not None for item in second_words):
            return [
                {
                    "word": token,
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "edited": True,
                }
                for token, item in zip(tokens, second_words, strict=True)
            ]
    return _timed_words(tokens, start, end)


def _rebuild_from_slots(transcript: dict[str, Any], slots: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    updated = deepcopy(transcript)
    segments = updated.get("segments") or []
    if not segments:
        segments = [{"id": 0, "start": 0.0, "end": 0.0, "text": "", "words": []}]
        updated["segments"] = segments
    for segment in segments:
        segment["words"] = []
    for seg_index, word in slots:
        index = min(max(seg_index, 0), len(segments) - 1)
        segments[index].setdefault("words", []).append(word)
    for segment in segments:
        words = segment.get("words") or []
        if not words:
            segment["text"] = ""
    return updated


def _apply_to_working(
    working: dict[str, Any],
    start: int,
    length: int,
    new_words: list[dict[str, Any]],
) -> dict[str, Any]:
    flat = flatten_words(working)
    slots: list[tuple[int, dict[str, Any]]] = []
    for word in flat:
        if not str(word.get("word") or "").strip():
            continue
        item = {key: value for key, value in word.items() if key not in {"segment_index", "word_index"}}
        slots.append((int(word.get("segment_index") or 0), item))

    if start < 0 or length < 0 or start + length > len(slots):
        raise ResolutionError("Could not apply that choice to the corrected transcript.")

    if length:
        insert_seg = slots[start][0]
    elif start < len(slots):
        insert_seg = slots[start][0]
    elif slots:
        insert_seg = slots[-1][0]
    else:
        insert_seg = 0

    replacement = [(insert_seg, word) for word in new_words]
    slots[start : start + length] = replacement
    return _rebuild_from_slots(working, slots)


def resolve_span(
    folder: Path,
    *,
    op: str,
    first_index: int,
    second_index: int,
    source: str,
    text: str | None = None,
    sermon_id: str | None = None,
) -> dict[str, Any]:
    first = load_machine(folder)
    second = load_pass2(folder)
    if first is None:
        raise FileNotFoundError(f"No machine transcript in {folder}")
    if second is None:
        raise FileNotFoundError("second-pass transcript not found. Run the second transcription pass.")
    source = str(source or "").strip()
    if source not in WORD_SPLIT_SOURCES:
        raise ResolutionError("Choose first, second, or a typed correction.")
    op = str(op or "").strip()
    if op == "equal":
        raise ResolutionError("Matching spans do not need a resolution.")

    machine_before = (folder / "transcript.machine.json").read_bytes()
    pass2_file = folder / "transcript.machine.pass2.json"
    pass2_before = pass2_file.read_bytes() if pass2_file.is_file() else None

    align = align_transcripts(first, second, sermon_id=sermon_id or first.get("sermon_id"))
    block = _find_block(align, op, int(first_index), int(second_index))
    chosen = _chosen_text(block, source, text)
    tokens = _split_words(chosen)

    stored = load_resolutions(folder)
    previous = _find_resolution(stored, block)
    working = _working_copy(folder)
    start, length = _locate_span(working, first, block, previous)
    current_words = comparable_words(working)[start : start + length]
    new_words = _replacement_words(current_words, tokens, block, source)
    updated = _apply_to_working(working, start, length, new_words)
    save_corrected(folder, updated)

    entry = {
        "op": block.get("op"),
        "first_index": block.get("first_index"),
        "second_index": block.get("second_index"),
        "first_length": block.get("first_length"),
        "second_length": block.get("second_length"),
        "text": _join_words(tokens) if tokens else "",
        "source": source,
    }
    remaining = [item for item in stored.get("resolutions") or [] if _span_key(item) != _span_key(block)]
    remaining.append(entry)
    remaining.sort(key=lambda item: (int(item.get("first_index") or 0), int(item.get("second_index") or 0)))
    stored["sermon_id"] = sermon_id or first.get("sermon_id")
    stored["resolutions"] = remaining
    save_resolutions(folder, stored)

    if (folder / "transcript.machine.json").read_bytes() != machine_before:
        raise RuntimeError("Machine transcript changed during resolution save")
    if pass2_before is not None and pass2_file.read_bytes() != pass2_before:
        raise RuntimeError("Second-pass transcript changed during resolution save")

    payload = overlay_resolutions(align, load_resolutions(folder))
    payload["working"] = working_transcript(folder)
    payload["ok"] = True
    return payload
