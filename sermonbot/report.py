"""Sermon analysis reports from the Grok API."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

from sermonbot.audio import iter_sermon_folders
from sermonbot.paths import REPORT_JSON, REPORT_MD, SOURCE_INFO
from sermonbot.transcript import (
    flatten_words,
    load_corrected,
    load_json,
    load_machine,
    plain_text,
    save_json,
    utc_now,
    working_transcript,
)

# Current Grok inference docs: https://api.grok.com/v1, Bearer auth, grok-4.7.
DEFAULT_BASE_URL = "https://api.grok.com/v1"
DEFAULT_MODEL = "grok-4.7"
PRIMARY_API_KEY_ENV = "XAI_API_KEY"
FALLBACK_API_KEY_ENV = "SERMONBOT_LLM_API_KEY"
ADDRESSEE_GROUPS = {"men", "women", "both", "unspecified"}
REBUKE_KINDS = {"rebuke", "admonishment"}
CHUNK_CHARS = 12000
# A few paragraphs of surrounding sentences, so a rebuke or claim that
# crosses a chunk boundary is still visible in one request.
OVERLAP_CHARS = 2400
CONTEXT_CHARS = 2400
DISCLAIMER = (
    "These notes are model suggestions with quotes, not settled findings. "
    "Doctrine notes cite Bible passages the model named. They are not a ruling "
    "from a confession or tradition."
)

SYSTEM_PROMPT = """You are reviewing one sermon transcript. Answer only from this transcript. Return JSON only.

Your job is to gather evidence for three questions:
1. How does this sermon speak about men, and which statements are hostile, belittling, or one-sided against men?
2. Which claims in the sermon appear not to align with the Bible?
3. Every rebuke or admonishment: who is addressed, and is that men, women, both, or unspecified?

Definitions:
- A rebuke or admonishment is a correction, warning, charge of sin, or call to repent directed at a person or group. Ordinary teaching, reading Scripture, prayer, and encouragement are not rebukes unless the speaker is correcting the hearers.
- Hostile or belittling toward men means the speaker mocks, demeans, stereotypes, blames, or treats men as inferior or uniquely guilty. A neutral mention of men is not hostile.
- Do not treat the speaker’s quotation of the Bible, or a quotation of someone else, as the speaker’s own claim unless the speaker adopts it.
- Mark addressee_group as men or women only when the transcript names or clearly addresses that group. Otherwise use unspecified. Do not guess gender from a name alone.
- The Bible is the standard for doctrine. Do not use a creed, confession, or church tradition. If a claim is debatable, say so in the note and still quote it.
- Copy every quote exactly from the transcript. If you cannot quote it, leave it out.
- These are review notes, not settled findings. Do not assume sermons rebuke men more than women. Count what the transcript supports.

Return this shape:
{
  "men_language": [
    {
      "quote": "exact words from the transcript",
      "note": "what the statement says about men",
      "hostile_or_belittling": true,
      "why": "the words that make it hostile or belittling, or why it is only a mention"
    }
  ],
  "doctrine_claims": [
    {
      "quote": "exact words from the transcript",
      "claim": "the speaker's claim in one sentence",
      "bible_passages": ["Book chapter:verse"],
      "passage_text": "the Bible wording you are relying on",
      "note": "why the claim appears not to align, or why the conflict is uncertain"
    }
  ],
  "rebukes": [
    {
      "quote": "exact words from the transcript",
      "addressee": "who is addressed",
      "addressee_group": "men|women|both|unspecified",
      "kind": "rebuke|admonishment",
      "note": "what they are being corrected for"
    }
  ],
  "summary": {
    "men_hostile_count": 0,
    "doctrine_concern_count": 0,
    "rebuke_men": 0,
    "rebuke_women": 0,
    "rebuke_both": 0,
    "rebuke_unspecified": 0,
    "note": "one short paragraph on what this sermon supports, without overclaiming"
  }
}

If a section has nothing, use an empty list and zeros.
"""


class ReportError(RuntimeError):
    pass


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str:
        ...


def read_api_key() -> str:
    primary = (os.environ.get(PRIMARY_API_KEY_ENV) or "").strip()
    if primary:
        return primary
    return (os.environ.get(FALLBACK_API_KEY_ENV) or "").strip()


def llm_settings() -> dict[str, str]:
    key = read_api_key()
    if not key:
        raise ReportError(
            "XAI_API_KEY is not set. Set XAI_API_KEY to your Grok API key. "
            "SERMONBOT_LLM_API_KEY is also accepted if it is already set."
        )
    base = (os.environ.get("SERMONBOT_LLM_BASE_URL") or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = (os.environ.get("SERMONBOT_LLM_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return {"api_key": key, "base_url": base.rstrip("/"), "model": model}


class HttpChatClient:
    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": messages,
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ReportError(f"Analysis API returned HTTP {exc.code}: {detail[:500]}") from exc
        except urllib.error.URLError as exc:
            raise ReportError(f"Could not reach the analysis API: {exc.reason}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ReportError("Analysis API did not return JSON.") from exc
        choices = data.get("choices") or []
        if not choices:
            raise ReportError("Analysis API returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content
            )
        if not content:
            raise ReportError("Analysis API returned an empty message.")
        return str(content)


def default_client() -> HttpChatClient:
    settings = llm_settings()
    return HttpChatClient(
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        model=settings["model"],
    )


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def transcript_haystack(transcript: dict[str, Any]) -> str:
    return normalize_space(plain_text(transcript))


def find_quote_span(transcript: dict[str, Any], quote: str) -> dict[str, Any] | None:
    needle = normalize_space(quote)
    if not needle:
        return None
    haystack = transcript_haystack(transcript)
    index = haystack.casefold().find(needle.casefold())
    if index < 0:
        return None
    actual = haystack[index : index + len(needle)]
    start, end = quote_timestamps(transcript, needle)
    return {"quote": actual, "start": start, "end": end}


def quote_timestamps(transcript: dict[str, Any], quote: str) -> tuple[float | None, float | None]:
    words = flatten_words(transcript)
    if not words:
        return None, None
    tokens = [normalize_space(word.get("word") or "") for word in words]
    joined = " ".join(tokens)
    needle = normalize_space(quote)
    pos = joined.casefold().find(needle.casefold())
    if pos < 0:
        return None, None
    # Map character offset back to word indexes.
    cursor = 0
    start_index = None
    end_index = None
    for index, token in enumerate(tokens):
        next_cursor = cursor + len(token)
        if start_index is None and next_cursor > pos:
            start_index = index
        if next_cursor >= pos + len(needle):
            end_index = index
            break
        cursor = next_cursor + 1
    if start_index is None:
        return None, None
    if end_index is None:
        end_index = len(words) - 1
    start = words[start_index].get("start")
    end = words[end_index].get("end")
    return (
        float(start) if start is not None else None,
        float(end) if end is not None else None,
    )


def extract_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        payload = json.loads(raw[start : end + 1])
        if isinstance(payload, dict):
            return payload
    raise ReportError("The analysis model did not return a JSON object.")


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _clean_passages(value: Any) -> list[str]:
    passages = []
    for item in _as_list(value):
        text = normalize_space(str(item))
        if text:
            passages.append(text)
    return passages


def verify_section_items(
    transcript: dict[str, Any],
    items: list[Any],
    *,
    kind: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            rejected.append({"kind": kind, "reason": "item was not an object", "item": item})
            continue
        quote = normalize_space(str(item.get("quote") or ""))
        found = find_quote_span(transcript, quote) if quote else None
        if found is None:
            rejected.append(
                {
                    "kind": kind,
                    "reason": "quote was missing from the transcript",
                    "quote": quote,
                }
            )
            continue
        cleaned = dict(item)
        cleaned["quote"] = found["quote"]
        cleaned["start"] = found["start"]
        cleaned["end"] = found["end"]
        cleaned["suggestion"] = True
        cleaned["note"] = normalize_space(str(cleaned.get("note") or ""))
        if kind == "rebukes":
            group = str(cleaned.get("addressee_group") or "unspecified").strip().lower()
            if group not in ADDRESSEE_GROUPS:
                group = "unspecified"
            cleaned["addressee_group"] = group
            cleaned["addressee"] = normalize_space(str(cleaned.get("addressee") or "unspecified"))
            rebuke_kind = str(cleaned.get("kind") or "rebuke").strip().lower()
            if rebuke_kind not in REBUKE_KINDS:
                rebuke_kind = "rebuke"
            cleaned["kind"] = rebuke_kind
        if kind == "doctrine_claims":
            cleaned["bible_passages"] = _clean_passages(cleaned.get("bible_passages"))
            cleaned["claim"] = normalize_space(str(cleaned.get("claim") or ""))
            cleaned["passage_text"] = normalize_space(str(cleaned.get("passage_text") or ""))
        if kind == "men_language":
            cleaned["hostile_or_belittling"] = bool(cleaned.get("hostile_or_belittling"))
            cleaned["why"] = normalize_space(str(cleaned.get("why") or ""))
        kept.append(cleaned)
    return kept, rejected


def verify_analysis(transcript: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    men, rejected_men = verify_section_items(
        transcript, _as_list(parsed.get("men_language")), kind="men_language"
    )
    doctrine, rejected_doctrine = verify_section_items(
        transcript, _as_list(parsed.get("doctrine_claims")), kind="doctrine_claims"
    )
    rebukes, rejected_rebukes = verify_section_items(
        transcript, _as_list(parsed.get("rebukes")), kind="rebukes"
    )
    summary = parsed.get("summary") if isinstance(parsed.get("summary"), dict) else {}
    return {
        "men_language": men,
        "doctrine_claims": doctrine,
        "rebukes": rebukes,
        "rejected": rejected_men + rejected_doctrine + rejected_rebukes,
        "model_note": normalize_space(str(summary.get("note") or "")),
    }


def dedupe_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        marker = normalize_space(item.get("quote") or "").casefold()
        if not marker or marker in seen:
            continue
        seen.add(marker)
        unique.append(item)
    return unique


def merge_verified(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {"men_language": [], "doctrine_claims": [], "rebukes": [], "rejected": []}
    for chunk in chunks:
        for key in ("men_language", "doctrine_claims", "rebukes"):
            merged[key].extend(chunk.get(key) or [])
        merged["rejected"].extend(chunk.get("rejected") or [])
    for key in ("men_language", "doctrine_claims", "rebukes"):
        merged[key] = dedupe_items(merged[key])
    return merged


def segment_records(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, segment in enumerate(transcript.get("segments") or []):
        text = normalize_space(segment.get("text") or "")
        if not text:
            words = segment.get("words") or []
            text = normalize_space(" ".join(str(word.get("word") or "") for word in words))
        if not text:
            continue
        stamp = segment.get("start")
        end = segment.get("end")
        line = f"[{stamp:.1f}s] {text}" if isinstance(stamp, (int, float)) else text
        records.append(
            {
                "index": index,
                "text": text,
                "line": line,
                "start": float(stamp) if isinstance(stamp, (int, float)) else None,
                "end": float(end) if isinstance(end, (int, float)) else None,
            }
        )
    return records


def formatted_transcript(transcript: dict[str, Any]) -> str:
    records = segment_records(transcript)
    if records:
        return "\n".join(record["line"] for record in records)
    return transcript_haystack(transcript)


def transcript_chunk_records(
    transcript: dict[str, Any],
    *,
    limit: int = CHUNK_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[dict[str, Any]]:
    records = segment_records(transcript)
    if not records:
        text = transcript_haystack(transcript)
        if text:
            return [{"text": text, "start_index": 0, "end_index": 0, "lines": [text]}]
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    count = len(records)
    while start < count:
        end = start
        size = 0
        lines: list[str] = []
        while end < count:
            line = records[end]["line"]
            extra = len(line) + (1 if lines else 0)
            if lines and size + extra > limit:
                break
            lines.append(line)
            size += extra
            end += 1
        chunks.append(
            {
                "text": "\n".join(lines),
                "start_index": start,
                "end_index": end,
                "lines": list(lines),
            }
        )
        if end >= count:
            break
        # Carry the previous chunk's last segment, then keep walking back until
        # the overlap covers a few paragraphs of surrounding sentences.
        overlap_start = end - 1
        overlapped = len(records[overlap_start]["line"]) + 1 if overlap_start >= 0 else 0
        while overlap_start > start + 1 and overlapped < overlap:
            overlap_start -= 1
            overlapped += len(records[overlap_start]["line"]) + 1
        if overlap_start <= start:
            overlap_start = start + 1
        start = overlap_start
    return chunks


def transcript_chunks(
    transcript: dict[str, Any],
    limit: int = CHUNK_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[str]:
    return [chunk["text"] for chunk in transcript_chunk_records(transcript, limit=limit, overlap=overlap)]


def surrounding_transcript_text(
    transcript: dict[str, Any],
    item: dict[str, Any],
    *,
    context_chars: int = CONTEXT_CHARS,
) -> str:
    records = segment_records(transcript)
    if not records:
        return transcript_haystack(transcript)
    quote = normalize_space(str(item.get("quote") or ""))
    start = item.get("start")
    hit = None
    if isinstance(start, (int, float)):
        for record in records:
            rec_start = record.get("start")
            rec_end = record.get("end")
            if rec_start is None:
                continue
            if rec_start - 0.05 <= float(start) and (rec_end is None or float(start) <= rec_end + 0.05):
                hit = records.index(record)
                break
    if hit is None and quote:
        needle = quote.casefold()
        for index, record in enumerate(records):
            if needle in record["text"].casefold() or needle in record["line"].casefold():
                hit = index
                break
    if hit is None:
        haystack = transcript_haystack(transcript)
        pos = haystack.casefold().find(quote.casefold()) if quote else -1
        if pos < 0:
            return quote
        left = max(0, pos - context_chars)
        right = min(len(haystack), pos + len(quote) + context_chars)
        return haystack[left:right]

    left = hit
    right = hit
    chars = len(records[hit]["line"])
    target = max(context_chars, len(records[hit]["line"])) + context_chars
    while chars < target and (left > 0 or right < len(records) - 1):
        grew = False
        if left > 0:
            left -= 1
            chars += len(records[left]["line"]) + 1
            grew = True
        if right < len(records) - 1 and chars < target:
            right += 1
            chars += len(records[right]["line"]) + 1
            grew = True
        if not grew:
            break
    return "\n".join(records[index]["line"] for index in range(left, right + 1))


def _format_candidate_lines(transcript: dict[str, Any], candidates: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for kind in ("men_language", "doctrine_claims", "rebukes"):
        for item in candidates.get(kind) or []:
            stamp = format_stamp(item.get("start"))
            lines.append(f"- ({kind}) [{stamp}] \"{item.get('quote')}\"")
            context = surrounding_transcript_text(transcript, item)
            if context:
                lines.append("  surrounding transcript:")
                for context_line in context.splitlines():
                    lines.append(f"  {context_line}")
    if not lines:
        lines.append("- No verified candidate quotes from the first pass.")
    return lines


def _format_chunk_notes(chunk_results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for index, chunk in enumerate(chunk_results, start=1):
        lines.append(f"Chunk {index} of {len(chunk_results)} notes:")
        payload = {
            "men_language": chunk.get("men_language") or [],
            "doctrine_claims": chunk.get("doctrine_claims") or [],
            "rebukes": chunk.get("rebukes") or [],
            "summary_note": chunk.get("model_note") or "",
        }
        lines.append(json.dumps(payload, ensure_ascii=False, indent=2))
        lines.append("")
    return lines


def first_pass_user_message(chunk: str, index: int, total: int) -> str:
    return (
        f"Transcript chunk {index} of {total}. This is a first-pass review of one part of the sermon. "
        "The chunk overlaps neighboring chunks so a rebuke or claim that crosses a boundary is not lost. "
        "Use only quotes that appear in this chunk. These notes are candidates for a later whole-sermon review.\n\n"
        f"{chunk}"
    )


def final_pass_full_message(
    transcript_text: str,
    candidates: dict[str, Any],
    chunk_results: list[dict[str, Any]],
) -> str:
    lines = [
        "This is the final review of the whole sermon as one document.",
        "Apply the same review instructions to the entire transcript.",
        "Remove duplicate items. Drop items that only made sense out of context.",
        "Write the summary for the whole sermon. Copy quotes exactly from this transcript.",
        "",
        "Full transcript:",
        transcript_text,
        "",
        "First-pass candidate quotes to confirm or drop against this transcript:",
    ]
    for kind in ("men_language", "doctrine_claims", "rebukes"):
        for item in candidates.get(kind) or []:
            lines.append(f"- ({kind}) [{format_stamp(item.get('start'))}] \"{item.get('quote')}\"")
    if not any(candidates.get(kind) for kind in ("men_language", "doctrine_claims", "rebukes")):
        lines.append("- No verified candidate quotes from the first pass.")
    if chunk_results:
        lines.append("")
        lines.append("Ordered first-pass chunk notes:")
        lines.extend(_format_chunk_notes(chunk_results))
    return "\n".join(lines).rstrip() + "\n"


def final_pass_packet_message(
    transcript: dict[str, Any],
    candidates: dict[str, Any],
    chunk_results: list[dict[str, Any]],
) -> str:
    lines = [
        "This is the final review of the whole sermon as one document.",
        "The full transcript does not fit in this request. Use the ordered chunk notes, "
        "every verified quote with its timestamp, and the surrounding transcript text to judge context.",
        "Apply the same review instructions to the sermon as one document.",
        "Remove duplicate items. Drop items that only made sense out of context.",
        "Write the summary for the whole sermon. Copy quotes exactly from the surrounding transcript text.",
        "",
        "Ordered chunk notes:",
    ]
    lines.extend(_format_chunk_notes(chunk_results))
    lines.append("Verified quotes with timestamps and surrounding transcript text:")
    lines.extend(_format_candidate_lines(transcript, candidates))
    return "\n".join(lines).rstrip() + "\n"


def complete_json(client: ChatClient, user: str) -> dict[str, Any]:
    content = client.complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
    )
    return extract_json_object(content)


def computed_summary(
    men_language: list[dict[str, Any]],
    doctrine_claims: list[dict[str, Any]],
    rebukes: list[dict[str, Any]],
    note: str,
) -> dict[str, Any]:
    counts = rebuke_counts(rebukes)
    return {
        "men_hostile_count": sum(1 for item in men_language if item.get("hostile_or_belittling")),
        "doctrine_concern_count": len(doctrine_claims),
        "rebuke_men": counts["men"],
        "rebuke_women": counts["women"],
        "rebuke_both": counts["both"],
        "rebuke_unspecified": counts["unspecified"],
        "note": note,
    }


def analyze_transcript(
    transcript: dict[str, Any],
    client: ChatClient,
    *,
    chunk_chars: int = CHUNK_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
    max_request_chars: int = CHUNK_CHARS,
) -> dict[str, Any]:
    chunks = transcript_chunk_records(transcript, limit=chunk_chars, overlap=overlap_chars)
    if not chunks:
        raise ReportError("The sermon transcript is empty.")

    chunk_results: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        parsed = complete_json(client, first_pass_user_message(chunk["text"], index, len(chunks)))
        verified = verify_analysis(transcript, parsed)
        chunk_results.append(verified)
        rejected.extend(verified.get("rejected") or [])

    candidates = merge_verified(chunk_results)
    full_text = formatted_transcript(transcript)
    if len(full_text) <= max_request_chars:
        final_user = final_pass_full_message(full_text, candidates, chunk_results)
    else:
        final_user = final_pass_packet_message(transcript, candidates, chunk_results)

    parsed_final = complete_json(client, final_user)
    final = verify_analysis(transcript, parsed_final)
    rejected.extend(final.get("rejected") or [])
    men = dedupe_items(final["men_language"])
    doctrine = dedupe_items(final["doctrine_claims"])
    rebukes = dedupe_items(final["rebukes"])
    return {
        "men_language": men,
        "doctrine_claims": doctrine,
        "rebukes": rebukes,
        "rejected": rejected,
        "summary": computed_summary(men, doctrine, rebukes, final.get("model_note") or ""),
    }


def rebuke_counts(rebukes: list[dict[str, Any]]) -> dict[str, int]:
    counts = {key: 0 for key in ("men", "women", "both", "unspecified")}
    for item in rebukes:
        group = item.get("addressee_group") or "unspecified"
        if group not in counts:
            group = "unspecified"
        counts[group] += 1
    return counts


def format_stamp(seconds: float | None) -> str:
    if seconds is None:
        return "no timestamp"
    millis_total = int(round(float(seconds) * 1000))
    hours, rem = divmod(millis_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def render_report_markdown(payload: dict[str, Any]) -> str:
    summary = payload.get("summary") or computed_summary(
        payload.get("men_language") or [],
        payload.get("doctrine_claims") or [],
        payload.get("rebukes") or [],
        "",
    )
    lines = [
        f"# Analysis report: {payload.get('title') or payload.get('sermon_id')}",
        "",
        DISCLAIMER,
        "",
        f"- Sermon id: {payload.get('sermon_id')}",
        f"- Transcript used: {payload.get('transcript_source')}",
        f"- Model: {payload.get('llm_model') or 'unknown'}",
        "",
        "## Summary",
        "",
        "Counts below come from the verified quotes, not from the model's summary numbers.",
        "",
        (
            f"Hostile or belittling notes about men: {summary.get('men_hostile_count', 0)}. "
            f"Doctrine concerns: {summary.get('doctrine_concern_count', 0)}. "
            f"Rebukes: men {summary.get('rebuke_men', 0)}, women {summary.get('rebuke_women', 0)}, "
            f"both {summary.get('rebuke_both', 0)}, unspecified {summary.get('rebuke_unspecified', 0)}."
        ),
        "",
    ]
    if summary.get("note"):
        lines.append(f"Model summary suggestion: {summary['note']}")
        lines.append("")
    lines.extend(
        [
            "## How the teaching speaks about men",
            "",
            "Model suggestions with quotes. Not settled findings.",
            "",
        ]
    )
    men = payload.get("men_language") or []
    if not men:
        lines.append("The model returned no quoted notes about men.")
        lines.append("")
    for item in men:
        flag = "hostile or belittling" if item.get("hostile_or_belittling") else "about men"
        lines.append(f"- [{format_stamp(item.get('start'))}] ({flag}) \"{item.get('quote')}\"")
        if item.get("note"):
            lines.append(f"  - {item['note']}")
        if item.get("why"):
            lines.append(f"  - Why: {item['why']}")
    lines.extend(
        [
            "",
            "## Claims the model thinks do not align with the Bible",
            "",
            "Each item is a model suggestion with a quote and the Bible passage the model cited.",
            "",
        ]
    )
    doctrine = payload.get("doctrine_claims") or []
    if not doctrine:
        lines.append("The model returned no quoted doctrine claims.")
        lines.append("")
    for item in doctrine:
        passages = ", ".join(item.get("bible_passages") or []) or "no passage cited"
        lines.append(f"- [{format_stamp(item.get('start'))}] \"{item.get('quote')}\"")
        if item.get("claim"):
            lines.append(f"  - Claim: {item['claim']}")
        lines.append(f"  - Bible passage cited by the model: {passages}")
        if item.get("passage_text"):
            lines.append(f"  - Passage text named by the model: {item['passage_text']}")
        if item.get("note"):
            lines.append(f"  - {item['note']}")
    lines.extend(
        [
            "",
            "## Rebukes and admonishments",
            "",
            "Model suggestions with quotes. Counts below are from those verified suggestions.",
            "",
            (
                f"Counts: men {summary.get('rebuke_men', 0)}, women {summary.get('rebuke_women', 0)}, "
                f"both {summary.get('rebuke_both', 0)}, unspecified {summary.get('rebuke_unspecified', 0)}."
            ),
            "",
        ]
    )
    rebukes = payload.get("rebukes") or []
    if not rebukes:
        lines.append("The model returned no quoted rebukes or admonishments.")
        lines.append("")
    for item in rebukes:
        lines.append(
            f"- [{format_stamp(item.get('start'))}] "
            f"{item.get('kind') or 'rebuke'}: "
            f"{item.get('addressee_group')}: {item.get('addressee') or 'unspecified'}"
        )
        lines.append(f"  - \"{item.get('quote')}\"")
        if item.get("note"):
            lines.append(f"  - {item['note']}")
    rejected = payload.get("rejected") or []
    if rejected:
        lines.extend(["", "## Quotes dropped because they were not in the transcript", ""])
        for item in rejected:
            lines.append(f"- {item.get('kind')}: {item.get('quote') or item.get('reason')}")
    lines.append("")
    return "\n".join(lines)


def report_source(folder: Path) -> tuple[dict[str, Any], str]:
    corrected = load_corrected(folder)
    if corrected is not None:
        return corrected, "corrected"
    machine = load_machine(folder)
    if machine is not None:
        return machine, "machine"
    working = working_transcript(folder)
    if working is not None:
        return working, "working"
    raise ReportError(f"No transcript in {folder}. Transcribe the sermon first.")


def write_report_files(folder: Path, payload: dict[str, Any]) -> dict[str, Any]:
    save_json(folder / REPORT_JSON, payload)
    (folder / REPORT_MD).write_text(render_report_markdown(payload), encoding="utf-8")
    return payload


def load_report(folder: Path) -> dict[str, Any] | None:
    path = folder / REPORT_JSON
    return load_json(path) if path.is_file() else None


def report_folder(
    folder: Path,
    *,
    client: ChatClient | None = None,
    llm_model: str | None = None,
) -> dict[str, Any]:
    transcript, source = report_source(folder)
    info = {}
    info_path = folder / SOURCE_INFO
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    chat = client or default_client()
    analysis = analyze_transcript(transcript, chat)
    model_name = llm_model
    if model_name is None and isinstance(chat, HttpChatClient):
        model_name = chat.model
    if model_name is None:
        model_name = (os.environ.get("SERMONBOT_LLM_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    payload = {
        "version": 2,
        "kind": "analysis-report",
        "disclaimer": DISCLAIMER,
        "sermon_id": info.get("id") or transcript.get("sermon_id") or folder.name.split("_", 1)[-1],
        "title": info.get("title"),
        "channel": info.get("channel"),
        "transcript_source": source,
        "llm_model": model_name,
        "created_at": utc_now(),
        "men_language": analysis["men_language"],
        "doctrine_claims": analysis["doctrine_claims"],
        "rebukes": analysis["rebukes"],
        "rebuke_counts": rebuke_counts(analysis["rebukes"]),
        "summary": analysis["summary"],
        "rejected": analysis["rejected"],
    }
    return write_report_files(folder, payload)


def report_archive(
    archive: Path,
    sermon_id: str | None = None,
    *,
    client: ChatClient | None = None,
) -> list[dict[str, Any]]:
    chat = client or default_client()
    results = []
    for folder in iter_sermon_folders(archive, sermon_id):
        if load_machine(folder) is None and load_corrected(folder) is None:
            if sermon_id:
                raise ReportError(f"No transcript in {folder}. Transcribe the sermon first.")
            continue
        payload = report_folder(folder, client=chat)
        results.append(
            {
                "id": payload.get("sermon_id"),
                "folder": str(folder),
                "men_language": len(payload.get("men_language") or []),
                "doctrine_claims": len(payload.get("doctrine_claims") or []),
                "rebukes": len(payload.get("rebukes") or []),
            }
        )
    return results
