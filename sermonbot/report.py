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
CHUNK_CHARS = 12000
DISCLAIMER = (
    "These notes are model suggestions with quotes, not settled findings. "
    "Doctrine notes cite Bible passages the model named. They are not a ruling "
    "from a confession or tradition."
)

SYSTEM_PROMPT = """You analyze one sermon transcript. Return only JSON with this shape:
{
  "men_language": [
    {"quote": "verbatim quote from the transcript", "note": "how this speaks about men", "hostile_or_belittling": true}
  ],
  "doctrine_claims": [
    {"quote": "verbatim quote", "claim": "the claim", "bible_passages": ["Book chapter:verse"], "note": "why the model thinks the claim does not align with those passages"}
  ],
  "rebukes": [
    {"quote": "verbatim quote", "addressee": "who or which group is addressed", "addressee_group": "men|women|both|unspecified", "note": "what the rebuke or admonishment says"}
  ]
}

Rules:
- Copy quotes exactly from the transcript. Do not invent, paraphrase, or complete a quote.
- Include timestamps only if they already appear in the transcript text you were given. Prefer omitting timestamps; the archive will attach them.
- men_language: collect how the teaching speaks about men, including language you judge hostile or belittling toward men. Use quotes.
- doctrine_claims: flag claims you think do not align with the Bible. Cite the Bible passage you think applies. Do not use a confession, creed, or church tradition as the standard.
- rebukes: list every rebuke or admonishment, who or which group it addresses, and whether that addressee is men, women, both, or unspecified.
- If a section has nothing to report, use an empty list.
- Label nothing as a settled finding. These are suggestions.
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
        if kind == "rebukes":
            group = str(cleaned.get("addressee_group") or "unspecified").strip().lower()
            if group not in ADDRESSEE_GROUPS:
                group = "unspecified"
            cleaned["addressee_group"] = group
            cleaned["addressee"] = normalize_space(str(cleaned.get("addressee") or "unspecified"))
        if kind == "doctrine_claims":
            cleaned["bible_passages"] = _clean_passages(cleaned.get("bible_passages"))
            cleaned["claim"] = normalize_space(str(cleaned.get("claim") or ""))
        if kind == "men_language":
            cleaned["hostile_or_belittling"] = bool(cleaned.get("hostile_or_belittling"))
            cleaned["note"] = normalize_space(str(cleaned.get("note") or ""))
        kept.append(cleaned)
    return kept, rejected


def merge_verified(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {"men_language": [], "doctrine_claims": [], "rebukes": [], "rejected": []}
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        for key in ("men_language", "doctrine_claims", "rebukes"):
            for item in chunk.get(key) or []:
                marker = (key, normalize_space(item.get("quote") or "").casefold())
                if marker in seen:
                    continue
                seen.add(marker)
                merged[key].append(item)
        merged["rejected"].extend(chunk.get("rejected") or [])
    return merged


def transcript_chunks(transcript: dict[str, Any], limit: int = CHUNK_CHARS) -> list[str]:
    segments = transcript.get("segments") or []
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for segment in segments:
        text = normalize_space(segment.get("text") or "")
        if not text:
            words = segment.get("words") or []
            text = normalize_space(" ".join(str(word.get("word") or "") for word in words))
        if not text:
            continue
        stamp = segment.get("start")
        line = f"[{stamp:.1f}s] {text}" if isinstance(stamp, (int, float)) else text
        if current and size + len(line) + 1 > limit:
            chunks.append("\n".join(current))
            current = [line]
            size = len(line)
        else:
            current.append(line)
            size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    if not chunks:
        text = transcript_haystack(transcript)
        if text:
            chunks.append(text)
    return chunks


def analyze_transcript(transcript: dict[str, Any], client: ChatClient) -> dict[str, Any]:
    verified_chunks: list[dict[str, Any]] = []
    chunks = transcript_chunks(transcript)
    if not chunks:
        raise ReportError("The sermon transcript is empty.")
    for index, chunk in enumerate(chunks, start=1):
        user = (
            f"Transcript chunk {index} of {len(chunks)}. "
            "Use only quotes that appear in this chunk.\n\n"
            f"{chunk}"
        )
        content = client.complete(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ]
        )
        parsed = extract_json_object(content)
        men, rejected_men = verify_section_items(
            transcript, _as_list(parsed.get("men_language")), kind="men_language"
        )
        doctrine, rejected_doctrine = verify_section_items(
            transcript, _as_list(parsed.get("doctrine_claims")), kind="doctrine_claims"
        )
        rebukes, rejected_rebukes = verify_section_items(
            transcript, _as_list(parsed.get("rebukes")), kind="rebukes"
        )
        verified_chunks.append(
            {
                "men_language": men,
                "doctrine_claims": doctrine,
                "rebukes": rebukes,
                "rejected": rejected_men + rejected_doctrine + rejected_rebukes,
            }
        )
    return merge_verified(verified_chunks)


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
    lines = [
        f"# Analysis report: {payload.get('title') or payload.get('sermon_id')}",
        "",
        DISCLAIMER,
        "",
        f"- Sermon id: {payload.get('sermon_id')}",
        f"- Transcript used: {payload.get('transcript_source')}",
        f"- Model: {payload.get('llm_model') or 'unknown'}",
        "",
        "## How the teaching speaks about men",
        "",
        "Model suggestions with quotes. Not settled findings.",
        "",
    ]
    men = payload.get("men_language") or []
    if not men:
        lines.append("The model returned no quoted notes about men.")
        lines.append("")
    for item in men:
        flag = "hostile or belittling" if item.get("hostile_or_belittling") else "about men"
        lines.append(f"- [{format_stamp(item.get('start'))}] ({flag}) \"{item.get('quote')}\"")
        if item.get("note"):
            lines.append(f"  - {item['note']}")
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
        if item.get("note"):
            lines.append(f"  - {item['note']}")
    counts = payload.get("rebuke_counts") or rebuke_counts(payload.get("rebukes") or [])
    lines.extend(
        [
            "",
            "## Rebukes and admonishments",
            "",
            "Model suggestions with quotes. Counts below are from those suggestions.",
            "",
            (
                f"Counts: men {counts.get('men', 0)}, women {counts.get('women', 0)}, "
                f"both {counts.get('both', 0)}, unspecified {counts.get('unspecified', 0)}."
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
        "version": 1,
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
