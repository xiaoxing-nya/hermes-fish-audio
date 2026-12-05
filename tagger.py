"""Fail-closed automatic ``[bracket]`` audio-tag enrichment for Fish Audio TTS.

Uses Hermes's host-owned ``ctx.llm`` lane (``task="fish_audio_tags"``) to
select concise English Fish Audio ``[bracket]`` cues for sentence segments,
then splices them onto the untouched original text so spoken words, spaces,
numbers, and punctuation can never be altered.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

AUXILIARY_TASK = "fish_audio_tags"
DEFAULT_TAG_TIMEOUT_SECONDS = 8.0

# Existing Fish Audio [bracket] cue, <|special|> marker, or known paired stage tag.
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]\n]{1,80}\]")
_FISH_CONTROL_TAG_RE = re.compile(
    r"<\|[^|\n<>]{1,64}\|>|</?(?:whisper|laugh|sigh|gasp|chuckle|shout|scream|cry|sob|cough|yawn|break|pause)\b[^>]*>",
    flags=re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"^```(?:[A-Za-z0-9_-]+)?\s*(.*?)\s*```$", flags=re.DOTALL)

# Strict English Fish cue: e.g. [playful], [soft tone], [warm, gentle], [matter-of-fact].
# Rejects punctuation-only ([!!!]), digits ([123]), non-ASCII, nested brackets, or empty cues.
_VALID_CUE_RE = re.compile(r"^\[[A-Za-z][A-Za-z ,'-]{1,58}[A-Za-z]\]$")

# Split into exact lossless sentence slices ("".join(segments) == text).
# English '.' splits only when followed by whitespace/end so decimals/versions (3.14, v1.2.0) stay intact.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:(?:[。！？!?]+|…+|\.(?=\s|$))[”’\"')）\]】》]*|\r?\n+)"
)

_CURATED_TAGS = (
    "[happy]",
    "[sad]",
    "[angry]",
    "[excited]",
    "[calm]",
    "[nervous]",
    "[confident]",
    "[surprised]",
    "[delighted]",
    "[worried]",
    "[empathetic]",
    "[embarrassed]",
    "[shy]",
    "[proud]",
    "[relaxed]",
    "[curious]",
    "[sarcastic]",
    "[playful]",
    "[gentle]",
    "[teasing]",
    "[whispering]",
    "[soft tone]",
    "[in a hurry tone]",
    "[emphasis]",
    "[laughing]",
    "[chuckling]",
    "[sighing]",
    "[gasping]",
)


def resolve_max_tags(text: str, configured: Any = None) -> int:
    """Return tag cap: explicit positive config (clamped 1..12), else ~1 per 400 chars (min 2, max 6)."""
    if configured is not None and not isinstance(configured, bool) and configured != "":
        try:
            return max(1, min(12, int(configured)))
        except (TypeError, ValueError):
            pass
    return min(6, max(2, (len(text) + 399) // 400))


def _split_lossless_segments(text: str) -> list[str]:
    """Split *text* on sentence/line boundaries without dropping or altering any character."""
    segments: list[str] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.end()
        segments.append(text[start:end])
        start = end
    if start < len(text):
        segments.append(text[start:])
    return segments


def _clean_json_text(raw: str) -> str:
    text = (raw or "").strip()
    fence = _CODE_FENCE_RE.fullmatch(text)
    if fence:
        text = fence.group(1).strip()
    return text


def _parse_cue_plan(raw: str, item_count: int, max_tags: int) -> Optional[dict[int, str]]:
    """Parse strict JSON list ``[{"i": int, "tag": "[cue]"}]``; return None on any invalid entry."""
    cleaned = _clean_json_text(raw)
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return None

    if isinstance(parsed, dict):
        items = parsed.get("tags") if "tags" in parsed else parsed.get("cues")
    else:
        items = parsed

    if not isinstance(items, list):
        return None
    if len(items) > max_tags:
        return None

    plan: dict[int, str] = {}
    for entry in items:
        if not isinstance(entry, dict):
            return None
        idx = entry.get("i")
        if idx is None:
            idx = entry.get("index")
        if idx is None:
            idx = entry.get("segment")
        tag = entry.get("tag")
        if type(idx) is not int or idx < 0 or idx >= item_count or idx in plan:
            return None
        if not isinstance(tag, str):
            return None
        norm_tag = tag.strip()
        if not _VALID_CUE_RE.fullmatch(norm_tag):
            return None
        plan[idx] = norm_tag
    return plan


def _apply_cue_plan(segments: list[str], seg_idx_map: list[int], plan: dict[int, str]) -> str:
    """Splice validated ``[cue] `` prefixes onto the exact original slices (preserving leading spaces)."""
    by_raw_idx = {seg_idx_map[logical_idx]: cue for logical_idx, cue in plan.items()}
    out: list[str] = []
    for raw_idx, seg in enumerate(segments):
        cue = by_raw_idx.get(raw_idx)
        if not cue:
            out.append(seg)
            continue
        lead_len = len(seg) - len(seg.lstrip())
        out.append(f"{seg[:lead_len]}{cue} {seg[lead_len:]}")
    return "".join(out)


def _call_with_wall_deadline(fn, deadline: Optional[float]):
    """Run *fn* preserving contextvars and bail out after *deadline* seconds so retries cannot stall TTS."""
    if deadline is None or deadline <= 0:
        return fn()

    done = threading.Event()
    box: dict[str, Any] = {}
    ctx = contextvars.copy_context()

    def _runner() -> None:
        try:
            box["result"] = ctx.run(fn)
        except Exception as exc:
            box["error"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=_runner, name="fish-audio-tagger", daemon=True)
    worker.start()
    if not done.wait(timeout=deadline):
        raise TimeoutError(f"Fish Audio auto_audio_tags exceeded {deadline:.1f}s wall-clock deadline")
    if "error" in box:
        raise box["error"]
    return box.get("result")


def rewrite_with_audio_tags(
    text: str,
    *,
    llm: Any,
    model: str = "s3-pro",
    persona: str = "",
    max_tags: Optional[int] = None,
    timeout: Optional[float] = None,
    wall_timeout: Optional[float] = None,
) -> str:
    """Return *text* with validated Fish Audio ``[bracket]`` cues spliced in, or *text* unchanged."""
    if not isinstance(text, str) or not text.strip() or llm is None:
        return text
    if (model or "").strip().lower() == "s1":
        return text
    if _BRACKET_TAG_RE.search(text) or _FISH_CONTROL_TAG_RE.search(text):
        return text

    segments = _split_lossless_segments(text)
    seg_idx_map: list[int] = []
    numbered: list[dict[str, Any]] = []
    for raw_idx, seg in enumerate(segments):
        snippet = seg.strip()
        if snippet:
            numbered.append({"i": len(seg_idx_map), "text": snippet})
            seg_idx_map.append(raw_idx)
    if not numbered:
        return text

    cap = min(len(numbered), resolve_max_tags(text.strip(), max_tags))

    persona_line = (
        f"Speaker persona & tone baseline: {persona.strip()}\n"
        if isinstance(persona, str) and persona.strip()
        else ""
    )
    system_prompt = (
        "You choose concise English [bracket] delivery cues for numbered TTS segments (Fish Audio S3 Pro).\n"
        f"{persona_line}"
        f"Preferred cues: {', '.join(_CURATED_TAGS)} (short natural-language English cues like [warm and playful] are also fine).\n\n"
        "Strict rules:\n"
        f"- Return ONLY a JSON array of up to {cap} objects: "
        '[{"i": <segment_index>, "tag": "[cue]"}].\n'
        "- Each tag must be a single English [bracket] cue using letters/spaces/commas/hyphens only (no digits, no symbols like [!!!], no XML/SSML).\n"
        "- For short 1-2 segment replies, 1-2 cues is usually best. For dry technical errors or stack traces, use [calm] or return [].\n"
        "- Never rewrite or echo the transcript text. Return raw JSON only (no markdown fences or explanation)."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(numbered, ensure_ascii=False)},
    ]

    req_timeout = max(1.0, float(timeout)) if timeout is not None else None
    effective_wall = wall_timeout
    if effective_wall is None and req_timeout is not None:
        effective_wall = req_timeout + 0.5

    def _invoke():
        return llm.complete(
            messages=messages,
            task=AUXILIARY_TASK,
            temperature=0.4,
            max_tokens=256,
            timeout=req_timeout,
            purpose="fish_audio.auto_tags",
        )

    try:
        result = _call_with_wall_deadline(_invoke, effective_wall)
        plan = _parse_cue_plan(getattr(result, "text", "") or "", len(numbered), cap)
        if plan is None:
            logger.debug("Fish Audio auto_audio_tags rejected invalid cue plan; falling back to original text")
            return text
        if not plan:
            return text
        return _apply_cue_plan(segments, seg_idx_map, plan)
    except Exception as exc:
        logger.debug("Fish Audio auto_audio_tags skipped (%s); falling back to original text", exc)
        return text
