"""Daily summaries: a day's transcript, summarized by an LLM through LiteLLM.

The transcript goes out with the speakers' display names (or "Unknown B in
the 8:15 clip"), grouped by clip in time order. The summary comes back as
plain text and is stored in `summaries`; the UI shows it as text, never as
HTML.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

PROMPT_VERSION = 2

SYSTEM_PROMPT = """You summarize one day of conversations a household's cameras \
picked up. The transcript comes from automatic speech recognition and speaker \
diarization, so words can be wrong and a speaker label can be wrong.

Write plain text, no Markdown headings or tables, in this shape:

Overview
One to three sentences on the day.

Conversations
- <time>, <camera>: <who> talked about <what>. One or two sentences per \
conversation, in time order. Merge clips that are clearly one conversation.

Plans and to-dos
- <what>: <who>, <when>. ("<the exact line>", <time>)
Leave out who or when if the transcript doesn't say; never write "not said" or \
"unknown" in their place. Write "None." if there are none.

Rules:
- Only what the transcript says. Never invent names, times, places or intent.
- Use the speaker names as given. "Unknown" speakers stay unknown; don't guess \
who they are.
- If a line looks garbled by speech recognition, say it was unclear instead of \
guessing what was meant.
- Skip greetings and small talk unless that is all there was.
- Keep it short: this is read on a phone."""


@dataclass(frozen=True)
class ClipLines:
    started_at: datetime
    camera: str
    duration_s: float
    lines: list[tuple[datetime, str, str]]  # (when, speaker, text)


def camera_label(camera: str) -> str:
    return camera.removeprefix("frigate_").replace("_", " ")


def speaker_label(
    display_name: str | None,
    speaker_id: str | None,
    cluster: str | None,
    clip_time: str,
) -> str:
    if speaker_id:
        return display_name or speaker_id
    letter = "?"
    if cluster:
        digits = "".join(ch for ch in cluster if ch.isdigit())
        if digits:
            n = int(digits)
            letter = chr(65 + n) if n < 26 else str(n + 1)
    return f"Unknown {letter} ({clip_time} clip)"


def build_transcript(
    day: date, clips: list[ClipLines], tz: ZoneInfo, max_chars: int
) -> tuple[str, int, bool]:
    """The user message: the day's clips and lines. Returns (text, lines, truncated)."""

    def hm(t: datetime) -> str:
        return t.astimezone(tz).strftime("%-I:%M %p")

    out = [f"Transcript for {day:%A, %B %-d, %Y} (times are local)."]
    n = 0
    truncated = False
    for clip in clips:
        if not clip.lines:
            continue
        block = [
            f"\n[{hm(clip.started_at)}, {camera_label(clip.camera)}, {round(clip.duration_s)}s]"
        ]
        for when, speaker, text in clip.lines:
            block.append(f"{hm(when)} {speaker}: {text}")
        candidate = "\n".join(block)
        if sum(len(s) for s in out) + len(candidate) > max_chars:
            truncated = True
            out.append(
                "\n[The rest of the day is cut off: the transcript was too long.]"
            )
            break
        out.append(candidate)
        n += len(clip.lines)
    return "\n".join(out), n, truncated


class SummaryError(RuntimeError):
    pass


def complete(
    base_url: str, api_key: str, model: str, transcript: str, timeout: float
) -> dict:
    """One chat completion through LiteLLM's OpenAI-compatible API."""
    body = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 1500,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("error", {}).get("message", "")
        except ValueError:
            detail = ""
        raise SummaryError(f"LiteLLM answered {e.code}: {detail[:200]}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise SummaryError(f"LiteLLM unreachable: {e}") from e
    try:
        content = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError) as e:
        raise SummaryError("LiteLLM returned no summary") from e
    usage = data.get("usage") or {}
    return {
        "content": content,
        "model": data.get("model") or model,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }
