"""Speaker turns from WhisperX's aligned, speaker-assigned segments.

A Whisper segment can hold more than one speaker's words, so lines are rebuilt
from the words: a new turn starts at every segment boundary and at every
change of speaker. Words alignment couldn't place (no timestamps, no speaker)
stay with the turn they're in.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Turn:
    start: float
    end: float
    cluster: str | None
    text: str


def _join(words: list[str]) -> str:
    return " ".join(w.strip() for w in words if w.strip())


def _segment_turns(seg: dict) -> list[Turn]:
    seg_start = float(seg.get("start", 0.0))
    seg_end = float(seg.get("end", seg_start))
    words = seg.get("words") or []
    if not words:
        text = (seg.get("text") or "").strip()
        return [Turn(seg_start, seg_end, seg.get("speaker"), text)] if text else []

    # Group consecutive words by speaker; unattributed words join the
    # current group.
    groups: list[tuple[str | None, list[dict]]] = []
    for w in words:
        spk = w.get("speaker")
        if not groups:
            groups.append((spk, [w]))
        elif spk is not None and groups[-1][0] is not None and spk != groups[-1][0]:
            groups.append((spk, [w]))
        else:
            if groups[-1][0] is None and spk is not None:
                groups[-1] = (spk, groups[-1][1])
            groups[-1][1].append(w)

    turns = []
    for spk, ws in groups:
        text = _join([w.get("word", "") for w in ws])
        if not text:
            continue
        starts = [float(w["start"]) for w in ws if "start" in w]
        ends = [float(w["end"]) for w in ws if "end" in w]
        turns.append(
            Turn(
                starts[0] if starts else seg_start,
                ends[-1] if ends else seg_end,
                spk if spk is not None else seg.get("speaker"),
                text,
            )
        )
    return turns


def build_turns(segments: list[dict]) -> list[Turn]:
    turns: list[Turn] = []
    for seg in segments:
        turns.extend(_segment_turns(seg))
    return turns


def speech_seconds(diarization_rows) -> dict[str, float]:
    """Total diarized speech per cluster from (start, end, speaker) rows."""
    out: dict[str, float] = {}
    for start, end, speaker in diarization_rows:
        out[speaker] = out.get(speaker, 0.0) + max(0.0, float(end) - float(start))
    return out
