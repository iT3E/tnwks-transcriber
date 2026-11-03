"""Voiceprint matching: map a clip's diarization clusters to enrolled speakers.

Diarization labels are per clip (SPEAKER_00 in one clip is unrelated to
SPEAKER_00 in the next). Each cluster comes with an embedding; an enrolled
speaker's voiceprint is the normalized mean of the embeddings it was enrolled
from. A cluster takes the most similar voiceprint above the threshold, one
speaker per cluster and one cluster per speaker within a clip.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Speaker ids are neutral keys (adult1, kid2, guest_a), never names.
SPEAKER_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


def valid_speaker_id(s: str) -> bool:
    return bool(SPEAKER_ID_RE.match(s))


def normalize(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n == 0:
        raise ValueError("zero or non-finite embedding")
    return a / n


def voiceprints(samples: dict[str, list]) -> dict[str, np.ndarray]:
    out = {}
    for speaker, embs in samples.items():
        good = []
        for e in embs:
            try:
                good.append(normalize(e))
            except ValueError:
                continue
        if good:
            out[speaker] = normalize(np.mean(good, axis=0))
    return out


@dataclass(frozen=True)
class Match:
    speaker_id: str | None
    similarity: float | None


def assign(
    clusters: dict[str, list | None],
    prints: dict[str, np.ndarray],
    threshold: float,
    eligible: set[str] | None = None,
    taken: set[str] = frozenset(),
) -> dict[str, Match]:
    """Greedy one-to-one assignment by descending similarity.

    clusters: label -> embedding (None when diarization gave none)
    eligible: labels allowed to match (e.g. enough speech); others stay unknown
    taken:    speaker ids already used in this clip (manual labels)
    """
    result = {label: Match(None, None) for label in clusters}
    pairs: list[tuple[float, str, str]] = []
    for label, emb in clusters.items():
        if emb is None or (eligible is not None and label not in eligible):
            continue
        try:
            v = normalize(emb)
        except ValueError:
            continue
        best_sim = None
        for speaker, p in prints.items():
            if len(p) != len(v):
                continue
            sim = float(np.dot(v, p))
            best_sim = sim if best_sim is None else max(best_sim, sim)
            if speaker not in taken and sim >= threshold:
                pairs.append((sim, label, speaker))
        # Keep the best similarity even when unmatched: it helps tuning.
        result[label] = Match(None, best_sim)
    used_labels: set[str] = set()
    used_speakers: set[str] = set(taken)
    for sim, label, speaker in sorted(pairs, reverse=True):
        if label in used_labels or speaker in used_speakers:
            continue
        result[label] = Match(speaker, sim)
        used_labels.add(label)
        used_speakers.add(speaker)
    return result
