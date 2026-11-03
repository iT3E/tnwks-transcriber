"""`web`: the JSON API the frontend (tnwks-transcriber-web) calls, under /api.

Runs as its own container in the transcriber pod: it shares the audio volume
and the database, and imports nothing from the model pipeline, so it starts
in a second and stays up while a clip is being transcribed.

There is no auth here. The ingress puts oauth2-proxy (one Cognito group) in
front of every path; keep this Service off any unauthenticated route.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Config
from .db import DB
from .speakers import valid_speaker_id
from .summary import (
    PROMPT_VERSION,
    ClipLines,
    SummaryError,
    build_transcript,
    complete,
    speaker_label,
)

log = logging.getLogger(__name__)

AUDIO_MEDIA_TYPE = "audio/ogg"


# --------------------------------------------------------------------------
# Pure helpers (unit-tested)


def day_bounds(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """[start, end) of a local calendar day, as aware datetimes (DST-safe)."""
    start = datetime.combine(day, time.min, tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz)
    return start, end


def merge_intervals(
    intervals: list[tuple[float, float]], gap: float = 0.25
) -> list[tuple[float, float]]:
    """Sorted, overlapping or near-touching intervals merged."""
    out: list[tuple[float, float]] = []
    for a, b in sorted((min(a, b), max(a, b)) for a, b in intervals):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def select_filter(intervals: list[tuple[float, float]], pad: float = 0.15) -> str:
    """ffmpeg -af expression keeping only these intervals, back to back."""
    parts = "+".join(
        f"between(t,{max(0.0, a - pad):.3f},{b + pad:.3f})" for a, b in intervals
    )
    return f"aselect='{parts}',asetpts=N/SR/TB"


def clean_display_name(name: str | None) -> str | None:
    if name is None:
        return None
    name = " ".join(name.split())
    return name or None


# --------------------------------------------------------------------------
# Models


class Cluster(BaseModel):
    cluster: str
    speech_s: float
    speaker_id: str | None
    display_name: str | None
    similarity: float | None
    source: str
    has_embedding: bool


class Line(BaseModel):
    idx: int
    start_s: float
    end_s: float
    started_at: datetime
    cluster: str | None
    text: str


class Recording(BaseModel):
    id: str
    camera: str
    started_at: datetime
    ended_at: datetime
    duration_s: float
    status: str
    error: str | None
    has_audio: bool
    clusters: list[Cluster]
    lines: list[Line]


class DaySummary(BaseModel):
    day: date
    recordings: int
    audio_s: float
    pending: int
    lines: int


class Summary(BaseModel):
    day: date
    created_at: datetime
    model: str
    input_lines: int
    truncated: bool
    content: str


class Day(BaseModel):
    day: date
    timezone: str
    recordings: list[Recording]
    summary: Summary | None = None
    summaries_enabled: bool = False


class Speaker(BaseModel):
    id: str
    display_name: str | None
    samples: int
    clusters: int
    minutes: float


class SpeakerCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=64)
    id: str | None = Field(
        default=None, description="Neutral key; generated (personN) if omitted"
    )


class SpeakerUpdate(BaseModel):
    display_name: str | None = Field(default=None, max_length=64)


class Assign(BaseModel):
    speaker_id: str


class Relabeled(BaseModel):
    relabeled: int


class SearchHit(BaseModel):
    started_at: datetime
    camera: str
    speaker: str
    display_name: str | None
    text: str
    recording_id: str
    cluster: str | None


# --------------------------------------------------------------------------
# App


def create_app(cfg: Config, db: DB | None = None) -> FastAPI:
    db = db or DB(cfg.database_url)
    tz = ZoneInfo(cfg.timezone)
    audio_root = Path(cfg.audio_dir).resolve()
    cache_dir = Path(cfg.cache_dir)
    app = FastAPI(
        title="tnwks-transcriber",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )

    def _recordings(rows: list[dict]) -> list[Recording]:
        ids = [r["id"] for r in rows]
        clusters: dict = defaultdict(list)
        for c in db.clusters_for(ids):
            clusters[c["recording_id"]].append(
                Cluster(**{k: v for k, v in c.items() if k != "recording_id"})
            )
        lines: dict = defaultdict(list)
        for ln in db.lines_for(ids):
            lines[ln["recording_id"]].append(
                Line(**{k: v for k, v in ln.items() if k != "recording_id"})
            )
        return [
            Recording(
                id=str(r["id"]),
                camera=r["camera"],
                started_at=r["started_at"],
                ended_at=r["ended_at"],
                duration_s=r["duration_s"],
                status=r["status"],
                error=r["error"],
                has_audio=r["has_audio"],
                clusters=clusters[r["id"]],
                lines=lines[r["id"]],
            )
            for r in rows
        ]

    def _audio_path(rec: dict) -> Path:
        if not rec or not rec.get("audio_path"):
            raise HTTPException(404, "no audio for this recording")
        p = (audio_root / rec["audio_path"]).resolve()
        if audio_root not in p.parents or not p.is_file():
            raise HTTPException(404, "audio file missing")
        return p

    def _rec_or_404(rec_id: str) -> dict:
        try:
            rec = db.recording(rec_id)
        except Exception as e:  # malformed uuid
            raise HTTPException(404, "no such recording") from e
        if rec is None:
            raise HTTPException(404, "no such recording")
        return rec

    def _speaker_or_404(speaker_id: str) -> None:
        if not valid_speaker_id(speaker_id) or not db.speaker_exists(speaker_id):
            raise HTTPException(404, "no such speaker")

    def _relabel() -> int:
        return db.relabel(cfg.speaker_match_threshold, cfg.min_speaker_seconds)

    @app.get("/api/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/api/days", response_model=list[DaySummary])
    def days(limit: int = Query(60, ge=1, le=1000)):
        return db.days(cfg.timezone, limit)

    @app.get("/api/days/{day}", response_model=Day)
    def day(day: date):
        start, end = day_bounds(day, tz)
        latest = db.latest_summary(day)
        return Day(
            day=day,
            timezone=cfg.timezone,
            recordings=_recordings(db.recordings_between(start, end)),
            summary=Summary(**latest) if latest else None,
            summaries_enabled=bool(cfg.litellm_api_key),
        )

    @app.post("/api/days/{day}/summary", response_model=Summary, status_code=201)
    def summarize(day: date):
        """Summarize the day's transcript with the LLM (LiteLLM) and store it."""
        if not cfg.litellm_api_key:
            raise HTTPException(
                503, "summaries are not configured (no LITELLM_API_KEY)"
            )
        start, end = day_bounds(day, tz)
        clips: dict = {}
        for r in db.day_transcript(start, end):
            clip = clips.get(r["recording_id"])
            if clip is None:
                clip = clips[r["recording_id"]] = ClipLines(
                    r["clip_started_at"], r["camera"], r["duration_s"], []
                )
            clip_time = r["clip_started_at"].astimezone(tz).strftime("%-I:%M %p")
            who = speaker_label(
                r["display_name"], r["speaker_id"], r["cluster"], clip_time
            )
            clip.lines.append((r["started_at"], who, r["text"]))
        transcript, n, truncated = build_transcript(
            day, list(clips.values()), tz, cfg.summary_max_chars
        )
        if n == 0:
            raise HTTPException(409, "nothing was transcribed on this day")
        try:
            out = complete(
                cfg.litellm_url,
                cfg.litellm_api_key,
                cfg.summary_model,
                transcript,
                cfg.summary_timeout_s,
            )
        except SummaryError as e:
            log.error("summary for %s failed: %s", day, e)
            raise HTTPException(502, str(e)) from e
        row = db.save_summary(
            day,
            out["model"],
            PROMPT_VERSION,
            n,
            truncated,
            out["input_tokens"],
            out["output_tokens"],
            out["content"],
        )
        log.info(
            "summary for %s: %d lines, %s in / %s out tokens",
            day,
            n,
            out["input_tokens"],
            out["output_tokens"],
        )
        return Summary(**row)

    @app.get("/api/recordings/{rec_id}", response_model=Recording)
    def recording(rec_id: str):
        return _recordings([_rec_or_404(rec_id)])[0]

    @app.get("/api/recordings/{rec_id}/audio")
    def recording_audio(rec_id: str):
        return FileResponse(
            _audio_path(_rec_or_404(rec_id)), media_type=AUDIO_MEDIA_TYPE
        )

    @app.get("/api/recordings/{rec_id}/clusters/{cluster}/audio")
    def cluster_audio(rec_id: str, cluster: str):
        """Only what one diarized speaker said in the clip, back to back."""
        src = _audio_path(_rec_or_404(rec_id))
        turns = merge_intervals(db.cluster_turns(rec_id, cluster))
        if not turns:
            raise HTTPException(404, "no lines for this speaker in this recording")
        key = hashlib.sha256(f"{rec_id}/{cluster}/{turns}".encode()).hexdigest()[:24]
        out = cache_dir / f"{key}.ogg"
        if not out.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.ogg")
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src), "-af", select_filter(turns),
                "-ac", "1", "-c:a", "libopus", "-b:a", cfg.audio_bitrate, str(tmp),
            ]  # fmt: skip
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                tmp.unlink(missing_ok=True)
                log.error(
                    "cluster audio for %s %s failed: %s",
                    rec_id,
                    cluster,
                    res.stderr[-300:],
                )
                raise HTTPException(500, "could not cut the audio")
            tmp.rename(out)
        return FileResponse(out, media_type=AUDIO_MEDIA_TYPE)

    @app.get("/api/speakers", response_model=list[Speaker])
    def speakers():
        return [
            Speaker(
                id=r["id"],
                display_name=r["display_name"],
                samples=r["samples"],
                clusters=r["clusters"],
                minutes=float(r["minutes"] or 0),
            )
            for r in db.speakers()
        ]

    @app.post("/api/speakers", response_model=Speaker, status_code=201)
    def create_speaker(body: SpeakerCreate):
        sid = body.id or db.next_speaker_id()
        if not valid_speaker_id(sid):
            raise HTTPException(
                422,
                "id must be a neutral key: lowercase letter, then letters, digits, _ or -",
            )
        if db.speaker_exists(sid):
            raise HTTPException(409, "that id exists")
        name = clean_display_name(body.display_name)
        db.create_speaker(sid, name)
        return Speaker(id=sid, display_name=name, samples=0, clusters=0, minutes=0)

    @app.patch("/api/speakers/{speaker_id}", response_model=Speaker)
    def update_speaker(speaker_id: str, body: SpeakerUpdate):
        _speaker_or_404(speaker_id)
        db.set_display_name(speaker_id, clean_display_name(body.display_name))
        return next(s for s in speakers() if s.id == speaker_id)

    @app.delete("/api/speakers/{speaker_id}", response_model=Relabeled)
    def delete_speaker(speaker_id: str):
        _speaker_or_404(speaker_id)
        db.delete_speaker(speaker_id)
        return Relabeled(relabeled=_relabel())

    @app.put(
        "/api/recordings/{rec_id}/clusters/{cluster}/speaker", response_model=Relabeled
    )
    def assign(rec_id: str, cluster: str, body: Assign):
        """Enroll: this cluster is that speaker. Every auto label is re-matched."""
        _rec_or_404(rec_id)
        _speaker_or_404(body.speaker_id)
        try:
            db.enroll(rec_id, cluster, body.speaker_id)
        except LookupError as e:
            raise HTTPException(409, str(e)) from e
        return Relabeled(relabeled=_relabel())

    @app.delete(
        "/api/recordings/{rec_id}/clusters/{cluster}/speaker", response_model=Relabeled
    )
    def unassign(rec_id: str, cluster: str):
        _rec_or_404(rec_id)
        db.unenroll(rec_id, cluster)
        return Relabeled(relabeled=_relabel())

    @app.get("/api/search", response_model=list[SearchHit])
    def search(
        q: str = Query(min_length=2, max_length=200),
        limit: int = Query(50, ge=1, le=500),
    ):
        return [
            SearchHit(**{**r, "recording_id": str(r["recording_id"])})
            for r in db.search(q, limit)
        ]

    return app


def run(cfg: Config) -> int:
    import uvicorn

    db = DB(cfg.database_url)
    db.migrate()
    uvicorn.run(
        create_app(cfg, db),
        host="0.0.0.0",
        port=cfg.web_port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=cfg.log_level.lower(),
        access_log=False,
    )
    return 0
