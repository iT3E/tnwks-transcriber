"""Transcription worker: drains the recordings queue one clip at a time."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from . import metrics
from .config import Config
from .db import DB

log = logging.getLogger(__name__)


class Worker(threading.Thread):
    def __init__(self, cfg: Config, db: DB, stop: threading.Event):
        super().__init__(name="worker", daemon=True)
        self.cfg = cfg
        self.db = db
        self.stop = stop
        self.heartbeat = time.monotonic()
        self.pipeline = None

    def run(self) -> None:
        # Models load here, not at startup, so capture runs (and the queue
        # fills) while a first-boot download is still in progress.
        from .pipeline import Pipeline

        while not self.stop.is_set() and self.pipeline is None:
            try:
                self.pipeline = Pipeline(self.cfg)
            except Exception:
                log.exception("loading models failed; retrying in 5 minutes")
                self.heartbeat = time.monotonic()
                self.stop.wait(300)
        metrics.MODELS_LOADED.set(1)
        n = self.db.requeue_interrupted()
        if n:
            log.info("requeued %d clip(s) interrupted by a restart", n)
        while not self.stop.is_set():
            self.heartbeat = time.monotonic()
            try:
                metrics.QUEUE_PENDING.set(self.db.pending_count())
                job = self.db.claim()
            except Exception:
                log.exception("database unavailable")
                self.stop.wait(30)
                continue
            if job is None:
                self.stop.wait(5)
                continue
            self._process(job)

    def _process(self, job) -> None:
        if not job.audio_path:
            self.db.fail(job.id, "audio file was pruned", retry=False)
            return
        path = Path(self.cfg.audio_dir) / job.audio_path
        if not path.exists():
            self.db.fail(job.id, f"audio file missing: {job.audio_path}", retry=False)
            metrics.PROCESSED.labels("failed").inc()
            return
        t0 = time.monotonic()
        try:
            result = self.pipeline.run(str(path))
            elapsed = time.monotonic() - t0
            self.db.save_result(
                job,
                result.turns,
                result.clusters,
                self.pipeline.model_id,
                elapsed,
                self.cfg.speaker_match_threshold,
                self.cfg.min_speaker_seconds,
            )
        except Exception as e:
            log.exception("clip %s failed (attempt %d)", job.id, job.attempts)
            self.db.fail(job.id, f"{type(e).__name__}: {e}", retry=True)
            metrics.PROCESSED.labels("failed").inc()
            return
        metrics.PROCESSED.labels("done").inc()
        metrics.PROCESSING_SECONDS.observe(elapsed)
        metrics.AUDIO_SECONDS.inc(result.duration_s)
        metrics.LAST_PROCESSED.set(time.time())
        log.info(
            "clip %s on %s: %.0fs audio in %.0fs, %d lines, %d speakers",
            job.id,
            job.camera,
            result.duration_s,
            elapsed,
            len(result.turns),
            len(result.clusters),
        )


class Pruner(threading.Thread):
    """Deletes clip files past AUDIO_RETENTION_DAYS. Transcripts stay."""

    def __init__(self, cfg: Config, db: DB, stop: threading.Event):
        super().__init__(name="pruner", daemon=True)
        self.cfg = cfg
        self.db = db
        self.stop = stop

    def run(self) -> None:
        if self.cfg.audio_retention_days == 0:
            return
        while not self.stop.wait(3600):
            try:
                self.prune_once()
            except Exception:
                log.exception("audio prune failed")

    def prune_once(self) -> int:
        n = 0
        root = Path(self.cfg.audio_dir).resolve()
        for row in self.db.prunable_audio(self.cfg.audio_retention_days):
            p = (root / row["audio_path"]).resolve()
            if root in p.parents:
                p.unlink(missing_ok=True)
                # Drop now-empty day/month/year dirs, never the camera dir or root.
                d = p.parent
                for _ in range(3):
                    if d == root or d.parent == root:
                        break
                    try:
                        d.rmdir()
                    except OSError:
                        break
                    d = d.parent
            self.db.clear_audio(str(row["id"]))
            metrics.AUDIO_PRUNED.inc()
            n += 1
        if n:
            log.info(
                "pruned %d clip file(s) older than %d days",
                n,
                self.cfg.audio_retention_days,
            )
        return n
