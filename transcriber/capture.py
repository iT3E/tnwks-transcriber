"""Audio capture: a rolling buffer per camera, cut into clips on Frigate speech.

Each camera's audio is pulled from Frigate's go2rtc restream by one ffmpeg
process and written as short Opus segments named by their start time
(`<epoch>.ogg`). Frigate's `<prefix>/<camera>/audio/speech` ON/OFF topic opens
and closes a speech session; a closed session becomes a Clip, which the
Finalizer cuts out of the buffered segments into one file under AUDIO_DIR.

The buffer lives on a RAM-backed volume and only keeps BUFFER_SECONDS (plus
whatever an open session or a pending clip still needs), so the continuous
segment churn never touches disk.
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import metrics
from .config import Config

log = logging.getLogger(__name__)

SEGMENT_EXT = ".ogg"


@dataclass(frozen=True)
class Clip:
    camera: str
    start: float  # epoch seconds
    end: float
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    path: Path


# --------------------------------------------------------------------------
# Pure logic


class SpeechSessions:
    """Turns ON/OFF speech events into clips. Not thread-safe; callers lock."""

    def __init__(self, pre_roll: float, post_roll: float, max_clip: float):
        self.pre_roll = pre_roll
        self.post_roll = post_roll
        self.max_clip = max_clip
        self._open: dict[str, float] = {}  # camera -> session start

    def on_speech(self, camera: str, on: bool, now: float) -> list[Clip]:
        if on:
            self._open.setdefault(camera, now - self.pre_roll)
            return []
        start = self._open.pop(camera, None)
        if start is None:
            return []
        return [Clip(camera, start, now + self.post_roll)]

    def tick(self, now: float) -> list[Clip]:
        """Split sessions that ran past max_clip; the session continues."""
        clips = []
        for camera, start in list(self._open.items()):
            if now - start >= self.max_clip:
                clips.append(Clip(camera, start, now))
                self._open[camera] = now
        return clips

    def close_all(self, now: float) -> list[Clip]:
        """Frigate went away or MQTT dropped: an OFF may never arrive."""
        clips = [Clip(c, s, now) for c, s in self._open.items()]
        self._open.clear()
        return clips

    def open_since(self, camera: str) -> float | None:
        return self._open.get(camera)


def list_segments(directory: Path, segment_seconds: float) -> list[Segment]:
    """Buffered segments, oldest first. A segment ends where the next begins
    (ffmpeg restarts leave gaps); the newest is assumed segment_seconds long."""
    starts: list[tuple[int, Path]] = []
    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return []
    for p in entries:
        if p.suffix != SEGMENT_EXT:
            continue
        try:
            starts.append((int(p.stem), p))
        except ValueError:
            continue
    starts.sort()
    segments = []
    for i, (start, path) in enumerate(starts):
        nominal = start + segment_seconds
        end = min(starts[i + 1][0], nominal) if i + 1 < len(starts) else nominal
        segments.append(Segment(float(start), float(end), path))
    return segments


def select_segments(segments: list[Segment], start: float, end: float) -> list[Segment]:
    return [s for s in segments if s.start < end and s.end > start]


def covered(segments: list[Segment], end: float) -> bool:
    """True once a segment has started at or after `end`, i.e. the segment
    holding `end` has been closed by ffmpeg."""
    return any(s.start >= end for s in segments)


def prunable(
    segments: list[Segment], now: float, keep_seconds: float, pin: float | None
) -> list[Segment]:
    """Segments wholly older than the buffer window and any pin."""
    cutoff = now - keep_seconds
    if pin is not None:
        cutoff = min(cutoff, pin)
    # Never prune the newest segment: ffmpeg is still writing it.
    return [s for s in segments[:-1] if s.end < cutoff]


# --------------------------------------------------------------------------
# ffmpeg


def capture_command(cfg: Config, camera: str, directory: Path) -> list[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-rtsp_transport",
        "tcp",
        # Socket timeout (microseconds): a stalled stream exits instead of hanging.
        "-timeout",
        "15000000",
        "-i",
        cfg.stream_url(camera),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libopus",
        "-b:a",
        cfg.audio_bitrate,
        "-application",
        "voip",
        "-f",
        "segment",
        "-segment_time",
        str(cfg.segment_seconds),
        "-segment_format",
        "ogg",
        "-reset_timestamps",
        "1",
        "-strftime",
        "1",
        str(directory / f"%s{SEGMENT_EXT}"),
    ]


def cut_command(
    segments: list[Segment],
    start: float,
    end: float,
    list_file: Path,
    out: Path,
    bitrate: str,
) -> list[str]:
    offset = max(0.0, start - segments[0].start)
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-ss",
        f"{offset:.3f}",
        "-t",
        f"{end - start:.3f}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libopus",
        "-b:a",
        bitrate,
        "-application",
        "voip",
        str(out),
    ]


def clip_relpath(clip: Clip, started: float) -> str:
    t = datetime.fromtimestamp(started, tz=timezone.utc)
    return f"{clip.camera}/{t:%Y/%m/%d}/{t:%Y%m%dT%H%M%SZ}-{clip.id[:8]}.ogg"


class CameraCapture(threading.Thread):
    """Keeps one ffmpeg running for a camera, restarting it with backoff."""

    def __init__(self, cfg: Config, camera: str, stop: threading.Event):
        super().__init__(name=f"capture-{camera}", daemon=True)
        self.cfg = cfg
        self.camera = camera
        self.stop = stop
        self.directory = Path(cfg.buffer_dir) / camera
        self.proc: subprocess.Popen | None = None

    def run(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        backoff = 5.0
        while not self.stop.is_set():
            started = time.monotonic()
            cmd = capture_command(self.cfg, self.camera, self.directory)
            log.info("capture %s: starting ffmpeg", self.camera)
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            metrics.CAPTURE_UP.labels(self.camera).set(1)
            _, stderr = self.proc.communicate()
            metrics.CAPTURE_UP.labels(self.camera).set(0)
            if self.stop.is_set():
                break
            metrics.CAPTURE_RESTARTS.labels(self.camera).inc()
            # The stream URL can carry credentials if go2rtc ever gets them, so
            # log ffmpeg's last lines but never the command line.
            tail = " | ".join((stderr or "").strip().splitlines()[-3:])
            log.warning(
                "capture %s: ffmpeg exited %s: %s",
                self.camera,
                self.proc.returncode,
                tail,
            )
            if time.monotonic() - started > 60:
                backoff = 5.0
            self.stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)

    def terminate(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Capture:
    """Owns the per-camera buffers, the speech sessions and the finalizer."""

    def __init__(
        self,
        cfg: Config,
        on_clip: Callable[[Clip, str, float, float, int], None],
        stop: threading.Event,
    ):
        self.cfg = cfg
        self.on_clip = on_clip  # (clip, relpath, started, duration, bytes)
        self.stop = stop
        self.lock = threading.Lock()
        self.sessions = SpeechSessions(
            cfg.pre_roll_seconds, cfg.post_roll_seconds, cfg.max_clip_seconds
        )
        self.pending: queue.Queue[Clip] = queue.Queue()
        self._pending_starts: dict[str, list[float]] = {c: [] for c in cfg.cameras}
        self.cameras = [CameraCapture(cfg, c, stop) for c in cfg.cameras]
        self.threads: list[threading.Thread] = []

    # -- events (MQTT thread)

    def speech(self, camera: str, on: bool, now: float | None = None) -> None:
        if camera not in self.cfg.cameras:
            return
        now = time.time() if now is None else now
        with self.lock:
            clips = self.sessions.on_speech(camera, on, now)
        log.debug("speech %s %s", camera, "ON" if on else "OFF")
        self._enqueue(clips)

    def interrupt(self, reason: str) -> None:
        with self.lock:
            clips = self.sessions.close_all(time.time())
        if clips:
            log.info("closing %d open speech session(s): %s", len(clips), reason)
        self._enqueue(clips)

    def _enqueue(self, clips: list[Clip]) -> None:
        for clip in clips:
            with self.lock:
                self._pending_starts[clip.camera].append(clip.start)
            self.pending.put(clip)

    # -- threads

    def start(self) -> None:
        for c in self.cameras:
            c.start()
        for target, name in (
            (self._finalize_loop, "finalizer"),
            (self._housekeeping_loop, "buffer"),
        ):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self.threads.append(t)

    def alive(self) -> bool:
        return all(t.is_alive() for t in [*self.cameras, *self.threads])

    def shutdown(self) -> None:
        for c in self.cameras:
            c.terminate()

    def _pin(self, camera: str) -> float | None:
        with self.lock:
            candidates = list(self._pending_starts[camera])
            open_since = self.sessions.open_since(camera)
        if open_since is not None:
            candidates.append(open_since)
        return min(candidates) if candidates else None

    def _housekeeping_loop(self) -> None:
        while not self.stop.wait(self.cfg.segment_seconds / 2):
            now = time.time()
            with self.lock:
                clips = self.sessions.tick(now)
            self._enqueue(clips)
            for cam in self.cfg.cameras:
                directory = Path(self.cfg.buffer_dir) / cam
                segs = list_segments(directory, self.cfg.segment_seconds)
                for s in prunable(segs, now, self.cfg.buffer_seconds, self._pin(cam)):
                    s.path.unlink(missing_ok=True)

    def drain(self, timeout: float) -> bool:
        """Wait for queued clips to be cut (used at shutdown, before ffmpeg stops)."""
        deadline = time.time() + timeout
        while self.pending.unfinished_tasks and time.time() < deadline:
            time.sleep(0.5)
        return not self.pending.unfinished_tasks

    def _finalize_loop(self) -> None:
        # Keeps running after stop until the queue is empty, so the clip cut
        # at shutdown is still written.
        while not (self.stop.is_set() and self.pending.empty()):
            try:
                clip = self.pending.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._finalize(clip)
            except Exception:
                log.exception("clip %s on %s failed", clip.id, clip.camera)
                metrics.CLIPS_DROPPED.labels(clip.camera, "error").inc()
            finally:
                with self.lock:
                    starts = self._pending_starts[clip.camera]
                    if clip.start in starts:
                        starts.remove(clip.start)
                self.pending.task_done()

    def _finalize(self, clip: Clip) -> None:
        directory = Path(self.cfg.buffer_dir) / clip.camera
        # Wait for ffmpeg to close the segment that holds the clip's end.
        deadline = time.time() + 3 * self.cfg.segment_seconds + 10
        segs = list_segments(directory, self.cfg.segment_seconds)
        while not covered(segs, clip.end) and time.time() < deadline:
            time.sleep(1.0)
            segs = list_segments(directory, self.cfg.segment_seconds)
        chosen = select_segments(segs, clip.start, clip.end)
        if not covered(segs, clip.end):
            # Stream died mid-clip: keep what was captured, minus the open segment.
            chosen = [s for s in chosen if s is not segs[-1]] if segs else []
        if not chosen:
            log.warning(
                "clip %s on %s: no buffered audio (stream down?)", clip.id, clip.camera
            )
            metrics.CLIPS_DROPPED.labels(clip.camera, "no_audio").inc()
            return
        start = max(clip.start, chosen[0].start)
        end = min(clip.end, chosen[-1].end)
        if end - start < 1.0:
            metrics.CLIPS_DROPPED.labels(clip.camera, "too_short").inc()
            return
        rel = clip_relpath(clip, start)
        out = Path(self.cfg.audio_dir) / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        list_file = Path(self.cfg.buffer_dir) / f".{clip.id}.txt"
        list_file.write_text("".join(f"file '{s.path}'\n" for s in chosen))
        try:
            cmd = cut_command(
                chosen, start, end, list_file, out, self.cfg.audio_bitrate
            )
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        finally:
            list_file.unlink(missing_ok=True)
        if res.returncode != 0 or not out.exists():
            out.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg cut failed: {res.stderr.strip()[-300:]}")
        size = out.stat().st_size
        metrics.CLIPS.labels(clip.camera).inc()
        log.info(
            "clip %s on %s: %.1fs, %d bytes", clip.id, clip.camera, end - start, size
        )
        self.on_clip(clip, rel, start, end - start, size)


def ensure_dirs(cfg: Config) -> None:
    for d in (cfg.audio_dir, cfg.buffer_dir, cfg.models_dir):
        os.makedirs(d, exist_ok=True)
