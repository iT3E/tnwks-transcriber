"""Postgres storage. The `vector` extension must already exist in the database
(the cnpg Database CR creates it; the app's role can't).

Tables:
  recordings          one row per clip; also the work queue (status)
  segments            speaker turns: text with start/end, the clip's cluster label
  recording_speakers  each clip's diarization clusters: embedding, matched speaker
  speakers            enrolled speaker ids (neutral keys)
  speaker_samples     the cluster embeddings a speaker was enrolled from
  transcript (view)   segments joined to their speaker, in wall-clock time
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg.rows import dict_row

from .speakers import assign, voiceprints

log = logging.getLogger(__name__)

MIGRATIONS: list[str] = [
    # 1
    """
    CREATE TABLE speakers (
        id          text PRIMARY KEY CHECK (id ~ '^[a-z][a-z0-9_-]{0,31}$'),
        created_at  timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE recordings (
        id            uuid PRIMARY KEY,
        camera        text NOT NULL,
        started_at    timestamptz NOT NULL,
        ended_at      timestamptz NOT NULL,
        duration_s    real NOT NULL,
        audio_path    text,
        audio_bytes   bigint,
        status        text NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending', 'processing', 'done', 'failed')),
        attempts      int NOT NULL DEFAULT 0,
        error         text,
        model         text,
        processing_s  real,
        created_at    timestamptz NOT NULL DEFAULT now(),
        processed_at  timestamptz
    );
    CREATE INDEX recordings_status_idx ON recordings (status, started_at);
    CREATE INDEX recordings_camera_idx ON recordings (camera, started_at);
    CREATE TABLE recording_speakers (
        recording_id  uuid NOT NULL REFERENCES recordings ON DELETE CASCADE,
        cluster       text NOT NULL,
        speech_s      real NOT NULL,
        embedding     vector,
        speaker_id    text REFERENCES speakers ON DELETE SET NULL ON UPDATE CASCADE,
        similarity    real,
        source        text NOT NULL DEFAULT 'auto' CHECK (source IN ('auto', 'manual')),
        PRIMARY KEY (recording_id, cluster)
    );
    CREATE INDEX recording_speakers_speaker_idx ON recording_speakers (speaker_id);
    CREATE TABLE segments (
        id            bigserial PRIMARY KEY,
        recording_id  uuid NOT NULL REFERENCES recordings ON DELETE CASCADE,
        idx           int NOT NULL,
        start_s       real NOT NULL,
        end_s         real NOT NULL,
        started_at    timestamptz NOT NULL,
        cluster       text,
        text          text NOT NULL,
        UNIQUE (recording_id, idx)
    );
    CREATE INDEX segments_started_idx ON segments (started_at);
    CREATE INDEX segments_fts_idx ON segments USING gin (to_tsvector('english', text));
    CREATE TABLE speaker_samples (
        id            bigserial PRIMARY KEY,
        speaker_id    text NOT NULL REFERENCES speakers ON DELETE CASCADE ON UPDATE CASCADE,
        recording_id  uuid REFERENCES recordings ON DELETE SET NULL,
        cluster       text,
        embedding     vector NOT NULL,
        created_at    timestamptz NOT NULL DEFAULT now(),
        UNIQUE (recording_id, cluster)
    );
    CREATE VIEW transcript AS
        SELECT s.started_at,
               s.started_at + make_interval(secs => (s.end_s - s.start_s)) AS ended_at,
               r.camera,
               COALESCE(rs.speaker_id, 'unknown') AS speaker,
               s.text,
               s.recording_id,
               s.cluster,
               rs.similarity
          FROM segments s
          JOIN recordings r ON r.id = s.recording_id
          LEFT JOIN recording_speakers rs
                 ON rs.recording_id = s.recording_id AND rs.cluster = s.cluster;
    """,
    # 2: a display name per speaker, set in the web UI. Runtime data only:
    # it lives in this database, never in git or the image. The id stays
    # the neutral key everything references.
    """
    ALTER TABLE speakers ADD COLUMN display_name text
        CHECK (display_name IS NULL OR length(display_name) BETWEEN 1 AND 64);
    """,
    # 3: daily summaries from the LLM, newest kept per regeneration.
    """
    CREATE TABLE summaries (
        id              bigserial PRIMARY KEY,
        day             date NOT NULL,
        created_at      timestamptz NOT NULL DEFAULT now(),
        model           text NOT NULL,
        prompt_version  int NOT NULL,
        input_lines     int NOT NULL,
        truncated       boolean NOT NULL DEFAULT false,
        input_tokens    int,
        output_tokens   int,
        content         text NOT NULL
    );
    CREATE INDEX summaries_day_idx ON summaries (day, created_at DESC);
    """,
]


def _vec(v) -> str | None:
    return None if v is None else "[" + ",".join(f"{float(x):.7g}" for x in v) + "]"


def _unvec(s: str | None):
    return None if s is None else json.loads(s)


@dataclass
class Job:
    id: str
    camera: str
    started_at: datetime
    duration_s: float
    audio_path: str | None
    attempts: int


class DB:
    def __init__(self, url: str):
        self.url = url

    @contextmanager
    def conn(self):
        with psycopg.connect(self.url, row_factory=dict_row, connect_timeout=10) as c:
            yield c

    # -- schema

    def has_vector(self) -> bool:
        with self.conn() as c:
            return (
                c.execute(
                    "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
                ).fetchone()
                is not None
            )

    def migrate(self) -> int:
        with self.conn() as c:
            c.execute(
                "SELECT pg_advisory_xact_lock(hashtext('tnwks-transcriber-migrate'))"
            )
            c.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version int PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            row = c.execute(
                "SELECT coalesce(max(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            current = row["v"]
            for version, sql in enumerate(MIGRATIONS, start=1):
                if version <= current:
                    continue
                log.info("applying schema migration %d", version)
                c.execute(sql)
                c.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
                )
            return len(MIGRATIONS)

    # -- queue

    def add_recording(
        self,
        rec_id: str,
        camera: str,
        started: float,
        duration: float,
        path: str,
        size: int,
    ) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO recordings (id, camera, started_at, ended_at, duration_s, audio_path, audio_bytes) "
                "VALUES (%s, %s, to_timestamp(%s), to_timestamp(%s), %s, %s, %s)",
                (rec_id, camera, started, started + duration, duration, path, size),
            )

    def requeue_interrupted(self) -> int:
        """Single replica: anything 'processing' at startup was cut off by a restart."""
        with self.conn() as c:
            return c.execute(
                "UPDATE recordings SET status = 'pending' WHERE status = 'processing'"
            ).rowcount

    def pending_count(self) -> int:
        with self.conn() as c:
            return c.execute(
                "SELECT count(*) AS n FROM recordings WHERE status = 'pending'"
            ).fetchone()["n"]

    def claim(self, max_attempts: int = 3) -> Job | None:
        with self.conn() as c:
            c.execute(
                "UPDATE recordings SET status = 'failed', error = coalesce(error, 'too many attempts') "
                "WHERE status = 'pending' AND attempts >= %s",
                (max_attempts,),
            )
            row = c.execute(
                """
                UPDATE recordings SET status = 'processing', attempts = attempts + 1
                 WHERE id = (SELECT id FROM recordings WHERE status = 'pending'
                              ORDER BY started_at LIMIT 1 FOR UPDATE SKIP LOCKED)
                RETURNING id, camera, started_at, duration_s, audio_path, attempts
                """
            ).fetchone()
        return (
            None
            if row is None
            else Job(
                str(row["id"]),
                row["camera"],
                row["started_at"],
                row["duration_s"],
                row["audio_path"],
                row["attempts"],
            )
        )

    def fail(self, rec_id: str, error: str, retry: bool) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE recordings SET status = %s, error = %s WHERE id = %s",
                ("pending" if retry else "failed", error[:2000], rec_id),
            )

    def reprocess(self, rec_id: str | None = None, failed: bool = False) -> int:
        with self.conn() as c:
            if failed:
                return c.execute(
                    "UPDATE recordings SET status = 'pending', attempts = 0, error = NULL "
                    "WHERE status = 'failed' AND audio_path IS NOT NULL"
                ).rowcount
            return c.execute(
                "UPDATE recordings SET status = 'pending', attempts = 0, error = NULL "
                "WHERE id = %s AND audio_path IS NOT NULL",
                (rec_id,),
            ).rowcount

    # -- results

    def save_result(
        self,
        job: Job,
        turns,
        clusters: dict[str, tuple[float, list | None]],
        model: str,
        processing_s: float,
        threshold: float,
        min_speech: float,
    ) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM segments WHERE recording_id = %s", (job.id,))
            # Keep manual labels across a reprocess only if the cluster label survives.
            manual = {
                r["cluster"]: r["speaker_id"]
                for r in c.execute(
                    "SELECT cluster, speaker_id FROM recording_speakers "
                    "WHERE recording_id = %s AND source = 'manual'",
                    (job.id,),
                )
            }
            c.execute(
                "DELETE FROM recording_speakers WHERE recording_id = %s", (job.id,)
            )
            prints = voiceprints(self._samples(c))
            eligible = {
                k
                for k, (secs, emb) in clusters.items()
                if secs >= min_speech and emb is not None
            }
            taken = {s for k, s in manual.items() if k in clusters and s}
            matches = assign(
                {k: emb for k, (_, emb) in clusters.items() if k not in manual},
                prints,
                threshold,
                eligible,
                taken,
            )
            for label, (secs, emb) in clusters.items():
                if label in manual:
                    spk, sim, src = manual[label], None, "manual"
                else:
                    m = matches[label]
                    spk, sim, src = m.speaker_id, m.similarity, "auto"
                c.execute(
                    "INSERT INTO recording_speakers (recording_id, cluster, speech_s, embedding, speaker_id, similarity, source) "
                    "VALUES (%s, %s, %s, %s::vector, %s, %s, %s)",
                    (job.id, label, secs, _vec(emb), spk, sim, src),
                )
            for i, t in enumerate(turns):
                c.execute(
                    "INSERT INTO segments (recording_id, idx, start_s, end_s, started_at, cluster, text) "
                    "VALUES (%s, %s, %s, %s, %s + make_interval(secs => %s), %s, %s)",
                    (
                        job.id,
                        i,
                        t.start,
                        t.end,
                        job.started_at,
                        t.start,
                        t.cluster,
                        t.text,
                    ),
                )
            c.execute(
                "UPDATE recordings SET status = 'done', error = NULL, model = %s, processing_s = %s, "
                "processed_at = now() WHERE id = %s",
                (model, processing_s, job.id),
            )

    # -- speakers

    @staticmethod
    def _samples(c) -> dict[str, list]:
        out: dict[str, list] = {}
        for r in c.execute(
            "SELECT speaker_id, embedding::text AS e FROM speaker_samples"
        ):
            out.setdefault(r["speaker_id"], []).append(_unvec(r["e"]))
        return out

    def enroll(self, rec_id: str, cluster: str, speaker: str) -> None:
        with self.conn() as c:
            row = c.execute(
                "SELECT embedding::text AS e FROM recording_speakers WHERE recording_id = %s AND cluster = %s",
                (rec_id, cluster),
            ).fetchone()
            if row is None:
                raise LookupError(f"no cluster {cluster} in recording {rec_id}")
            if row["e"] is None:
                raise LookupError(
                    "that cluster has no embedding (too little speech); pick another"
                )
            c.execute(
                "INSERT INTO speakers (id) VALUES (%s) ON CONFLICT DO NOTHING",
                (speaker,),
            )
            # The same speaker can't be two clusters of one clip.
            c.execute(
                "UPDATE recording_speakers SET speaker_id = NULL, similarity = NULL, source = 'auto' "
                "WHERE recording_id = %s AND speaker_id = %s AND cluster <> %s",
                (rec_id, speaker, cluster),
            )
            c.execute(
                "UPDATE recording_speakers SET speaker_id = %s, similarity = NULL, source = 'manual' "
                "WHERE recording_id = %s AND cluster = %s",
                (speaker, rec_id, cluster),
            )
            c.execute(
                "INSERT INTO speaker_samples (speaker_id, recording_id, cluster, embedding) "
                "VALUES (%s, %s, %s, %s::vector) "
                "ON CONFLICT (recording_id, cluster) DO UPDATE SET speaker_id = EXCLUDED.speaker_id",
                (speaker, rec_id, cluster, row["e"]),
            )

    def unenroll(self, rec_id: str, cluster: str) -> int:
        with self.conn() as c:
            n = c.execute(
                "DELETE FROM speaker_samples WHERE recording_id = %s AND cluster = %s",
                (rec_id, cluster),
            ).rowcount
            c.execute(
                "UPDATE recording_speakers SET speaker_id = NULL, similarity = NULL, source = 'auto' "
                "WHERE recording_id = %s AND cluster = %s",
                (rec_id, cluster),
            )
            return n

    def rename_speaker(self, old: str, new: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE speakers SET id = %s WHERE id = %s", (new, old))

    def delete_speaker(self, speaker: str) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE recording_speakers SET source = 'auto', similarity = NULL WHERE speaker_id = %s",
                (speaker,),
            )
            c.execute("DELETE FROM speakers WHERE id = %s", (speaker,))

    def relabel(self, threshold: float, min_speech: float) -> int:
        """Re-match every auto-labeled cluster against the current voiceprints."""
        changed = 0
        with self.conn() as c:
            prints = voiceprints(self._samples(c))
            rows = c.execute(
                "SELECT recording_id, cluster, speech_s, embedding::text AS e, speaker_id, source "
                "FROM recording_speakers ORDER BY recording_id"
            ).fetchall()
            by_rec: dict[str, list[dict]] = {}
            for r in rows:
                by_rec.setdefault(str(r["recording_id"]), []).append(r)
            for rec_id, rs in by_rec.items():
                auto = [r for r in rs if r["source"] == "auto"]
                if not auto:
                    continue
                taken = {
                    r["speaker_id"]
                    for r in rs
                    if r["source"] == "manual" and r["speaker_id"]
                }
                clusters = {r["cluster"]: _unvec(r["e"]) for r in auto}
                eligible = {
                    r["cluster"]
                    for r in auto
                    if r["speech_s"] >= min_speech and r["e"] is not None
                }
                matches = assign(clusters, prints, threshold, eligible, taken)
                for r in auto:
                    m = matches[r["cluster"]]
                    if m.speaker_id != r["speaker_id"]:
                        changed += 1
                    c.execute(
                        "UPDATE recording_speakers SET speaker_id = %s, similarity = %s "
                        "WHERE recording_id = %s AND cluster = %s",
                        (m.speaker_id, m.similarity, rec_id, r["cluster"]),
                    )
        return changed

    # -- reads for the CLI and the web API

    def speakers(self) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                """
                SELECT sp.id, sp.display_name,
                       (SELECT count(*) FROM speaker_samples ss WHERE ss.speaker_id = sp.id) AS samples,
                       (SELECT count(*) FROM recording_speakers rs WHERE rs.speaker_id = sp.id) AS clusters,
                       (SELECT round(sum(speech_s)::numeric / 60, 1) FROM recording_speakers rs
                         WHERE rs.speaker_id = sp.id) AS minutes
                  FROM speakers sp ORDER BY sp.id
                """
            ).fetchall()

    def unknown(
        self, limit: int, min_speech: float, camera: str | None = None
    ) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                """
                SELECT rs.recording_id, rs.cluster, rs.speech_s, rs.similarity, r.camera, r.started_at,
                       (SELECT string_agg(s.text, ' / ' ORDER BY s.idx)
                          FROM (SELECT text, idx FROM segments
                                 WHERE recording_id = rs.recording_id AND cluster = rs.cluster
                                 ORDER BY idx LIMIT 3) s) AS sample
                  FROM recording_speakers rs JOIN recordings r ON r.id = rs.recording_id
                 WHERE rs.speaker_id IS NULL AND rs.embedding IS NOT NULL AND rs.speech_s >= %s
                   AND (%s::text IS NULL OR r.camera = %s)
                 ORDER BY r.started_at DESC LIMIT %s
                """,
                (min_speech, camera, camera, limit),
            ).fetchall()

    def show(self, rec_id: str) -> tuple[dict | None, list[dict]]:
        with self.conn() as c:
            rec = c.execute(
                "SELECT * FROM recordings WHERE id = %s", (rec_id,)
            ).fetchone()
            lines = c.execute(
                "SELECT started_at, speaker, cluster, similarity, text FROM transcript "
                "WHERE recording_id = %s ORDER BY started_at",
                (rec_id,),
            ).fetchall()
        return rec, lines

    def recent(self, limit: int, camera: str | None = None) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                "SELECT started_at, camera, speaker, text FROM transcript "
                "WHERE (%s::text IS NULL OR camera = %s) ORDER BY started_at DESC LIMIT %s",
                (camera, camera, limit),
            ).fetchall()

    def prunable_audio(self, days: int) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                "SELECT id, audio_path FROM recordings WHERE audio_path IS NOT NULL "
                "AND status IN ('done', 'failed') AND started_at < now() - make_interval(days => %s) "
                "ORDER BY started_at LIMIT 500",
                (days,),
            ).fetchall()

    # -- web API

    def days(self, tz: str, limit: int) -> list[dict]:
        """Days with clips, newest first, in the local time zone."""
        with self.conn() as c:
            return c.execute(
                """
                SELECT (r.started_at AT TIME ZONE %s)::date AS day,
                       count(*) AS recordings,
                       coalesce(sum(r.duration_s), 0) AS audio_s,
                       count(*) FILTER (WHERE r.status = 'pending' OR r.status = 'processing') AS pending,
                       coalesce(sum((SELECT count(*) FROM segments s WHERE s.recording_id = r.id)), 0) AS lines
                  FROM recordings r
                 GROUP BY 1 ORDER BY 1 DESC LIMIT %s
                """,
                (tz, limit),
            ).fetchall()

    def recordings_between(self, start, end) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                "SELECT id, camera, started_at, ended_at, duration_s, status, error, "
                "audio_path IS NOT NULL AS has_audio FROM recordings "
                "WHERE started_at >= %s AND started_at < %s ORDER BY started_at",
                (start, end),
            ).fetchall()

    def recording(self, rec_id: str) -> dict | None:
        with self.conn() as c:
            return c.execute(
                "SELECT id, camera, started_at, ended_at, duration_s, status, error, audio_path, "
                "audio_path IS NOT NULL AS has_audio FROM recordings WHERE id = %s",
                (rec_id,),
            ).fetchone()

    def clusters_for(self, rec_ids: list) -> list[dict]:
        if not rec_ids:
            return []
        with self.conn() as c:
            return c.execute(
                "SELECT rs.recording_id, rs.cluster, rs.speech_s, rs.speaker_id, sp.display_name, "
                "rs.similarity, rs.source, rs.embedding IS NOT NULL AS has_embedding "
                "FROM recording_speakers rs LEFT JOIN speakers sp ON sp.id = rs.speaker_id "
                "WHERE rs.recording_id = ANY(%s) ORDER BY rs.recording_id, rs.cluster",
                (rec_ids,),
            ).fetchall()

    def lines_for(self, rec_ids: list) -> list[dict]:
        if not rec_ids:
            return []
        with self.conn() as c:
            return c.execute(
                "SELECT recording_id, idx, start_s, end_s, started_at, cluster, text FROM segments "
                "WHERE recording_id = ANY(%s) ORDER BY recording_id, idx",
                (rec_ids,),
            ).fetchall()

    def cluster_turns(self, rec_id: str, cluster: str) -> list[tuple[float, float]]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT start_s, end_s FROM segments WHERE recording_id = %s AND cluster = %s ORDER BY idx",
                (rec_id, cluster),
            ).fetchall()
        return [(float(r["start_s"]), float(r["end_s"])) for r in rows]

    def search(self, q: str, limit: int) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                """
                SELECT t.started_at, t.camera, t.speaker, sp.display_name, t.text, t.recording_id, t.cluster
                  FROM transcript t LEFT JOIN speakers sp ON sp.id = t.speaker
                 WHERE to_tsvector('english', t.text) @@ websearch_to_tsquery('english', %s)
                 ORDER BY t.started_at DESC LIMIT %s
                """,
                (q, limit),
            ).fetchall()

    def create_speaker(self, speaker_id: str, display_name: str | None) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO speakers (id, display_name) VALUES (%s, %s)",
                (speaker_id, display_name),
            )

    def next_speaker_id(self, prefix: str = "person") -> str:
        """The next free neutral key: person1, person2, ..."""
        with self.conn() as c:
            rows = c.execute(
                "SELECT id FROM speakers WHERE id ~ %s", (f"^{prefix}[0-9]+$",)
            ).fetchall()
        used = {int(r["id"][len(prefix) :]) for r in rows}
        n = 1
        while n in used:
            n += 1
        return f"{prefix}{n}"

    def set_display_name(self, speaker_id: str, display_name: str | None) -> int:
        with self.conn() as c:
            return c.execute(
                "UPDATE speakers SET display_name = %s WHERE id = %s",
                (display_name, speaker_id),
            ).rowcount

    def speaker_exists(self, speaker_id: str) -> bool:
        with self.conn() as c:
            return (
                c.execute(
                    "SELECT 1 FROM speakers WHERE id = %s", (speaker_id,)
                ).fetchone()
                is not None
            )

    # -- summaries

    def day_transcript(self, start, end) -> list[dict]:
        """Every line of the day's clips, with speaker names, in time order."""
        with self.conn() as c:
            return c.execute(
                """
                SELECT r.id AS recording_id, r.camera, r.started_at AS clip_started_at, r.duration_s,
                       s.started_at, s.cluster, s.text, rs.speaker_id, sp.display_name
                  FROM recordings r
                  JOIN segments s ON s.recording_id = r.id
                  LEFT JOIN recording_speakers rs ON rs.recording_id = s.recording_id AND rs.cluster = s.cluster
                  LEFT JOIN speakers sp ON sp.id = rs.speaker_id
                 WHERE r.started_at >= %s AND r.started_at < %s
                 ORDER BY r.started_at, s.idx
                """,
                (start, end),
            ).fetchall()

    def save_summary(self, day, model: str, prompt_version: int, input_lines: int, truncated: bool,
                     input_tokens, output_tokens, content: str) -> dict:  # fmt: skip
        with self.conn() as c:
            return c.execute(
                "INSERT INTO summaries (day, model, prompt_version, input_lines, truncated, input_tokens, "
                "output_tokens, content) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING day, created_at, model, input_lines, truncated, content",
                (
                    day,
                    model,
                    prompt_version,
                    input_lines,
                    truncated,
                    input_tokens,
                    output_tokens,
                    content,
                ),
            ).fetchone()

    def latest_summary(self, day) -> dict | None:
        with self.conn() as c:
            return c.execute(
                "SELECT day, created_at, model, input_lines, truncated, content FROM summaries "
                "WHERE day = %s ORDER BY created_at DESC LIMIT 1",
                (day,),
            ).fetchone()

    def clear_audio(self, rec_id: str) -> None:
        with self.conn() as c:
            c.execute(
                "UPDATE recordings SET audio_path = NULL WHERE id = %s", (rec_id,)
            )
