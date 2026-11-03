"""Integration tests: the schema, the queue and the web API on a real Postgres
with pgvector. Synthetic data only (tones and random embeddings).

Skipped unless TEST_DATABASE_URL is set; bin/image-test starts a pgvector
container and sets it.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

URL = os.environ.get("TEST_DATABASE_URL")


@unittest.skipUnless(URL, "TEST_DATABASE_URL not set (bin/image-test sets it)")
class TestDatabaseAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        from transcriber.config import Config
        from transcriber.db import DB

        cls.tmp = tempfile.mkdtemp()
        cls.cfg = Config.from_env(
            {
                "DATABASE_URL": URL,
                "AUDIO_DIR": f"{cls.tmp}/audio",
                "CACHE_DIR": f"{cls.tmp}/cache",
                "TIMEZONE": "America/Los_Angeles",
                "SPEAKER_MATCH_THRESHOLD": "0.8",
            }
        )
        cls.db = DB(URL)
        with cls.db.conn() as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute("DROP SCHEMA public CASCADE")
            c.execute("CREATE SCHEMA public")
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cls.db.migrate()
        from transcriber.web import create_app

        cls.api = TestClient(create_app(cls.cfg, cls.db))
        rng = np.random.default_rng(7)
        cls.voice_a, cls.voice_b = rng.normal(size=256), rng.normal(size=256)
        cls.rng = rng

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # -- helpers

    def _clip(self, camera: str, started: float, seconds: float = 6.0) -> str:
        """A tone clip on disk plus its queued recording; returns the id."""
        rec_id = str(uuid.uuid4())
        rel = f"{camera}/{rec_id[:8]}.ogg"
        out = Path(self.cfg.audio_dir) / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
             f"sine=frequency=440:duration={seconds}", "-ac", "1", "-ar", "16000",
             "-c:a", "libopus", "-b:a", "24k", str(out)],
            check=True,
        )  # fmt: skip
        self.db.add_recording(rec_id, camera, started, seconds, rel, out.stat().st_size)
        return rec_id

    def _process(self, rec_id: str, clusters: dict) -> None:
        from transcriber.turns import Turn

        job = self.db.claim()
        self.assertEqual(job.id, rec_id)
        turns = [
            Turn(0.0, 1.5, "SPEAKER_00", "good morning, did the package arrive"),
            Turn(2.0, 3.5, "SPEAKER_01", "yes, it is by the door"),
            Turn(4.0, 5.5, "SPEAKER_00", "great, thanks"),
        ]
        self.db.save_result(
            job,
            turns,
            clusters,
            "test-model",
            1.0,
            self.cfg.speaker_match_threshold,
            2.0,
        )

    def _near(self, v):
        return (v + self.rng.normal(scale=0.05, size=v.shape)).tolist()

    # -- the flow, in order

    def test_flow(self):
        tz = ZoneInfo(self.cfg.timezone)
        started = datetime(2026, 11, 3, 9, 30, tzinfo=tz).timestamp()
        day = "2026-11-03"

        r1 = self._clip("example_cam", started)
        self.assertEqual(self.db.pending_count(), 1)
        self._process(
            r1,
            {
                "SPEAKER_00": (3.0, self.voice_a.tolist()),
                "SPEAKER_01": (1.5, self.voice_b.tolist()),
            },
        )

        # Day list and day view.
        days = self.api.get("/api/days").json()
        self.assertEqual(days[0]["day"], day)
        self.assertEqual(
            (days[0]["recordings"], days[0]["lines"], days[0]["pending"]), (1, 3, 0)
        )
        rec = self.api.get(f"/api/days/{day}").json()["recordings"][0]
        self.assertEqual(rec["id"], r1)
        self.assertEqual(
            [c["cluster"] for c in rec["clusters"]], ["SPEAKER_00", "SPEAKER_01"]
        )
        self.assertEqual(
            [ln["cluster"] for ln in rec["lines"]],
            ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"],
        )
        self.assertTrue(all(c["speaker_id"] is None for c in rec["clusters"]))
        self.assertEqual(self.api.get("/api/days/2026-11-02").json()["recordings"], [])

        # Speakers: generated neutral ids, names cleaned, ids validated.
        a = self.api.post(
            "/api/speakers", json={"display_name": "  Example   One "}
        ).json()
        b = self.api.post("/api/speakers", json={"display_name": "Example Two"}).json()
        self.assertEqual(
            (a["id"], a["display_name"], b["id"]), ("person1", "Example One", "person2")
        )
        self.assertEqual(
            self.api.post(
                "/api/speakers", json={"display_name": "x", "id": "Bad Id"}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.api.post(
                "/api/speakers", json={"display_name": "x", "id": "person1"}
            ).status_code,
            409,
        )

        # Enroll both voices from the first clip.
        for cluster, sid in (("SPEAKER_00", "person1"), ("SPEAKER_01", "person2")):
            r = self.api.put(
                f"/api/recordings/{r1}/clusters/{cluster}/speaker",
                json={"speaker_id": sid},
            )
            self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.api.put(
                f"/api/recordings/{r1}/clusters/SPEAKER_00/speaker",
                json={"speaker_id": "nobody1"},
            ).status_code,
            404,
        )

        # A second clip: same voices, cluster labels swapped. Matched automatically.
        r2 = self._clip("example_cam", started + 600)
        self._process(
            r2,
            {
                "SPEAKER_00": (3.0, self._near(self.voice_b)),
                "SPEAKER_01": (2.5, self._near(self.voice_a)),
            },
        )
        got = {c["cluster"]: (c["speaker_id"], c["display_name"], c["source"])
               for c in self.api.get(f"/api/recordings/{r2}").json()["clusters"]}  # fmt: skip
        self.assertEqual(got["SPEAKER_00"], ("person2", "Example Two", "auto"))
        self.assertEqual(got["SPEAKER_01"], ("person1", "Example One", "auto"))

        # Speaker list counts.
        sp = {s["id"]: s for s in self.api.get("/api/speakers").json()}
        self.assertEqual((sp["person1"]["samples"], sp["person1"]["clusters"]), (1, 2))

        # Search.
        hits = self.api.get("/api/search", params={"q": "package"}).json()
        self.assertEqual({h["recording_id"] for h in hits}, {r1, r2})
        self.assertTrue(any(h["display_name"] == "Example One" for h in hits))

        # Audio: the whole clip, seekable (Range -> 206), and one speaker's turns.
        whole = self.api.get(f"/api/recordings/{r1}/audio")
        self.assertEqual(
            (whole.status_code, whole.headers["content-type"]), (200, "audio/ogg")
        )
        part = self.api.get(
            f"/api/recordings/{r1}/audio", headers={"Range": "bytes=0-99"}
        )
        self.assertEqual((part.status_code, len(part.content)), (206, 100))
        cut = self.api.get(f"/api/recordings/{r1}/clusters/SPEAKER_00/audio")
        self.assertEqual(cut.status_code, 200, cut.text)
        self.assertTrue(cut.content.startswith(b"OggS"))
        self.assertLess(len(cut.content), len(whole.content))
        self.assertEqual(
            self.api.get(f"/api/recordings/{r1}/clusters/SPEAKER_09/audio").status_code,
            404,
        )
        self.assertEqual(
            self.api.get(f"/api/recordings/{uuid.uuid4()}/audio").status_code, 404
        )
        self.assertEqual(self.api.get("/api/recordings/not-a-uuid").status_code, 404)

        # Rename, then delete: labels fall back to unknown.
        self.assertEqual(
            self.api.patch(
                "/api/speakers/person1", json={"display_name": "Renamed"}
            ).json()["display_name"],
            "Renamed",
        )
        self.assertEqual(self.api.delete("/api/speakers/person2").status_code, 200)
        got = {
            c["cluster"]: c["speaker_id"]
            for c in self.api.get(f"/api/recordings/{r2}").json()["clusters"]
        }
        self.assertEqual(got, {"SPEAKER_00": None, "SPEAKER_01": "person1"})

        # Unassign the remaining sample: nothing is labeled any more.
        self.assertEqual(
            self.api.delete(
                f"/api/recordings/{r1}/clusters/SPEAKER_00/speaker"
            ).status_code,
            200,
        )
        got = [
            c["speaker_id"]
            for r in (r1, r2)
            for c in self.api.get(f"/api/recordings/{r}").json()["clusters"]
        ]
        self.assertEqual(got, [None, None, None, None])

        # Summaries: off without a key, nothing on an empty day, then one
        # stored and shown on the day, built from the names in use.
        self.assertEqual(self.api.post(f"/api/days/{day}/summary").status_code, 503)
        # Label one voice again so the names in use reach the model.
        self.api.put(
            f"/api/recordings/{r1}/clusters/SPEAKER_00/speaker",
            json={"speaker_id": "person1"},
        )
        from fake_llm import FakeLLM
        from fastapi.testclient import TestClient

        from transcriber.web import create_app

        llm = FakeLLM(reply="Overview\nA delivery at the door.")
        try:
            cfg = self.cfg.__class__(
                **{
                    **self.cfg.__dict__,
                    "litellm_url": llm.url,
                    "litellm_api_key": "sk-test",
                }
            )
            api = TestClient(create_app(cfg, self.db))
            self.assertTrue(api.get(f"/api/days/{day}").json()["summaries_enabled"])
            self.assertEqual(api.post("/api/days/2026-11-01/summary").status_code, 409)
            r = api.post(f"/api/days/{day}/summary")
            self.assertEqual(r.status_code, 201, r.text)
            self.assertEqual(
                (r.json()["content"], r.json()["input_lines"]),
                ("Overview\nA delivery at the door.", 6),
            )
            sent = llm.requests[-1]["body"]["messages"][1]["content"]
            self.assertIn("Renamed", sent)  # display names go out
            self.assertIn("Unknown", sent)  # unlabeled voices stay unknown
            self.assertIn("did the package arrive", sent)
            got = api.get(f"/api/days/{day}").json()["summary"]
            self.assertEqual(got["content"], "Overview\nA delivery at the door.")
            llm.status = 500
            self.assertEqual(api.post(f"/api/days/{day}/summary").status_code, 502)
            self.assertEqual(
                api.get(f"/api/days/{day}").json()["summary"]["content"], got["content"]
            )
        finally:
            llm.close()

        # Retention: the clip file goes, the transcript stays.
        with self.db.conn() as c:
            c.execute(
                "UPDATE recordings SET started_at = started_at - interval '100 days' WHERE id = %s",
                (r1,),
            )
        import threading

        from transcriber.worker import Pruner

        self.assertEqual(Pruner(self.cfg, self.db, threading.Event()).prune_once(), 1)
        rec = self.api.get(f"/api/recordings/{r1}").json()
        self.assertEqual((rec["has_audio"], len(rec["lines"])), (False, 3))
        self.assertEqual(self.api.get(f"/api/recordings/{r1}/audio").status_code, 404)


if __name__ == "__main__":
    unittest.main()
