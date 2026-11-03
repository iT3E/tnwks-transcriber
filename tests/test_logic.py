"""Unit tests for the pure logic. No network, no models, synthetic data only."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from transcriber.capture import (
    Clip,
    SpeechSessions,
    clip_relpath,
    covered,
    list_segments,
    prunable,
    select_segments,
)
from transcriber.config import Config, ConfigError, parse_cameras
from transcriber.service import parse_topic
from transcriber.speakers import assign, valid_speaker_id, voiceprints
from transcriber.turns import build_turns, speech_seconds
from transcriber.web import (
    clean_display_name,
    day_bounds,
    merge_intervals,
    select_filter,
)

BASE_ENV = {"DATABASE_URL": "postgresql://u@h/db"}


class TestConfig(unittest.TestCase):
    def test_cameras(self):
        self.assertEqual(parse_cameras("a=a_hq, b ,"), {"a": "a_hq", "b": "b"})
        with self.assertRaises(ConfigError):
            parse_cameras("a=x,a=y")
        with self.assertRaises(ConfigError):
            parse_cameras("a/b=x")

    def test_requires_database(self):
        with self.assertRaises(ConfigError):
            Config.from_env({})

    def test_defaults_and_overrides(self):
        cfg = Config.from_env(
            {
                **BASE_ENV,
                "CAMERAS": "cam=cam_lq",
                "THREADS": "6",
                "MQTT_TOPIC_PREFIX": "/frigate/",
            }
        )
        self.assertEqual(cfg.threads, 6)
        self.assertEqual(cfg.mqtt_topic_prefix, "frigate")
        self.assertEqual(
            cfg.stream_url("cam"),
            "rtsp://frigate-app.production.svc.cluster.local:8554/cam_lq",
        )
        self.assertEqual(cfg.audio_retention_days, 90)

    def test_rejects_bad_numbers(self):
        for k, v in [
            ("THREADS", "x"),
            ("SPEAKER_MATCH_THRESHOLD", "2"),
            ("AUDIO_RETENTION_DAYS", "-1"),
            ("BUFFER_SECONDS", "10"),
        ]:
            with self.subTest(k=k), self.assertRaises(ConfigError):
                Config.from_env({**BASE_ENV, k: v})


class TestSessions(unittest.TestCase):
    def setUp(self):
        self.s = SpeechSessions(pre_roll=5, post_roll=2, max_clip=600)

    def test_on_off(self):
        self.assertEqual(self.s.on_speech("cam", True, 100), [])
        # A repeated ON doesn't move the start.
        self.s.on_speech("cam", True, 110)
        [clip] = self.s.on_speech("cam", False, 130)
        self.assertEqual((clip.camera, clip.start, clip.end), ("cam", 95, 132))

    def test_off_without_on(self):
        self.assertEqual(self.s.on_speech("cam", False, 100), [])

    def test_split_long_session(self):
        self.s.on_speech("cam", True, 0)
        self.assertEqual(self.s.tick(500), [])
        [first] = self.s.tick(700)
        self.assertEqual((first.start, first.end), (-5, 700))
        [last] = self.s.on_speech("cam", False, 800)
        self.assertEqual((last.start, last.end), (700, 802))

    def test_close_all(self):
        self.s.on_speech("a", True, 10)
        self.s.on_speech("b", True, 20)
        clips = sorted(self.s.close_all(30), key=lambda c: c.camera)
        self.assertEqual([(c.camera, c.end) for c in clips], [("a", 30), ("b", 30)])
        self.assertIsNone(self.s.open_since("a"))

    def test_independent_cameras(self):
        self.s.on_speech("a", True, 10)
        self.assertEqual(self.s.on_speech("b", False, 20), [])
        self.assertEqual(self.s.open_since("a"), 5)


class TestBuffer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # 100, 110, 120, then a restart gap, 135
        for t in (100, 110, 120, 135):
            (self.dir / f"{t}.ogg").write_bytes(b"x")
        (self.dir / "junk.txt").write_text("")
        (self.dir / "notanumber.ogg").write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_list(self):
        segs = list_segments(self.dir, 10)
        self.assertEqual(
            [(s.start, s.end) for s in segs],
            [(100, 110), (110, 120), (120, 130), (135, 145)],
        )
        self.assertEqual(list_segments(self.dir / "missing", 10), [])

    def test_select_and_cover(self):
        segs = list_segments(self.dir, 10)
        self.assertEqual(
            [s.start for s in select_segments(segs, 105, 121)], [100, 110, 120]
        )
        self.assertEqual([s.start for s in select_segments(segs, 130, 134)], [])
        self.assertTrue(covered(segs, 135))
        self.assertFalse(covered(segs, 136))

    def test_prune(self):
        segs = list_segments(self.dir, 10)
        self.assertEqual(
            [s.start for s in prunable(segs, now=200, keep_seconds=70, pin=None)],
            [100, 110],
        )  # 120-130 ends at the cutoff: kept
        # A pin keeps everything from its start onward.
        self.assertEqual(
            [s.start for s in prunable(segs, now=200, keep_seconds=70, pin=115)], [100]
        )
        # Never the newest segment, however old.
        self.assertNotIn(
            135, [s.start for s in prunable(segs, now=10_000, keep_seconds=1, pin=None)]
        )

    def test_relpath(self):
        c = Clip("cam", 0, 10, id="abcdef12-0000")
        self.assertEqual(
            clip_relpath(c, 86400 * 365), "cam/1971/01/01/19710101T000000Z-abcdef12.ogg"
        )


class TestSpeakers(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.a, self.b, self.c = (rng.normal(size=16) for _ in range(3))
        self.prints = voiceprints({"adult1": [self.a, self.a + 0.05], "kid1": [self.b]})

    def test_ids(self):
        for ok in ("adult1", "kid_2", "guest-a"):
            self.assertTrue(valid_speaker_id(ok))
        for bad in ("Adult1", "1kid", "", "a" * 40, "x y", "a/b"):
            self.assertFalse(valid_speaker_id(bad))

    def test_match(self):
        m = assign({"S0": self.b + 0.01, "S1": self.a, "S2": self.c}, self.prints, 0.8)
        self.assertEqual(m["S0"].speaker_id, "kid1")
        self.assertEqual(m["S1"].speaker_id, "adult1")
        self.assertIsNone(m["S2"].speaker_id)
        self.assertIsNotNone(m["S2"].similarity)  # best similarity kept for tuning

    def test_one_to_one(self):
        m = assign({"S0": self.a, "S1": self.a + 0.02}, self.prints, 0.5)
        self.assertEqual(
            sorted(x.speaker_id or "-" for x in m.values()), ["-", "adult1"]
        )

    def test_eligible_taken_and_none(self):
        m = assign({"S0": self.a, "S1": None}, self.prints, 0.5, eligible=set())
        self.assertIsNone(m["S0"].speaker_id)
        self.assertEqual(m["S1"].speaker_id, None)
        m = assign({"S0": self.a}, self.prints, 0.5, taken={"adult1"})
        self.assertIsNone(m["S0"].speaker_id)

    def test_bad_embeddings_ignored(self):
        prints = voiceprints({"x": [np.zeros(16)], "y": [self.a]})
        self.assertEqual(list(prints), ["y"])
        m = assign({"S0": np.zeros(16), "S1": self.a[:8]}, prints, 0.0)
        self.assertIsNone(m["S0"].speaker_id)
        self.assertIsNone(m["S1"].speaker_id)  # dimension mismatch


class TestTurns(unittest.TestCase):
    def test_split_on_speaker_change(self):
        segs = [
            {
                "start": 0.0,
                "end": 4.0,
                "text": "hi there how are you",
                "words": [
                    {"word": "hi", "start": 0.0, "end": 0.3, "speaker": "S0"},
                    {"word": "there", "start": 0.4, "end": 0.8, "speaker": "S0"},
                    {"word": "how", "start": 2.0, "end": 2.2, "speaker": "S1"},
                    {"word": "are"},  # unaligned: stays with the current turn
                    {"word": "you", "start": 2.6, "end": 3.0, "speaker": "S1"},
                ],
            },
            {"start": 5.0, "end": 6.0, "text": " fine ", "speaker": "S0"},
        ]
        turns = build_turns(segs)
        self.assertEqual(
            [(t.cluster, t.text, t.start, t.end) for t in turns],
            [
                ("S0", "hi there", 0.0, 0.8),
                ("S1", "how are you", 2.0, 3.0),
                ("S0", "fine", 5.0, 6.0),
            ],
        )

    def test_no_speakers(self):
        turns = build_turns([{"start": 1, "end": 2, "words": [{"word": "x"}]}])
        self.assertEqual(
            [(t.cluster, t.text, t.start, t.end) for t in turns],
            [(None, "x", 1.0, 2.0)],
        )

    def test_speech_seconds(self):
        self.assertEqual(
            speech_seconds([(0, 1.5, "a"), (2, 3, "a"), (1, 2, "b")]),
            {"a": 2.5, "b": 1.0},
        )


class TestTopics(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(
            parse_topic("frigate", "frigate/cam/audio/speech"), ("speech", "cam")
        )
        self.assertEqual(parse_topic("frigate", "frigate/available"), ("available", ""))
        self.assertEqual(parse_topic("a/b", "a/b/cam/audio/speech"), ("speech", "cam"))
        for t in (
            "frigate/cam/audio/bark",
            "other/cam/audio/speech",
            "frigate/cam/audio/speech/x",
        ):
            self.assertIsNone(parse_topic("frigate", t))


class TestWebHelpers(unittest.TestCase):
    def test_day_bounds_dst(self):
        from datetime import date, timezone
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/Los_Angeles")

        def hours(day):
            # Compare in UTC: Python subtracts same-tzinfo datetimes as wall time.
            start, end = day_bounds(day, tz)
            return (
                end.astimezone(timezone.utc) - start.astimezone(timezone.utc)
            ).total_seconds() / 3600

        # The day the clocks go back is 25 hours long; the next one is 24.
        self.assertEqual(hours(date(2026, 11, 1)), 25)
        self.assertEqual(hours(date(2026, 11, 3)), 24)
        self.assertEqual(
            day_bounds(date(2026, 11, 3), tz)[0].utcoffset().total_seconds(), -8 * 3600
        )

    def test_merge_intervals(self):
        self.assertEqual(
            merge_intervals([(5, 6), (0, 1), (1.1, 2), (2.5, 2.4)]),
            [(0, 2), (2.4, 2.5), (5, 6)],
        )
        self.assertEqual(merge_intervals([]), [])

    def test_select_filter(self):
        f = select_filter([(0.1, 1.0), (3.0, 4.5)])
        self.assertEqual(
            f, "aselect='between(t,0.000,1.150)+between(t,2.850,4.650)',asetpts=N/SR/TB"
        )

    def test_clean_display_name(self):
        self.assertEqual(clean_display_name("  A   B "), "A B")
        self.assertIsNone(clean_display_name("   "))
        self.assertIsNone(clean_display_name(None))

    def test_timezone_config(self):
        cfg = Config.from_env({**BASE_ENV, "TZ": "America/Los_Angeles"})
        self.assertEqual(cfg.timezone, "America/Los_Angeles")
        self.assertEqual(
            Config.from_env(
                {**BASE_ENV, "TIMEZONE": "UTC", "TZ": "Asia/Tokyo"}
            ).timezone,
            "UTC",
        )
        with self.assertRaises(ConfigError):
            Config.from_env({**BASE_ENV, "TIMEZONE": "Mars/Base"})


class TestSummary(unittest.TestCase):
    def setUp(self):
        from zoneinfo import ZoneInfo

        self.tz = ZoneInfo("America/Los_Angeles")

    def test_labels(self):
        from transcriber.summary import camera_label, speaker_label

        self.assertEqual(camera_label("frigate_example_door"), "example door")
        self.assertEqual(
            speaker_label("Example One", "person1", "SPEAKER_00", "8:15 AM"),
            "Example One",
        )
        self.assertEqual(
            speaker_label(None, "person1", "SPEAKER_00", "8:15 AM"), "person1"
        )
        self.assertEqual(
            speaker_label(None, None, "SPEAKER_01", "8:15 AM"),
            "Unknown B (8:15 AM clip)",
        )

    def test_build_transcript(self):
        from datetime import date, datetime

        from transcriber.summary import ClipLines, build_transcript

        t0 = datetime(2026, 11, 3, 8, 15, tzinfo=self.tz)
        clips = [
            ClipLines(
                t0,
                "frigate_example_door",
                26.4,
                [
                    (t0, "Example One", "did the package come"),
                    (t0, "Unknown B (8:15 AM clip)", "yes, by the door"),
                ],
            ),
            ClipLines(t0, "frigate_example_south", 5, []),
        ]
        text, n, cut = build_transcript(date(2026, 11, 3), clips, self.tz, 10_000)
        self.assertEqual((n, cut), (2, False))
        self.assertIn("Transcript for Tuesday, November 3, 2026", text)
        self.assertIn("[8:15 AM, example door, 26s]", text)
        self.assertIn("8:15 AM Example One: did the package come", text)
        self.assertNotIn("example south", text)  # no lines, no block
        text, n, cut = build_transcript(date(2026, 11, 3), clips, self.tz, 60)
        self.assertEqual((n, cut), (0, True))
        self.assertIn("cut off", text)

    def test_complete(self):
        from fake_llm import FakeLLM

        from transcriber.summary import SummaryError, complete

        llm = FakeLLM()
        try:
            out = complete(llm.url, "sk-test", "claude-sonnet", "hello", 10)
            self.assertEqual(
                out,
                {
                    "content": "Overview\nA quiet day.",
                    "model": "claude-sonnet",
                    "input_tokens": 120,
                    "output_tokens": 30,
                },
            )
            req = llm.requests[0]
            self.assertEqual(
                (req["path"], req["auth"]), ("/v1/chat/completions", "Bearer sk-test")
            )
            self.assertEqual(req["body"]["model"], "claude-sonnet")
            self.assertEqual(
                [m["role"] for m in req["body"]["messages"]], ["system", "user"]
            )
            llm.status = 401
            with self.assertRaisesRegex(SummaryError, "401: model not allowed"):
                complete(llm.url, "sk-test", "claude-sonnet", "hello", 10)
            llm.status, llm.reply = 200, None
            with self.assertRaisesRegex(SummaryError, "no summary"):
                complete(llm.url, "sk-test", "claude-sonnet", "hello", 10)
        finally:
            llm.close()
        with self.assertRaisesRegex(SummaryError, "unreachable"):
            complete("http://127.0.0.1:9", "k", "m", "x", 2)


if __name__ == "__main__":
    unittest.main()
