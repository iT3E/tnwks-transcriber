"""CLI. `python -m transcriber COMMAND`; the image's entrypoint is `transcriber`."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import Config, ConfigError
from .speakers import valid_speaker_id


def _db(cfg):
    from .db import DB

    return DB(cfg.database_url)


def _speaker(s: str) -> str:
    if not valid_speaker_id(s):
        raise argparse.ArgumentTypeError(
            "speaker ids are neutral keys: lowercase letter first, then letters, digits, _ or - "
            "(e.g. adult1, kid2). Never a name."
        )
    return s


def _fmt_time(t) -> str:
    return t.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="transcriber", description="Frigate speech -> diarized transcripts"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the service")
    sub.add_parser("web", help="run the JSON API for the frontend (WEB_PORT)")
    sub.add_parser("selfcheck", help="check env, dirs, database and MQTT, then exit")
    sub.add_parser("migrate", help="apply database migrations")
    sub.add_parser("speakers", help="list enrolled speakers")

    p = sub.add_parser(
        "unknown", help="recent unlabeled speakers, to pick from for enroll"
    )
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--camera")

    p = sub.add_parser("recent", help="latest transcript lines")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--camera")

    p = sub.add_parser("show", help="one recording's transcript")
    p.add_argument("recording")

    p = sub.add_parser(
        "enroll", help="label a recording's cluster as a speaker, then relabel history"
    )
    p.add_argument("recording")
    p.add_argument("cluster", help="e.g. SPEAKER_00")
    p.add_argument("speaker", type=_speaker, help="neutral key, e.g. adult1")

    p = sub.add_parser("unenroll", help="undo an enroll, then relabel history")
    p.add_argument("recording")
    p.add_argument("cluster")

    p = sub.add_parser("rename-speaker", help="rename a speaker id everywhere")
    p.add_argument("old", type=_speaker)
    p.add_argument("new", type=_speaker)

    p = sub.add_parser(
        "delete-speaker", help="delete a speaker and its voiceprint, then relabel"
    )
    p.add_argument("speaker", type=_speaker)

    sub.add_parser(
        "relabel", help="re-match every auto label against the current voiceprints"
    )

    p = sub.add_parser("reprocess", help="transcribe a recording again")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("recording", nargs="?")
    g.add_argument(
        "--failed",
        action="store_true",
        help="every failed recording that still has audio",
    )

    args = ap.parse_args(argv)

    if args.cmd == "selfcheck":
        from .selfcheck import main as selfcheck

        return selfcheck()

    try:
        cfg = Config.from_env()
    except ConfigError as e:
        print(f"config: {e}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.cmd == "run":
        from .service import run

        return run(cfg)

    if args.cmd == "web":
        from .web import run as run_web

        return run_web(cfg)

    db = _db(cfg)

    def relabel() -> None:
        n = db.relabel(cfg.speaker_match_threshold, cfg.min_speaker_seconds)
        print(f"relabeled {n} cluster(s)")

    if args.cmd == "migrate":
        print(f"schema at version {db.migrate()}")
    elif args.cmd == "speakers":
        rows = db.speakers()
        if not rows:
            print("no speakers enrolled; see `transcriber unknown`")
        for r in rows:
            print(
                f"{r['id']:<16} samples={r['samples']:<3} clusters={r['clusters']:<5} minutes={r['minutes'] or 0}"
            )
    elif args.cmd == "unknown":
        for r in db.unknown(args.limit, cfg.min_speaker_seconds, args.camera):
            sim = "" if r["similarity"] is None else f" best={r['similarity']:.2f}"
            print(
                f"{_fmt_time(r['started_at'])} {r['camera']} {r['recording_id']} {r['cluster']} "
                f"{r['speech_s']:.0f}s{sim}\n    {r['sample'] or ''}"
            )
    elif args.cmd == "recent":
        for r in reversed(db.recent(args.limit, args.camera)):
            print(
                f"{_fmt_time(r['started_at'])} {r['camera']} [{r['speaker']}] {r['text']}"
            )
    elif args.cmd == "show":
        rec, lines = db.show(args.recording)
        if rec is None:
            print("no such recording", file=sys.stderr)
            return 1
        print(
            f"{rec['camera']} {_fmt_time(rec['started_at'])} {rec['duration_s']:.0f}s status={rec['status']}"
            + (f" error={rec['error']}" if rec["error"] else "")
        )
        for r in lines:
            sim = "" if r["similarity"] is None else f" {r['similarity']:.2f}"
            print(
                f"{_fmt_time(r['started_at'])} [{r['speaker']} {r['cluster']}{sim}] {r['text']}"
            )
    elif args.cmd == "enroll":
        try:
            db.enroll(args.recording, args.cluster, args.speaker)
        except LookupError as e:
            print(str(e), file=sys.stderr)
            return 1
        print(f"enrolled {args.recording} {args.cluster} as {args.speaker}")
        relabel()
    elif args.cmd == "unenroll":
        print(f"removed {db.unenroll(args.recording, args.cluster)} sample(s)")
        relabel()
    elif args.cmd == "rename-speaker":
        db.rename_speaker(args.old, args.new)
        print(f"renamed {args.old} -> {args.new}")
    elif args.cmd == "delete-speaker":
        db.delete_speaker(args.speaker)
        print(f"deleted {args.speaker}")
        relabel()
    elif args.cmd == "relabel":
        relabel()
    elif args.cmd == "reprocess":
        n = db.reprocess(failed=True) if args.failed else db.reprocess(args.recording)
        print(f"queued {n} recording(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
