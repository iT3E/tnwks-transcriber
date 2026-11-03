"""`selfcheck`: fail fast, with a clear message, before the service starts.

Checks the env, that the directories are writable, the database (reachable,
`vector` extension present, migrations applied), the MQTT broker (login
accepted) and that HF_TOKEN is set. It never downloads a model.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading

import paho.mqtt.client as mqtt

from .config import Config, ConfigError
from .db import DB


def _mqtt_ok(cfg: Config, timeout: float = 10.0) -> str | None:
    done = threading.Event()
    result: dict[str, str | None] = {"err": "timed out"}

    def on_connect(client, userdata, flags, reason_code, properties):
        result["err"] = str(reason_code) if reason_code.is_failure else None
        done.set()

    c = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2, client_id="tnwks-transcriber-selfcheck"
    )
    if cfg.mqtt_username:
        c.username_pw_set(cfg.mqtt_username, cfg.mqtt_password)
    c.on_connect = on_connect
    try:
        c.connect(cfg.mqtt_host, cfg.mqtt_port, keepalive=10)
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    c.loop_start()
    done.wait(timeout)
    c.disconnect()
    c.loop_stop()
    return result["err"]


def main(env=None) -> int:
    problems: list[str] = []
    try:
        cfg = Config.from_env(env)
    except ConfigError as e:
        print(f"FAIL config: {e}")
        return 1
    if not cfg.cameras:
        problems.append("CAMERAS is empty")
    if not cfg.hf_token:
        problems.append("HF_TOKEN is empty (the pyannote diarization model is gated)")
    if not cfg.mqtt_username:
        problems.append("MQTT_USERNAME is empty (the broker rejects anonymous clients)")
    if shutil.which("ffmpeg") is None:
        problems.append("ffmpeg is not on PATH")
    for d in (cfg.audio_dir, cfg.buffer_dir, cfg.models_dir):
        try:
            os.makedirs(d, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d):
                pass
        except OSError as e:
            problems.append(f"{d} is not writable: {e.strerror}")
    try:
        db = DB(cfg.database_url)
        if not db.has_vector():
            problems.append(
                "database lacks the `vector` extension (add it on the cnpg Database CR)"
            )
        else:
            db.migrate()
    except Exception as e:  # psycopg errors don't include the password
        problems.append(
            f"database: {type(e).__name__}: {str(e).strip().splitlines()[0]}"
        )
    err = _mqtt_ok(cfg)
    if err:
        problems.append(f"MQTT {cfg.mqtt_host}:{cfg.mqtt_port}: {err}")
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        return 1
    print(f"ok: {len(cfg.cameras)} camera(s), database and MQTT reachable")
    return 0
