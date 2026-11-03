"""`run`: MQTT subscriber + capture + worker + pruner + /metrics and /healthz."""

from __future__ import annotations

import logging
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import paho.mqtt.client as mqtt
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .capture import Capture, Clip, ensure_dirs
from .config import Config
from .db import DB
from .worker import Pruner, Worker

log = logging.getLogger(__name__)

# The worker heartbeats between clips; one clip can take a while on CPU.
WORKER_STALL_SECONDS = 3 * 3600


def parse_topic(prefix: str, topic: str) -> tuple[str, str] | None:
    """`<prefix>/<camera>/audio/speech` -> ("speech", camera); `<prefix>/available` -> ("available", "")."""
    parts = topic.split("/")
    pp = prefix.split("/")
    if parts[: len(pp)] != pp:
        return None
    rest = parts[len(pp) :]
    if rest == ["available"]:
        return ("available", "")
    if len(rest) == 3 and rest[1:] == ["audio", "speech"]:
        return ("speech", rest[0])
    return None


class MQTTListener:
    def __init__(self, cfg: Config, capture: Capture):
        self.cfg = cfg
        self.capture = capture
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id="tnwks-transcriber"
        )
        if cfg.mqtt_username:
            self.client.username_pw_set(cfg.mqtt_username, cfg.mqtt_password)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=60)

    def start(self) -> None:
        self.client.connect_async(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=30)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            log.error("MQTT connect refused: %s", reason_code)
            return
        p = self.cfg.mqtt_topic_prefix
        client.subscribe([(f"{p}/+/audio/speech", 0), (f"{p}/available", 0)])
        metrics.MQTT_CONNECTED.set(1)
        log.info("MQTT connected to %s:%d", self.cfg.mqtt_host, self.cfg.mqtt_port)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        metrics.MQTT_CONNECTED.set(0)
        log.warning("MQTT disconnected: %s", reason_code)
        self.capture.interrupt("MQTT disconnected")

    def _on_message(self, client, userdata, msg):
        parsed = parse_topic(self.cfg.mqtt_topic_prefix, msg.topic)
        if parsed is None:
            return
        kind, camera = parsed
        payload = msg.payload.decode("utf-8", "replace").strip().upper()
        if kind == "available":
            if payload != "ONLINE":
                self.capture.interrupt(f"Frigate {payload.lower()}")
            return
        if payload in ("ON", "OFF"):
            self.capture.speech(camera, payload == "ON")


def _health_server(cfg: Config, healthy) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/metrics":
                body, ctype, code = generate_latest(), CONTENT_TYPE_LATEST, 200
            elif self.path == "/healthz":
                ok, why = healthy()
                body, ctype, code = (
                    (why + "\n").encode(),
                    "text/plain",
                    200 if ok else 503,
                )
            else:
                body, ctype, code = b"not found\n", "text/plain", 404
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", cfg.http_port), Handler)
    threading.Thread(target=srv.serve_forever, name="http", daemon=True).start()
    return srv


def run(cfg: Config) -> int:
    if not cfg.cameras:
        log.error("CAMERAS is empty: nothing to capture")
        return 2
    ensure_dirs(cfg)
    db = DB(cfg.database_url)
    db.migrate()
    stop = threading.Event()

    def on_clip(
        clip: Clip, rel: str, started: float, duration: float, size: int
    ) -> None:
        db.add_recording(clip.id, clip.camera, started, duration, rel, size)

    capture = Capture(cfg, on_clip, stop)
    worker = Worker(cfg, db, stop)
    pruner = Pruner(cfg, db, stop)

    def healthy() -> tuple[bool, str]:
        if not capture.alive():
            return False, "capture thread died"
        if not worker.is_alive():
            return False, "worker thread died"
        if time.monotonic() - worker.heartbeat > WORKER_STALL_SECONDS:
            return False, "worker stalled"
        return True, "ok"

    srv = _health_server(cfg, healthy)
    capture.start()
    worker.start()
    pruner.start()
    listener = MQTTListener(cfg, capture)
    listener.start()
    log.info("running: %d camera(s): %s", len(cfg.cameras), ", ".join(cfg.cameras))

    def _stop(signum, frame):
        log.info("signal %d: shutting down", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    stop.wait()
    # Cut whatever is open so a deploy doesn't drop the conversation in progress.
    listener.stop()
    capture.interrupt("shutting down")
    if not capture.drain(timeout=45):
        log.warning("shutdown: gave up waiting for the last clip(s)")
    capture.shutdown()
    srv.shutdown()
    return 0
