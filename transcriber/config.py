"""Environment contract. Every setting is an env var; see README.md."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class ConfigError(ValueError):
    pass


def _int(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from e


def _float(env: dict[str, str], key: str, default: float) -> float:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from e


def parse_cameras(raw: str) -> dict[str, str]:
    """`cam_a=stream_a,cam_b=stream_b` -> {"cam_a": "stream_a", ...}.

    The key is the Frigate camera name (the MQTT topic segment), the value
    the go2rtc stream that carries that camera's audio. A bare `cam` means
    the stream has the same name.
    """
    cameras: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, stream = item.partition("=")
        name, stream = name.strip(), (stream.strip() or name.strip())
        if not name or "/" in name or "/" in stream:
            raise ConfigError(f"CAMERAS: bad entry {item!r}")
        if name in cameras:
            raise ConfigError(f"CAMERAS: {name!r} listed twice")
        cameras[name] = stream
    return cameras


@dataclass(frozen=True)
class Config:
    database_url: str
    cameras: dict[str, str] = field(default_factory=dict)

    mqtt_host: str = "mosquitto.home-automation.svc.cluster.local"
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_topic_prefix: str = "frigate"

    # go2rtc's RTSP restream inside the Frigate pod.
    rtsp_base_url: str = "rtsp://frigate-app.production.svc.cluster.local:8554"

    audio_dir: str = "/audio"
    buffer_dir: str = "/buffer"
    models_dir: str = "/models"

    # 0 keeps clips forever; otherwise clips older than this are deleted once
    # transcribed. Transcripts are never deleted.
    audio_retention_days: int = 90

    segment_seconds: int = 10
    buffer_seconds: int = 120
    pre_roll_seconds: float = 5.0
    post_roll_seconds: float = 2.0
    max_clip_seconds: float = 600.0
    audio_bitrate: str = "24k"

    whisper_model: str = "small.en"
    whisper_compute_type: str = "int8"
    whisper_batch_size: int = 8
    language: str = "en"
    threads: int = 4

    diarization_model: str = "pyannote/speaker-diarization-community-1"
    hf_token: str = ""
    max_speakers: int = 6

    # Cosine similarity a speaker cluster needs to an enrolled voiceprint to
    # be labeled with it, and the speech a cluster needs before it is matched
    # at all (short clusters give noisy embeddings).
    speaker_match_threshold: float = 0.5
    min_speaker_seconds: float = 2.0

    http_port: int = 8080

    # web: the API for the frontend, its port, the local time zone that
    # defines a "day", and where per-speaker audio cuts are cached.
    web_port: int = 8081

    # Daily summaries through LiteLLM (OpenAI-compatible). Without an API
    # key the summary endpoint answers 503.
    litellm_url: str = "http://litellm.ai.svc.cluster.local:4000"
    litellm_api_key: str = ""
    summary_model: str = "claude-sonnet"
    summary_max_chars: int = 400_000
    summary_timeout_s: float = 150.0
    timezone: str = "UTC"
    cache_dir: str = "/tmp/clip-cache"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Config":
        env = dict(os.environ if env is None else env)
        db = env.get("DATABASE_URL", "").strip()
        if not db:
            raise ConfigError("DATABASE_URL is required")
        threshold = _float(env, "SPEAKER_MATCH_THRESHOLD", 0.5)
        if not -1.0 <= threshold <= 1.0:
            raise ConfigError("SPEAKER_MATCH_THRESHOLD must be between -1 and 1")
        cfg = cls(
            database_url=db,
            cameras=parse_cameras(env.get("CAMERAS", "")),
            mqtt_host=env.get("MQTT_HOST", cls.mqtt_host),
            mqtt_port=_int(env, "MQTT_PORT", cls.mqtt_port),
            mqtt_username=env.get("MQTT_USERNAME", ""),
            mqtt_password=env.get("MQTT_PASSWORD", ""),
            mqtt_topic_prefix=env.get("MQTT_TOPIC_PREFIX", cls.mqtt_topic_prefix).strip(
                "/"
            ),
            rtsp_base_url=env.get("RTSP_BASE_URL", cls.rtsp_base_url).rstrip("/"),
            audio_dir=env.get("AUDIO_DIR", cls.audio_dir),
            buffer_dir=env.get("BUFFER_DIR", cls.buffer_dir),
            models_dir=env.get("MODELS_DIR", cls.models_dir),
            audio_retention_days=_int(
                env, "AUDIO_RETENTION_DAYS", cls.audio_retention_days
            ),
            segment_seconds=_int(env, "SEGMENT_SECONDS", cls.segment_seconds),
            buffer_seconds=_int(env, "BUFFER_SECONDS", cls.buffer_seconds),
            pre_roll_seconds=_float(env, "PRE_ROLL_SECONDS", cls.pre_roll_seconds),
            post_roll_seconds=_float(env, "POST_ROLL_SECONDS", cls.post_roll_seconds),
            max_clip_seconds=_float(env, "MAX_CLIP_SECONDS", cls.max_clip_seconds),
            audio_bitrate=env.get("AUDIO_BITRATE", cls.audio_bitrate),
            whisper_model=env.get("WHISPER_MODEL", cls.whisper_model),
            whisper_compute_type=env.get(
                "WHISPER_COMPUTE_TYPE", cls.whisper_compute_type
            ),
            whisper_batch_size=_int(env, "WHISPER_BATCH_SIZE", cls.whisper_batch_size),
            language=env.get("LANGUAGE", cls.language),
            threads=_int(env, "THREADS", cls.threads),
            diarization_model=env.get("DIARIZATION_MODEL", cls.diarization_model),
            hf_token=env.get("HF_TOKEN", ""),
            max_speakers=_int(env, "MAX_SPEAKERS", cls.max_speakers),
            speaker_match_threshold=threshold,
            min_speaker_seconds=_float(
                env, "MIN_SPEAKER_SECONDS", cls.min_speaker_seconds
            ),
            http_port=_int(env, "HTTP_PORT", cls.http_port),
            web_port=_int(env, "WEB_PORT", cls.web_port),
            litellm_url=env.get("LITELLM_URL", cls.litellm_url).rstrip("/"),
            litellm_api_key=env.get("LITELLM_API_KEY", ""),
            summary_model=env.get("SUMMARY_MODEL", cls.summary_model),
            summary_max_chars=_int(env, "SUMMARY_MAX_CHARS", cls.summary_max_chars),
            summary_timeout_s=_float(env, "SUMMARY_TIMEOUT_S", cls.summary_timeout_s),
            timezone=(env.get("TIMEZONE") or env.get("TZ") or cls.timezone).strip(),
            cache_dir=env.get("CACHE_DIR", cls.cache_dir),
            log_level=env.get("LOG_LEVEL", cls.log_level).upper(),
        )
        if cfg.segment_seconds < 1:
            raise ConfigError("SEGMENT_SECONDS must be at least 1")
        if cfg.max_clip_seconds < cfg.segment_seconds:
            raise ConfigError("MAX_CLIP_SECONDS must be at least SEGMENT_SECONDS")
        if cfg.buffer_seconds < cfg.pre_roll_seconds + 2 * cfg.segment_seconds:
            raise ConfigError(
                "BUFFER_SECONDS is too small for PRE_ROLL_SECONDS and SEGMENT_SECONDS"
            )
        try:
            ZoneInfo(cfg.timezone)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ConfigError(f"TIMEZONE: unknown time zone {cfg.timezone!r}") from e
        if cfg.audio_retention_days < 0:
            raise ConfigError("AUDIO_RETENTION_DAYS must be 0 (keep) or more")
        return cfg

    def stream_url(self, camera: str) -> str:
        return f"{self.rtsp_base_url}/{self.cameras[camera]}"
