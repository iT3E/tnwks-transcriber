"""Prometheus metrics. Labels carry camera names only, never speakers or text."""

from prometheus_client import Counter, Gauge, Histogram

MQTT_CONNECTED = Gauge(
    "transcriber_mqtt_connected", "1 while subscribed to Frigate's MQTT topics"
)
CAPTURE_UP = Gauge(
    "transcriber_capture_up", "1 while the camera's audio ffmpeg is running", ["camera"]
)
CAPTURE_RESTARTS = Counter(
    "transcriber_capture_restarts_total", "Audio ffmpeg exits", ["camera"]
)
CLIPS = Counter("transcriber_clips_total", "Speech clips cut and queued", ["camera"])
CLIPS_DROPPED = Counter(
    "transcriber_clips_dropped_total",
    "Speech sessions that produced no clip",
    ["camera", "reason"],
)
QUEUE_PENDING = Gauge("transcriber_queue_pending", "Clips waiting to be transcribed")
MODELS_LOADED = Gauge(
    "transcriber_models_loaded", "1 once the ASR and diarization models are loaded"
)
PROCESSED = Counter(
    "transcriber_recordings_processed_total", "Clips transcribed", ["result"]
)
PROCESSING_SECONDS = Histogram(
    "transcriber_processing_seconds",
    "Wall time to transcribe and diarize one clip",
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200),
)
AUDIO_SECONDS = Counter(
    "transcriber_audio_seconds_total", "Seconds of audio transcribed"
)
LAST_PROCESSED = Gauge(
    "transcriber_last_processed_timestamp_seconds", "When the last clip finished"
)
AUDIO_PRUNED = Counter(
    "transcriber_audio_pruned_total", "Clip files deleted by AUDIO_RETENTION_DAYS"
)
