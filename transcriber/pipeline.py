"""WhisperX on CPU: transcribe, align words, diarize, assign speakers.

Models download once into MODELS_DIR (a PVC): the faster-whisper model from
Hugging Face, the wav2vec2 alignment model from download.pytorch.org, and the
pyannote diarization pipeline from Hugging Face (gated: HF_TOKEN must belong
to an account that accepted the model's conditions).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from .config import Config
from .turns import Turn, build_turns, speech_seconds

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass
class Result:
    duration_s: float
    turns: list[Turn]
    # label -> (speech seconds, embedding)
    clusters: dict[str, tuple[float, list | None]]


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        import torch
        import whisperx
        from whisperx.diarize import DiarizationPipeline

        torch.set_num_threads(cfg.threads)
        self._whisperx = whisperx
        md = cfg.models_dir
        log.info(
            "loading whisper model %s (%s)", cfg.whisper_model, cfg.whisper_compute_type
        )
        self.asr = whisperx.load_model(
            cfg.whisper_model,
            "cpu",
            compute_type=cfg.whisper_compute_type,
            language=cfg.language,
            download_root=os.path.join(md, "whisper"),
            threads=cfg.threads,
            vad_method="pyannote",
        )
        log.info("loading alignment model for %s", cfg.language)
        self.align_model, self.align_meta = whisperx.load_align_model(
            language_code=cfg.language,
            device="cpu",
            model_dir=os.path.join(md, "align"),
        )
        log.info("loading diarization pipeline %s", cfg.diarization_model)
        self.diarize = DiarizationPipeline(
            model_name=cfg.diarization_model,
            token=cfg.hf_token or None,
            device="cpu",
            cache_dir=os.path.join(md, "hf"),
        )
        self.model_id = f"{cfg.whisper_model}+{cfg.diarization_model}"

    def run(self, path: str) -> Result:
        wx = self._whisperx
        audio = wx.load_audio(path)
        duration = len(audio) / SAMPLE_RATE
        transcribed = self.asr.transcribe(
            audio, batch_size=self.cfg.whisper_batch_size, language=self.cfg.language
        )
        if not transcribed.get("segments"):
            return Result(duration, [], {})
        aligned = wx.align(
            transcribed["segments"],
            self.align_model,
            self.align_meta,
            audio,
            "cpu",
            return_char_alignments=False,
        )
        df, embeddings = self.diarize(
            audio, max_speakers=self.cfg.max_speakers, return_embeddings=True
        )
        if df is None or len(df) == 0:
            # Words but no diarized speech: one unknown speaker.
            return Result(duration, build_turns(aligned["segments"]), {})
        aligned = wx.assign_word_speakers(df, aligned)
        secs = speech_seconds(zip(df["start"], df["end"], df["speaker"], strict=True))
        embeddings = embeddings or {}
        clusters = {
            label: (secs.get(label, 0.0), embeddings.get(label)) for label in secs
        }
        return Result(duration, build_turns(aligned["segments"]), clusters)
