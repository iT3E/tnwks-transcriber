# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183

# Base image pinned by tag and digest (Debian 13 "trixie", Python 3.12;
# whisperx 3.8 needs <3.14).
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

FROM ${PYTHON_IMAGE}

ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="tnwks-transcriber" \
      org.opencontainers.image.description="Frigate speech to diarized transcripts (WhisperX on CPU) in Postgres" \
      org.opencontainers.image.source="https://github.com/iT3E/tnwks-transcriber" \
      org.opencontainers.image.url="https://github.com/iT3E/tnwks-transcriber" \
      org.opencontainers.image.vendor="tnwks" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

# ffmpeg: audio capture, clip cutting and WhisperX's decoder; its shared libs
# are also what torchcodec (pulled in by pyannote) loads.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 1000 app \
 && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin app \
 && mkdir -p /audio /buffer /models \
 && chown 1000:1000 /audio /buffer /models

# CPU-only torch first, at the versions whisperx pins, so the resolver below
# keeps them instead of pulling the multi-GB CUDA builds from PyPI.
RUN --mount=type=bind,source=constraints.txt,target=/tmp/constraints.txt \
    pip install --no-cache-dir --root-user-action=ignore \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.8.0+cpu torchaudio==2.8.0+cpu torchvision==0.23.0+cpu

RUN --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    --mount=type=bind,source=constraints.txt,target=/tmp/constraints.txt \
    pip install --no-cache-dir --root-user-action=ignore \
      -r /tmp/requirements.txt -c /tmp/constraints.txt \
 # triton (~1 GB) is a GPU kernel compiler that whisperx lists for every
 # Linux x86_64 install. Nothing on the CPU path imports it.
 && pip uninstall -y --root-user-action=ignore triton

# Code only, owned by root and read-only for the app user.
COPY transcriber/*.py /app/transcriber/

# Model caches live on the /models PVC; nothing is downloaded at build time
# (the pyannote model is gated and must not be baked into a public image).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/tmp \
    HF_HOME=/models/hf \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/tmp/cache \
    MPLCONFIGDIR=/tmp/cache/matplotlib \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYANNOTE_METRICS_ENABLED=0

WORKDIR /app
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["python3", "-m", "transcriber"]
CMD ["--help"]
