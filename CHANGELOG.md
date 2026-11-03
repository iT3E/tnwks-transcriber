# Changelog

Notable changes to this repository, newest first. Each PR adds a Changie
fragment under `.changes/unreleased/`; merging to `main` releases them.

## v0.1.0 - 2026-11-03

### Added

* First release: Frigate speech capture from the go2rtc restream, clips cut on the speech ON/OFF topic, WhisperX transcription and pyannote diarization on CPU, and consistent speaker labels from enrolled voiceprints in Postgres (pgvector). CLI for enrolling and reviewing speakers, Prometheus metrics, selfcheck.
