# Changelog

Notable changes to this repository, newest first. Each PR adds a Changie
fragment under `.changes/unreleased/`; merging to `main` releases them.

## v0.4.0 - 2026-12-30

### Changed

* Dependency updates: pydantic, psycopg and three small packages, and a pinned Dockerfile syntax image

## v0.3.12 - 2026-12-28

### Fixed

* Dependency updates: fix(python): update pygments to 2.21.1 (#29)

## v0.3.11 - 2026-12-28

### Fixed

* Dependency updates: chore(container): update image python to df5f432 (#27)

## v0.3.10 - 2026-12-21

### Fixed

* Dependency updates: fix(python): update pandas to 3.1.2 (#18)

## v0.3.9 - 2026-12-21

### Fixed

* Dependency updates: chore(container): update image python to d348349 (#24)

## v0.3.8 - 2026-12-15

### Fixed

* Dependency updates: feat(python): update grpcio to 1.86.1 (#17)

## v0.3.7 - 2026-12-14

### Fixed

* Dependency updates: fix(python): update numpy to 2.5.5 (#15)

## v0.3.6 - 2026-12-14

### Fixed

* Dependency updates: fix(python): update hf-xet to 1.8.2 (#22)

## v0.3.5 - 2026-12-07

### Fixed

* Dependency updates: chore(container): update image python to 5b5fe80 (#21)

## v0.3.4 - 2026-12-05

### Fixed

* Dependency updates: feat(python): update filelock to 4.3.3 (#13)

## v0.3.3 - 2026-11-09

### Fixed

* Dependency updates: fix(python): update fastapi to 0.162.2 (#11)

## v0.3.2 - 2026-11-09

### Fixed

* Dependency updates: fix(python): update click to 8.5.1 (#10)

## v0.3.1 - 2026-11-09

### Fixed

* Dependency updates: chore(container): update image python to 5e2bdb1 (#9)

## v0.3.0 - 2026-11-03

### Added

* Daily summaries: POST /api/days/{day}/summary sends the day's transcript (with display names) to the LLM through LiteLLM and stores the result (migration 3); the day view returns the latest. Overview, conversations, and plans and to-dos that quote their lines. Configured by LITELLM_URL, LITELLM_API_KEY and SUMMARY_MODEL; off without a key.

## v0.2.0 - 2026-11-03

### Added

* web: the JSON API for the frontend, under /api (days, clips with speakers and lines, seekable clip audio, one speaker's turns as audio, speakers with display names, enroll and unenroll, full-text search). Speakers get an editable display name (schema migration 2). bin/image-test now also runs integration tests on a throwaway pgvector Postgres.

## v0.1.0 - 2026-11-03

### Added

* First release: Frigate speech capture from the go2rtc restream, clips cut on the speech ON/OFF topic, WhisperX transcription and pyannote diarization on CPU, and consistent speaker labels from enrolled voiceprints in Postgres (pgvector). CLI for enrolling and reviewing speakers, Prometheus metrics, selfcheck.
