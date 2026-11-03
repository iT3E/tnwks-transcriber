# tnwks-transcriber

Turns speech that Frigate hears on the cameras into diarized transcripts in
Postgres, fully local, on CPU.

1. **Capture.** One ffmpeg per camera reads only the audio from Frigate's
   go2rtc restream and keeps a rolling buffer of 10 s Opus segments on a
   RAM-backed volume (`BUFFER_DIR`).
2. **Cut.** Frigate publishes `frigate/<camera>/audio/speech` `ON`/`OFF`. ON
   opens a clip (with `PRE_ROLL_SECONDS` before it), OFF closes it (plus
   `POST_ROLL_SECONDS`). A session longer than `MAX_CLIP_SECONDS` is split.
   The clip is written to `AUDIO_DIR/<camera>/<yyyy>/<mm>/<dd>/` as 16 kHz
   mono Opus and queued as a `pending` row in `recordings`.
3. **Transcribe.** One clip at a time: WhisperX (faster-whisper, wav2vec2
   word alignment), pyannote diarization with per-speaker embeddings, words
   assigned to speakers, rebuilt into speaker turns (`segments`).
4. **Identify.** Each diarized cluster's embedding is compared with the
   enrolled voiceprints (`speaker_samples`). The best match above
   `SPEAKER_MATCH_THRESHOLD` labels the cluster; otherwise it stays unknown
   until you enroll it.

Clip audio is deleted after `AUDIO_RETENTION_DAYS` (0 keeps it). Transcripts
and embeddings are kept.

The image holds code only. Models, audio and transcripts are on volumes or in
the database, and the pyannote model is gated, so it is never baked in.

## Workflow

This repo follows the app-repo standard in
[iT3E/app-repo-template](https://github.com/iT3E/app-repo-template), with
CI from [iT3E/github-workflows](https://github.com/iT3E/github-workflows);
`AGENTS.md` has the short version.

- Changes go through PRs, never straight to `main`. Merge only when every
  check is green (`gh-merge-safe.sh <pr> iT3E/tnwks-transcriber`).
- `task precommit:init` installs the hooks: betterleaks, the privacy
  denylist (staged files, git identity, commit message) and ruff format.
- Each PR adds a Changie fragment (`changie new`) or carries the
  `skip-changelog` label. Merging fragments cuts a release (`vX.Y.Z` tag,
  GitHub Release, image `:X.Y.Z`).
- Renovate keeps dependencies current. Patch, digest and non-0.x minor
  updates merge themselves once CI is green; majors wait for review on the
  Renovate Dashboard issue. Template releases arrive as their own
  `renovate/template` PRs.

## Commands

The entrypoint is `python3 -m transcriber`:

| Command | What |
| --- | --- |
| `run` | the service |
| `web` | the JSON API for the frontend (see [Web API](#web-api)) |
| `selfcheck` | env, writable dirs, database (`vector` extension, migrations), MQTT login, `HF_TOKEN` set. Never downloads a model |
| `migrate` | apply schema migrations (`run` does this too) |
| `recent [--limit N] [--camera C]` | latest transcript lines |
| `show RECORDING` | one clip's transcript with cluster labels and similarities |
| `unknown [--limit N] [--camera C]` | recent unlabeled speakers with a sample of what they said |
| `enroll RECORDING CLUSTER SPEAKER` | label a clip's cluster (e.g. `SPEAKER_01`) as `SPEAKER`, add it to the voiceprint, relabel history |
| `unenroll RECORDING CLUSTER` | undo an enroll, relabel history |
| `speakers` | enrolled speakers with sample and cluster counts |
| `rename-speaker OLD NEW`, `delete-speaker SPEAKER` | manage ids |
| `relabel` | re-match every automatic label against the current voiceprints |
| `reprocess RECORDING` / `reprocess --failed` | transcribe again |

### Speaker ids are neutral keys

`adult1`, `kid2`, `guest_a`, never a name. The CLI and the database reject
anything that isn't a lowercase key. Display names belong wherever the
transcripts are shown, not here.

### Enrolling

Diarization labels are per clip: `SPEAKER_00` in one clip has nothing to do
with `SPEAKER_00` in the next. Enrollment ties them together:

```bash
transcriber unknown                     # pick a cluster by what was said
transcriber show <recording>            # check the whole clip if unsure
transcriber enroll <recording> SPEAKER_01 adult1
```

Every enroll adds a sample to that speaker's voiceprint and re-matches all
automatic labels, past clips included. A few samples per person, from
different cameras and times of day, work better than many from one clip.
Manual labels are never overwritten by matching. If a voice keeps matching
the wrong person, `unenroll` the bad sample, or raise
`SPEAKER_MATCH_THRESHOLD`. `show` prints each cluster's similarity to help
tune it.

## Web API

`web` serves the JSON API the frontend
([tnwks-transcriber-web](https://github.com/iT3E/tnwks-transcriber-web))
calls, under `/api`, on `WEB_PORT`. It runs as a second container in the
pod: it shares the audio volume and the database, and never loads a model.
It has no auth of its own; the ingress puts oauth2-proxy in front of it.
OpenAPI at `/api/openapi.json`, interactive docs at `/api/docs`.

| Method and path | What |
| --- | --- |
| `GET /api/days` | days with clips, newest first (local `TIMEZONE`): clips, lines, audio seconds, still pending |
| `GET /api/days/{yyyy-mm-dd}` | that day's clips, each with its speaker clusters and lines |
| `GET /api/recordings/{id}` | one clip |
| `GET /api/recordings/{id}/audio` | the clip (Ogg Opus; range requests, so players can seek) |
| `GET /api/recordings/{id}/clusters/{cluster}/audio` | only that speaker's turns, back to back (cut once, cached in `CACHE_DIR`) |
| `GET /api/speakers`, `POST /api/speakers` | list; create from a display name (the id is the next free `personN`, or a given neutral key) |
| `PATCH /api/speakers/{id}`, `DELETE /api/speakers/{id}` | rename; delete (its labels fall back to unknown) |
| `PUT /api/recordings/{id}/clusters/{cluster}/speaker` | enroll: this cluster is that speaker, then every automatic label is re-matched |
| `DELETE /api/recordings/{id}/clusters/{cluster}/speaker` | undo an enroll, then re-match |
| `GET /api/search?q=` | full-text search over the transcripts (web search syntax) |
| `POST /api/days/{yyyy-mm-dd}/summary` | summarize that day with the LLM and store it; the day view returns the latest. 503 without `LITELLM_API_KEY`, 409 on a day with nothing transcribed, 502 if the LLM fails |

Display names live in the `speakers` table: runtime data, never in git or
the image. Everything else keys on the neutral id.

### Summaries

A summary sends the day's whole transcript, with the display names, to the
model behind LiteLLM (`SUMMARY_MODEL`), so it leaves the house if that model
does. The prompt (`transcriber/summary.py`, `PROMPT_VERSION`) asks for an
overview, each conversation in a sentence or two, and plans and to-dos, each
quoting the line and time it came from; unknown speakers stay unknown and
garbled lines are called unclear. The result is plain text, stored in
`summaries` (every run is kept; the newest is shown) and rendered as text.

## Configuration

| Env | Default | |
| --- | --- | --- |
| `DATABASE_URL` | (required) | Postgres with the `vector` extension already created |
| `CAMERAS` | (required for `run`) | `frigate_camera=go2rtc_stream,...`; the stream must carry audio |
| `RTSP_BASE_URL` | `rtsp://frigate-app.production.svc.cluster.local:8554` | go2rtc restream |
| `MQTT_HOST`, `MQTT_PORT` | `mosquitto.home-automation.svc.cluster.local`, `1883` | |
| `MQTT_USERNAME`, `MQTT_PASSWORD` | | |
| `MQTT_TOPIC_PREFIX` | `frigate` | Frigate's `mqtt.topic_prefix` |
| `HF_TOKEN` | | Hugging Face token whose account accepted the conditions of the diarization model |
| `AUDIO_DIR`, `BUFFER_DIR`, `MODELS_DIR` | `/audio`, `/buffer`, `/models` | clips (PVC), rolling buffer (RAM), model cache (PVC) |
| `AUDIO_RETENTION_DAYS` | `90` | 0 keeps clips forever |
| `PRE_ROLL_SECONDS`, `POST_ROLL_SECONDS` | `5`, `2` | |
| `MAX_CLIP_SECONDS` | `600` | long conversations are split into clips this long |
| `SEGMENT_SECONDS`, `BUFFER_SECONDS` | `10`, `120` | |
| `AUDIO_BITRATE` | `24k` | Opus; speech averages ~16 kb/s, about 7 MB per hour |
| `WHISPER_MODEL` | `small.en` | any faster-whisper model; `medium.en` is ~3x slower |
| `WHISPER_COMPUTE_TYPE`, `WHISPER_BATCH_SIZE` | `int8`, `8` | |
| `LANGUAGE` | `en` | |
| `THREADS` | `4` | torch and CTranslate2 threads |
| `DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | |
| `MAX_SPEAKERS` | `6` | per clip |
| `SPEAKER_MATCH_THRESHOLD` | `0.5` | cosine similarity to a voiceprint |
| `MIN_SPEAKER_SECONDS` | `2` | clusters with less speech aren't matched |
| `HTTP_PORT` | `8080` | `/metrics`, `/healthz` |
| `WEB_PORT` | `8081` | `web`: the API |
| `TIMEZONE` | `$TZ`, else `UTC` | `web`: the local time zone a day is counted in |
| `CACHE_DIR` | `/tmp/clip-cache` | `web`: per-speaker audio cuts |
| `LITELLM_URL` | `http://litellm.ai.svc.cluster.local:4000` | `web`: summaries (OpenAI-compatible API) |
| `LITELLM_API_KEY` | | `web`: a LiteLLM key; without it summaries are off |
| `SUMMARY_MODEL` | `claude-sonnet` | the LiteLLM model name |
| `SUMMARY_MAX_CHARS`, `SUMMARY_TIMEOUT_S` | `400000`, `150` | transcript cap (the rest is cut, and marked) and request timeout |
| `LOG_LEVEL` | `INFO` | |

## Storage

| Table | |
| --- | --- |
| `recordings` | one row per clip, and the work queue (`status`: pending, processing, done, failed) |
| `segments` | speaker turns: text, offsets in the clip, wall-clock `started_at`, cluster label |
| `recording_speakers` | each clip's clusters: speech seconds, embedding, matched speaker, similarity, `auto`/`manual` |
| `speakers`, `speaker_samples` | enrolled ids and the embeddings their voiceprints are built from |
| `summaries` | the day summaries: day, model, prompt version, lines in, tokens, the text |
| `transcript` (view) | `started_at, ended_at, camera, speaker, text, ...` |

Full-text search: `segments` has a GIN index on `to_tsvector('english', text)`.

## Performance (CPU, 4 threads)

Measured end to end with `small.en` on camera-quality test clips (8 kHz PCMA
and 16 kHz AAC): about 0.57x real time with diarization, so roughly 35 minutes
of CPU per hour of speech. Transcription and alignment alone are about 0.15x;
pyannote diarization is the rest. Memory peaked at 3.6 GiB and settles at
about 2 GiB with the models loaded. Clips queue in Postgres, so a busy hour is
caught up later rather than dropped.

Diarization and voiceprint matching need voices that differ. Two espeak voices
score 0.75 to 0.84 cosine similarity to each other and come out as one
speaker; two different Piper voices score 0.06 to 0.16 apart and 0.80 to 0.89
to themselves, were split correctly, and were matched across clips and codecs
at 0.73 and 0.79 after one enrollment each. Test with distinct voices.

## Tests

`task test` builds the image and runs `bin/image-test` on it, as CI does:
the CLI and uid checks, the unit tests in the image, then the integration
tests (schema, queue, enrollment and the web API) in the image against a
throwaway pgvector Postgres it starts on `127.0.0.1:55433`. All test data
is synthetic.

```bash
task test
# or, on an image you built:
IMAGE_REF=tnwks-transcriber:dev bin/image-test
```
