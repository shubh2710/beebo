# Architecture

Two independent applications communicate over HTTP JSON.

```
BODY (camera, eyes)  --HTTP-->  BRAIN (FastAPI, Ollama, personality)
```

- `brain/` – `api/` routers, `vision/` (local Ollama), `personality/` (mood, memory, perception), `decision/` (rules that pick the expression), `config/`. `models/` is an empty layout package.
- `body/` – `camera/` (OpenCV capture, JPEG encoding, change detection), `eyes/` (shapes, animator, Pygame renderer), `communication/` (BRAIN client, look worker, reaction board), `config/`, `app.py` (main-thread loops), `main.py` (wiring).
- `shared/` – `schemas/` (API contract), `constants/`, `logging_config.py`, `settings.py`.
- `tests/` – mirrors the apps, plus `integration/` for contract tests and BODY↔BRAIN in-process tests.

## BODY threads
```
main thread:   eye loop (Pygame, 30 FPS) ── reads ──> ReactionBoard
worker thread: open camera → grab frame → changed? → JPEG → POST BRAIN ── writes ──> ReactionBoard
```
The eye loop only reads the board (a lock around two fields), so opening the camera, reading frames, and slow AI calls never stall the animation. If the display cannot open, BODY keeps running headless and logs expressions.

## Decisions in Milestone 1
- Requirements split per app so the Pi installs only BODY dependencies.
- `pydantic-settings` for configuration (`.env` + environment variables, validated).
- Standard-library structured logging (text or JSON lines) shared by both apps.
- Environment variables: `BEEBO_LOG_*` (shared), `BEEBO_BRAIN_*`, `BEEBO_BODY_*`.

## Decisions in Milestone 2
- BRAIN calls Ollama at `BEEBO_BRAIN_OLLAMA_HOST`:`PORT` with `httpx`. No cloud client and no Ollama SDK.
- Default model tag is `gemma3:4b`. CUDA is not required and is not configured.
- `POST /api/v1/vision/analyze` accepts one JPEG or PNG and returns `Observation` plus `processing_time_ms`.
- A single in-process lock rejects a second analysis with 429 so two 4B calls cannot stack in 16 GB of RAM.
- The model stays loaded for 10 minutes (`keep_alive`) and output is capped at 256 tokens.

## Decisions in Milestone 3 (webcam)
- `opencv-python-headless`: BODY draws with Pygame, so OpenCV's GUI modules are not needed (smaller, fewer system libraries on the Pi).
- DirectShow backend on Windows (MSMF is slow to open or fails on some laptop cameras), V4L2 on Linux. USB webcams only; the CSI Pi Camera Module is not supported through OpenCV on Pi OS Bookworm.
- Capture buffer kept to one frame, plus one `grab()` before each read, so a look never sends a stale picture.

## Decisions in Milestone 4 (animated eyes)
- Eyes are solid rounded rectangles (robot style) with a highlight; lids are background-coloured shapes drawn over them. No image assets.
- Shapes per expression are plain numbers (`EyeShape`) blended with exponential smoothing, so changes are smooth at any frame rate and testable without Pygame.
- Automatic blinking (slower when sleepy), a blink on every expression change, and random gaze shifts (more frequent when curious).

## Decisions in Milestone 5 (personality)
- Mood = energy, happiness, curiosity (0–1). Energy drains with time; the other two drift back to baselines.
- Perception reads the observation against a memory of the last 5 looks: people, animals, darkness, new objects, someone arriving.
- The decision engine is a short, ordered rule list (dark → sleepy, someone arrives → surprised, animal/person → happy, new things → curious, low energy → sleepy, low happiness → sad, else neutral). No second model call, so a reaction costs nothing.
- The reaction is returned in the analyze response; `GET /api/v1/robot/state` exposes mood for debugging.

## Decisions in Milestone 6 (Pi communication)
- BODY polls BRAIN with plain HTTP (no WebSocket or discovery). The BRAIN address is configured in `.env`.
- Results are classified as ok, busy (429, retry normally), offline (cannot connect), or failed (BRAIN answered with an error). Offline and failed back off exponentially up to 30 s.
- When BRAIN is unreachable the eyes show `sleepy`; they wake up on the next successful look.
- `scripts/beebo-body.service` runs BODY on boot under systemd.

## Decisions in Milestone 7 (optimization)
- BODY shrinks frames to 512 px wide at JPEG quality 70 before upload (tens of KB per look instead of a full-size frame).
- Unchanged views are not sent: a 32×24 grayscale thumbnail is compared with the last accepted frame. BODY still looks every 30 s so the mood keeps evolving.
- BRAIN asks Ollama for a 2048-token context (`BEEBO_BRAIN_OLLAMA_NUM_CTX`) to lower RAM use.
- The eye loop is frame-capped (`BEEBO_BODY_FPS`, default 30; 20 is enough on a Pi).

## Decisions after 1.0.0: talking and AI response log
- Speech uses the operating system's voice through a child process (PowerShell `System.Speech` on Windows; `espeak-ng`, `espeak` or `spd-say` on Linux). No new Python dependency, no cloud TTS, and speaking never blocks the eye loop or the look worker.
- `body/audio/talker.py` decides what to say: a short reaction sound ("Hello!", "Hmm.", "Oh!") plus the model's description. It speaks at most once per interval, never repeats a sentence, and drops speech instead of queueing it when BEEBO is already talking.
- Text reaches PowerShell through an environment variable, not the script, so model output cannot inject commands.
- BRAIN logs each AI response on the console and to a rotating JSONL file (`brain/vision/ai_log.py`). The raw model reply is logged at DEBUG only.

## Milestones
1 Foundation · 2 Local vision AI · 3 Webcam · 4 Animated eyes · 5 Personality · 6 Pi communication · 7 Optimization — all done.
