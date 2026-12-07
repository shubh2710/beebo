# Architecture

Two independent applications communicate over HTTP JSON.

```
BODY (camera, eyes)  --HTTP-->  BRAIN (FastAPI, Ollama, personality)
```

- `brain/` – `api/` routers, `vision/` (local Ollama), `personality/` and `decision/` (Milestone 5), `models/`, `config/`.
- `body/` – `camera/`, `eyes/`, `communication/`, `config/`.
- `shared/` – `schemas/` (API contract), `constants/`, `logging_config.py`, `settings.py`.
- `tests/` – mirrors the apps, plus `integration/` for contract tests.

`personality/`, `decision/`, `models/`, `camera/`, `eyes/`, and `communication/` are still empty layout packages.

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
- Reactions are not produced here. Milestone 5 maps observations to expressions.

## Milestones
1 Foundation (done) · 2 Local vision AI (done) · 3 Webcam · 4 Animated eyes · 5 Personality · 6 Pi communication · 7 Optimization
