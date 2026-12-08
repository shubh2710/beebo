# CLAUDE.md – BEEBO project guide

BEEBO is an AI-powered robotic pet made of two independent Python apps:
- **BRAIN** (`brain/`): FastAPI server on the laptop. Analyzes images with the Gemini API (`google-genai`, `gemini-3.5-flash-lite`) and supports registering future tool callables via `ToolRegistry`.
- **BODY** (`body/`): robot client (OpenCV camera, Pygame eyes). Runs on the laptop first, later on a Raspberry Pi 4.
- **shared/**: Pydantic schemas, constants, logging and settings base used by both.

## Rules
- Work one milestone at a time; get the owner's approval before the next (see docs/architecture.md for the list).
- Clean, modular Python 3.11+, type hints everywhere, async endpoints where appropriate.
- Never block the eye animation loop with AI inference.
- Avoid unnecessary dependencies. No secrets in source (use `.env`).
- Must run on Windows 10/11 and Raspberry Pi OS. IPs and ports are configurable.
- No abstractions or features for future milestones before they are requested.
- Explain before overwriting working code or changing the structure.

## Commands (from repo root, venv active)
- Run BRAIN: `python -m brain.main`
- Run BODY: `python -m body.main`
- Tests: `python -m pytest`
- Lint: `ruff check .`

## Status
Milestones 1–7 implemented (1.0.0): webcam, animated eyes, personality, Pi communication, optimization. See docs/architecture.md for the decisions per milestone.
