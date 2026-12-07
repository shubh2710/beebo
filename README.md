# BEEBO – AI Pet Robot

A friendly, expressive robotic pet. BRAIN (laptop) understands camera images with a local AI model; BODY (laptop now, Raspberry Pi later) captures images and shows animated eyes.

**Status:** Milestone 2 – BRAIN analyzes a JPEG or PNG with local Ollama (`gemma3:4b`) at `POST /api/v1/vision/analyze`. No camera, eyes, or personality yet.

## Quick start (Windows PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
python -m pytest
python -m brain.main        # terminal 1
python -m body.main         # terminal 2 (logs and exits for now)
```
Then open http://127.0.0.1:8000/health or http://127.0.0.1:8000/docs.

Linux / Raspberry Pi: `bash scripts/setup.sh [all|brain|body]` and `source .venv/bin/activate`.

See `docs/` for architecture, API, setup and Raspberry Pi notes.
