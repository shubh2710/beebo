# BEEBO – AI Pet Robot

A friendly, expressive robotic pet. BRAIN (laptop) understands camera images with a local AI model and decides how BEEBO feels; BODY (laptop or Raspberry Pi) looks through a webcam and shows animated eyes.

**Status:** All milestones done (1.0.0). BODY captures webcam frames, BRAIN analyzes them with the Gemini API (`google-genai`, `gemini-3.5-flash-lite`), a rule-based personality picks an expression (neutral, happy, curious, surprised, sleepy, sad), and BODY animates it and says out loud what it sees. Every AI response is logged (console and `logs/ai_responses.jsonl`).

## Quick start (Windows PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
python -m pytest
# Add BEEBO_BRAIN_GEMINI_API_KEY=<your-key> to .env
python -m brain.main        # terminal 1
python -m body.main         # terminal 2: eyes window + webcam
```
Then open http://127.0.0.1:8000/docs or http://127.0.0.1:8000/api/v1/robot/state.

Linux / Raspberry Pi: `bash scripts/setup.sh [all|brain|body]` and `source .venv/bin/activate`.

See `docs/` for architecture, API, setup and Raspberry Pi notes.
