# Setup

Requirements: Python 3.11+ (3.12 fine), Git optional.

## Windows
1. `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` (creates `.venv`, installs `requirements.txt`, copies `.env.example` to `.env`).
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pytest`
4. `python -m brain.main` and, in another terminal, `python -m body.main`.

BODY opens a window with BEEBO's eyes and starts looking through the first webcam. Press `Esc` or `Q` (or close the window) to quit. `python -m body.main --seconds 20` stops on its own after 20 seconds.

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Configuration
Edit `.env` (see `.env.example`). To let a Raspberry Pi reach BRAIN, set `BEEBO_BRAIN_HOST=0.0.0.0` and allow the port in Windows Firewall.

## Gemini API (vision and chat)
BRAIN calls the Gemini API (`google-genai`, model `gemini-3.5-flash-lite`). Put your key in `.env` as `BEEBO_BRAIN_GEMINI_API_KEY=...` and restart BRAIN. Without a key, BRAIN still runs and answers `/health`; analysis and chat return 503, and BODY keeps the eyes running.

## Photos on request, skills and voice
- BODY does not send photos on a timer. Its camera is used only when BRAIN asks for one during a conversation (for example "what are you looking at, beebo?"). Set `BEEBO_BODY_PERIODIC_LOOK_ENABLED=true` only if you want the old timed looks.
- Skills are `.md` files in the `skills/` folder (`BEEBO_BRAIN_SKILLS_DIR`). Each file has a short front-matter block with `name`, `description` (at most 200 characters) and `action`. The AI reads the descriptions and uses a skill when it fits. `skills/_TEMPLATE.md` shows the format; files starting with `_` are ignored. Restart BRAIN after adding one. Built-in: `capture_image`.
- Voice: install `SpeechRecognition` and `sounddevice` (already in `requirements-body.txt`, needs internet for Google speech recognition). Say "beebo" then your question. The console shows what it is doing:
  - `[LISTEN] on` when the microphone is open
  - `[HEARD] "..."` for every phrase it recognizes, with or without the wake word
  - `[WAKE]` when it hears "beebo" (you then have about 8 seconds to ask without repeating the wake word)
  - `[SEE]` when it sends a photo, `[CHAT]` for the question and answer, `[SAY]` for what it speaks
- Pick a microphone with `BEEBO_BODY_MIC_DEVICE` (empty = default). Turn listening off with `BEEBO_BODY_LISTEN_ENABLED=false`.

## Talking and the AI response log
BODY speaks what BRAIN saw (for example "Hello! A person is sitting nearby.") using the system voice: Windows needs nothing extra; Raspberry Pi OS needs `sudo apt install espeak-ng`. It talks at most once every `BEEBO_BODY_SPEECH_MIN_INTERVAL_SECONDS` and never repeats a sentence. Turn it off with `BEEBO_BODY_SPEECH_ENABLED=false`.

Every AI response is logged in three places:
- BRAIN console: `AI response: <description> | objects: ... | scene: ... | reaction: ... | <ms>`
- `logs/ai_responses.jsonl`: one JSON object per look, rotated at 1 MB (3 backups). Change the path with `BEEBO_BRAIN_AI_LOG_FILE`, or leave it empty to turn it off.
- BODY console: `saw: <description> | reaction: ...`

With `BEEBO_LOG_LEVEL=DEBUG` BRAIN also logs the model's raw reply.

## Camera and eyes
OpenCV (headless) and Pygame are installed by the setup script. If you have more than one camera, set `BEEBO_BODY_CAMERA_INDEX`. To run without a camera or window, set `BEEBO_BODY_CAMERA_ENABLED=false` or `BEEBO_BODY_DISPLAY_ENABLED=false`. See `.env.example` for all options and `docs/raspberry_pi.md` for the robot.
