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

## Ollama (local vision)
Install Ollama from [ollama.com](https://ollama.com). It runs the model on this machine. An NVIDIA GPU is not required.

```powershell
ollama pull gemma3:4b
ollama serve
```

`ollama serve` is often already running after install. The first analysis loads several GB and can take longer than later ones. Defaults: host `127.0.0.1`, port `11434`, model `gemma3:4b`, timeout 120 seconds. Change them with `BEEBO_BRAIN_OLLAMA_*` in `.env`.

Without Ollama, BRAIN still runs and answers `/health`; analysis returns 503, and BODY keeps the eyes running and retries with a growing delay.

## Camera and eyes
OpenCV (headless) and Pygame are installed by the setup script. If you have more than one camera, set `BEEBO_BODY_CAMERA_INDEX`. To run without a camera or window, set `BEEBO_BODY_CAMERA_ENABLED=false` or `BEEBO_BODY_DISPLAY_ENABLED=false`. See `.env.example` for all options and `docs/raspberry_pi.md` for the robot.
