# Setup

Requirements: Python 3.11+ (3.12 fine), Git optional.

## Windows
1. `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` (creates `.venv`, installs `requirements.txt`, copies `.env.example` to `.env`).
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pytest`
4. `python -m brain.main` and, in another terminal, `python -m body.main`.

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

## Not needed yet
OpenCV and Pygame are installed in later milestones.
