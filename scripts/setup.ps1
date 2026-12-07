# Windows setup: creates .venv and installs dependencies.
# Usage (from repo root):  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
param([ValidateSet("all", "brain", "body")][string]$Target = "all")

$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) {
    # The Windows "python" alias often opens the Store instead of Python. py is the launcher.
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv }
    else { python -m venv .venv }
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

switch ($Target) {
    "all"   { & .\.venv\Scripts\python.exe -m pip install -r requirements.txt }
    "brain" { & .\.venv\Scripts\python.exe -m pip install -r requirements-brain.txt }
    "body"  { & .\.venv\Scripts\python.exe -m pip install -r requirements-body.txt }
}
if (-not (Test-Path ".env")) { Copy-Item .env.example .env }
Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1"
