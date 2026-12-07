#!/usr/bin/env bash
# Linux / Raspberry Pi OS setup: creates .venv and installs dependencies.
# Usage (from repo root): bash scripts/setup.sh [all|brain|body]
set -euo pipefail
TARGET="${1:-all}"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
case "$TARGET" in
  all)   .venv/bin/python -m pip install -r requirements.txt ;;
  brain) .venv/bin/python -m pip install -r requirements-brain.txt ;;
  body)  .venv/bin/python -m pip install -r requirements-body.txt ;;
  *) echo "Unknown target: $TARGET (use all|brain|body)"; exit 1 ;;
esac
[ -f .env ] || cp .env.example .env
echo "Done. Activate with: source .venv/bin/activate"
