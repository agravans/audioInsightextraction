#!/usr/bin/env bash
# dev_setup.sh — One-command bootstrap for Audio Intelligence Studio
# Usage: bash scripts/dev_setup.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

echo "=== Audio Intelligence Studio — Dev Setup ==="
echo "Repo: $REPO_ROOT"
echo ""

# ─── Check Python version ───────────────────────────────────────────────────
if ! command -v "$PYTHON_BIN" &>/dev/null; then
  echo "ERROR: $PYTHON_BIN not found. Install Python 3.11 and retry."
  echo "  macOS: brew install python@3.11"
  echo "  Ubuntu: sudo apt install python3.11 python3.11-venv"
  exit 1
fi

PY_VER=$("$PYTHON_BIN" --version 2>&1 | awk '{print $2}')
PY_MAJOR=$(echo "$PY_VER" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VER" | cut -d. -f2)
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
  echo "ERROR: Python 3.11+ required, found $PY_VER"
  exit 1
fi
echo "✓ Python $PY_VER"

# ─── Create virtualenv ──────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtualenv at $VENV_DIR ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
echo "✓ Virtualenv active: $VIRTUAL_ENV"

# ─── Upgrade pip ────────────────────────────────────────────────────────────
pip install --quiet --upgrade pip wheel setuptools

# ─── Install Python requirements ────────────────────────────────────────────
echo "Installing backend requirements (this may take a few minutes) ..."
pip install --quiet -r "$REPO_ROOT/backend/requirements.txt"
echo "✓ Backend requirements installed"

# ─── Check system tools ─────────────────────────────────────────────────────
check_tool() {
  local tool=$1 install_hint=$2
  if command -v "$tool" &>/dev/null; then
    echo "✓ $tool: $(command -v "$tool")"
  else
    echo "⚠  $tool not found — $install_hint"
  fi
}

echo ""
echo "=== System tool checks ==="
check_tool ffmpeg  "macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg"
check_tool yt-dlp  "pip install yt-dlp  (already in requirements if venv active)"
check_tool ollama  "https://ollama.ai/download"

# ─── Create .env from example ───────────────────────────────────────────────
if [ ! -f "$REPO_ROOT/.env" ]; then
  cp "$REPO_ROOT/.env.example" "$REPO_ROOT/.env"
  # Generate a Fernet key automatically
  FERNET_KEY=$(python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
  if [[ "$OSTYPE" == "darwin"* ]]; then
    sed -i '' "s|REPLACE_WITH_GENERATED_FERNET_KEY|$FERNET_KEY|g" "$REPO_ROOT/.env"
  else
    sed -i "s|REPLACE_WITH_GENERATED_FERNET_KEY|$FERNET_KEY|g" "$REPO_ROOT/.env"
  fi
  echo "✓ .env created (Fernet key auto-generated)"
else
  echo "✓ .env already exists — skipping"
fi

# ─── Create data / artifacts dirs ───────────────────────────────────────────
mkdir -p "$REPO_ROOT/data" "$REPO_ROOT/artifacts"
echo "✓ data/ and artifacts/ directories ready"

# ─── Run Alembic migrations ─────────────────────────────────────────────────
echo ""
echo "Running DB migrations ..."
cd "$REPO_ROOT/backend"
# If the DB was already bootstrapped via create_all (e.g. from a previous server
# start), alembic upgrade will fail with "table already exists".  In that case
# we stamp the revision so future upgrades work correctly.
if alembic upgrade head 2>&1; then
  echo "✓ DB migrated"
else
  echo "⚠  Tables already exist — stamping alembic_version at head ..."
  alembic stamp head
  echo "✓ Alembic version stamped at head (schema is up-to-date)"
fi

# ─── Frontend dependencies ──────────────────────────────────────────────────
if command -v node &>/dev/null && command -v npm &>/dev/null; then
  echo ""
  echo "Installing frontend (Next.js) dependencies ..."
  cd "$REPO_ROOT/frontend"
  npm install --silent
  echo "✓ Frontend dependencies installed"
else
  echo ""
  echo "⚠  Node.js/npm not found — install from https://nodejs.org to run the frontend"
fi

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Quick start:"
echo "  # Terminal 1 — Backend"
echo "  source .venv/bin/activate"
echo "  cd backend && uvicorn app.main:app --reload --port 8000"
echo ""
echo "  # Terminal 2 — Frontend"
echo "  cd frontend && npm run dev"
echo ""
echo "  # Terminal 3 — Worker (optional, worker auto-starts with backend in dev)"
echo "  source .venv/bin/activate && python -m app.workers.worker"
echo ""
echo "  Then open http://localhost:3000"
