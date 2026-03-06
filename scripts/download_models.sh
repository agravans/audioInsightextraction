#!/usr/bin/env bash
# download_models.sh — Pre-pull all required local models
# Run once after dev_setup.sh to ensure models are available before first run.
set -euo pipefail

echo "=== Audio Intelligence Studio — Model Download ==="

# ─── Ollama models ──────────────────────────────────────────────────────────
if command -v ollama &>/dev/null; then
  echo "Pulling Ollama models ..."
  ollama pull qwen2.5:7b-instruct
  ollama pull nomic-embed-text
  echo "✓ Ollama models ready"
else
  echo "⚠  ollama not found — skipping model pull"
fi

# ─── faster-whisper model ───────────────────────────────────────────────────
WHISPER_MODEL="${WHISPER_MODEL_SIZE:-medium}"
echo "Pre-downloading faster-whisper model: $WHISPER_MODEL ..."
python3 -c "
from faster_whisper import WhisperModel
import os
model = WhisperModel('$WHISPER_MODEL', device='cpu', compute_type='int8')
print(f'✓ faster-whisper model ready: $WHISPER_MODEL')
"

echo "✓ All models downloaded"
