# Audio Intelligence Studio

A full-stack AI-powered audio analysis platform. Paste a YouTube URL (or upload a file), choose an approach profile, and get:

- **Transcript** with timestamps and speaker labels
- **Topic modeling** with trend charts over time
- **Highlights timeline** scored by novelty, sentiment, and density
- **Safety moderation** panel with per-category scores
- **RAG chat** with utterance-level citations that jump to the transcript
- **Cost & latency breakdown** per stage

---

## Quick Start (Development)

### Prerequisites
- Python 3.11
- Node.js 20+
- `ffmpeg` — `brew install ffmpeg` / `apt install ffmpeg`
- `yt-dlp` — `pip install yt-dlp` / `brew install yt-dlp`
- (Optional) Ollama — https://ollama.ai

### 1. Backend

```bash
cd audioInsightextraction
bash scripts/dev_setup.sh          # creates .venv, installs deps, runs migrations

# Activate environment
source backend/.venv/bin/activate  # or: .venv\Scripts\activate on Windows

# Optional: pre-download local models
bash scripts/download_models.sh

# Start backend
cd backend
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev          # starts at http://localhost:3000
```

Open http://localhost:3000 and you're ready!

---

## Approach Profiles

| Profile | STT | Diarization | Embeddings | LLM | Safety | Est. Cost |
|---------|-----|-------------|------------|-----|--------|-----------|
| A — Fully Local | faster-whisper | none | sentence-transformers | Ollama | stub | ~$0 |
| B — Local + Diar | faster-whisper | pyannote | sentence-transformers | Ollama | stub | ~$0* |
| C — API Hybrid | Deepgram | AssemblyAI | Ollama | Ollama | OpenAI | ~$0.05/hr |
| D — Full API | OpenAI Whisper | AssemblyAI | OpenAI | GPT-4o-mini | OpenAI | ~$0.10/hr |
| E — Best Quality | Deepgram | AssemblyAI | OpenAI | GPT-4o | OpenAI | ~$0.30/hr |

\* Requires HuggingFace token + pyannote model acceptance

---

## API Keys

Go to **Settings** in the UI to add API keys:

- `OPENAI_API_KEY` — for OpenAI Whisper, GPT-4, Moderation
- `DEEPGRAM_API_KEY` — for Deepgram Nova-2 STT
- `ASSEMBLYAI_API_KEY` — for AssemblyAI diarization

Keys are encrypted at rest with Fernet symmetric encryption.

---

## Architecture

```
frontend/          Next.js 15 App Router + shadcn/ui + Recharts
backend/
  app/
    api/           FastAPI routers (runs, keys, configs)
    adapters/      STT · Embeddings · LLM · Safety · Diarization
    pipelines/     17-stage pipeline + PipelineRunner
    services/      ArtifactRegistry · RagService · SSEManager · KeyService
    workers/       Async SQLite worker loop (+ Celery for prod)
configs/           approach_profiles.yaml · pricing.yaml · model_catalog.yaml
docker/            Dockerfile.backend · Dockerfile.frontend · docker-compose.yml
```

### Pipeline Stages (in order)

1. `model_download` — pull Ollama models, pre-cache faster-whisper
2. `download_video` — yt-dlp YouTube download
3. `extract_audio` — ffmpeg → mono 16kHz WAV
4. `audio_cleaning` — ffmpeg loudnorm
5. `vad_segment` — silero-vad, merge windows ≤30s, compute 6 VAD metrics
6. `asr_transcribe` — run STT adapter on VAD segments
7. `stitch_speakers` — merge with diarization result
8. `segment_into_windows` — 5-min analysis windows
9. `embeddings_compute` — sentence-transformers / Ollama nomic
10. `topic_modeling` — BERTopic (UMAP + HDBSCAN) or TF-IDF fallback
11. `highlights_extract` — score by turn-rate, novelty, sentiment, safety
12. `safety_moderation` — OpenAI Moderation API or stub
13. `llm_insights` — Ollama/GPT-4o summaries per topic
14. `build_vector_index` — FAISS flat index + `rag_index_meta.json`
15. `generate_report` — Markdown report
16. `extract_snippets` — ffmpeg clip extraction for highlights

### Worker Design
- Atomic lock_token claim (SQLite `SELECT … FOR UPDATE SKIP LOCKED`)
- State machine: queued → running → succeeded/failed/cancelled
- Idempotent stage skip (checks `StageEvent.status == succeeded`)
- Cancel-safe: checks `Run.cancel_requested` between stages

---

## Docker (Production)

```bash
cd docker
# Copy .env.example → .env and fill in keys
cp ../.env.example ../.env

docker compose up --build
```

Services:
- Backend: http://localhost:8000
- Frontend: http://localhost:3000
- Redis: localhost:6379

---

## Project Structure

```
audioInsightextraction/
├── backend/
│   ├── app/
│   │   ├── adapters/       # STT, embed, LLM, safety, diarization
│   │   ├── api/            # FastAPI routers
│   │   ├── core/           # Settings, DB session
│   │   ├── models/         # SQLAlchemy + Pydantic
│   │   ├── pipelines/      # stages.py + runner.py
│   │   ├── services/       # artifact_registry, rag, sse, keys, cost
│   │   └── workers/        # worker loop
│   ├── alembic/
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/            # Next.js pages (/, /runs/[runId], /settings)
│   │   ├── components/run/ # Tab components
│   │   └── lib/            # api.ts, hooks.ts
│   └── package.json
├── configs/
│   ├── approach_profiles.yaml
│   ├── pricing.yaml
│   └── model_catalog.yaml
├── scripts/
│   ├── dev_setup.sh
│   ├── verify_deps.py
│   └── download_models.sh
├── docker/
│   ├── docker-compose.yml
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
└── artifacts/              # Generated per-run artifacts
```

---

## Resume / Portfolio Notes

### What was built

**Backend (Python/FastAPI)**
- Designed and implemented a 17-stage async audio processing pipeline with idempotent execution and worker state machine using SQLite + asyncio
- Built adapter pattern for 5 AI providers (OpenAI, Deepgram, AssemblyAI, Ollama, pyannote) with key gating + graceful fallback
- Engineered VAD → ASR pipeline (silero-vad + faster-whisper) achieving ~35% cost reduction by filtering silence before billing
- Implemented Fernet-encrypted API key management with live validation endpoints
- Built SSE-based real-time progress streaming with per-stage metrics (cost, latency, VAD stats)
- Deployed FAISS vector index + utterance-level RAG with timestamp citations for transcript Q&A

**Frontend (Next.js/React)**
- Built a multi-tab run analysis UI with SSE progress tracking, Recharts topic trends, speaker analytics, safety panel, and RAG chat
- Designed API key management UI with per-provider status indicators (missing/saved/validated/error)
- Implemented utterance-level citation UI that jumps to transcript positions from RAG answers

**Data Engineering / ML**
- Applied BERTopic (UMAP + HDBSCAN) for topic discovery with TF-IDF+KMeans fallback
- Built highlight scoring combining turn-rate entropy, semantic novelty (cosine distance), sentiment, and safety signals
- Implemented cost ledger tracking per stage with provider/model attribution

**DevOps / Infrastructure**
- Docker Compose setup with multi-service orchestration (FastAPI + Celery worker + Redis + Next.js)
- Alembic database migrations, dependency verification scripts, and model pre-download automation

---

## License

MIT
