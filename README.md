# Audio Intelligence Studio

A full-stack application that ingests any YouTube video (or uploaded audio/video file), runs an end-to-end ML pipeline, and delivers a rich analytical report — transcript, speaker diarization, topic modelling, highlights, safety moderation, RAG chat, and a live cost breakdown.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Pipeline Stages & Models](#pipeline-stages--models)
3. [Tech Stack](#tech-stack)
4. [Approach Profiles](#approach-profiles)
5. [Feature Guide](#feature-guide)
6. [Project Layout](#project-layout)
7. [Quick Start](#quick-start)
8. [Environment Variables & API Keys](#environment-variables--api-keys)
9. [API Reference](#api-reference)
10. [Data Artifacts](#data-artifacts)
11. [RAG Chat Internals](#rag-chat-internals)
12. [Cost Accounting](#cost-accounting)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│  Next.js 15 Frontend (App Router, React 19, Tailwind v4, shadcn/ui) │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │Transcript│ │ Insights │ │  Safety  │ │ RAG Chat │ │Artifacts │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ │
│        ▲               SSE (progress) + REST (data)                 │
└────────┼────────────────────────────────────────────────────────────┘
         │
┌────────▼────────────────────────────────────────────────────────────┐
│  FastAPI Backend                                                     │
│  ┌────────────┐  ┌──────────────┐  ┌──────────────────────────────┐ │
│  │  REST API  │  │  SSE Manager │  │   In-Process Async Worker    │ │
│  │ /runs /chat│  │  (run events)│  │   (asyncio + semaphore)      │ │
│  └────────────┘  └──────────────┘  └──────────┬─────────────────┘  │
│                                                │                    │
│  ┌─────────────────────────────────────────────▼────────────────┐   │
│  │                    Pipeline Stages                           │   │
│  │  model_download → download_video → extract_audio →           │   │
│  │  audio_cleaning → vad_segment → asr_transcribe →             │   │
│  │  stitch_speakers → segment_into_windows →                    │   │
│  │  embeddings_compute → topic_modeling → highlights_extract →  │   │
│  │  safety_moderation → llm_insights → build_vector_index →     │   │
│  │  generate_report → extract_snippets                          │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  SQLite (SQLAlchemy async)     FAISS vector store                   │
│  Artifact files on disk        Pydantic v2 schemas                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Stages & Models

Each stage persists a `StageEvent` record with status, duration, cost, and rich metrics. The UI shows a live (SSE-driven) or historical timeline of all stages with green fill on success.

| # | Stage | What happens | Model / Tool |
|---|-------|-------------|--------------|
| 1 | **model_download** | Pre-flight check: verifies that all required local models are present and downloads any that are missing | `faster-whisper` base, `sentence-transformers/all-MiniLM-L6-v2` |
| 2 | **download_video** | Downloads the YouTube video using `yt-dlp` to `artifacts/{run_id}/video.*` | `yt-dlp` |
| 3 | **extract_audio** | Converts video to 16 kHz mono WAV using `ffmpeg` | `ffmpeg` |
| 4 | **audio_cleaning** | Applies noise reduction via `noisereduce`, normalises volume | `noisereduce` library |
| 5 | **vad_segment** | Voice Activity Detection — splits audio into speech-only chunks, filters silence | `silero-vad` (torch) |
| 6 | **asr_transcribe** | Speech-to-text: transcribes each VAD segment with word-level timestamps | **Local**: `faster-whisper` (base.en by default)<br>**API**: OpenAI Whisper |
| 7 | **stitch_speakers** | Speaker diarization — identifies WHO is speaking for each utterance | **Local**: `pyannote.audio v3` (requires HuggingFace token)<br>If HF token absent: single-speaker fallback |
| 8 | **segment_into_windows** | Groups utterances into fixed-duration analysis windows (default 60 s) for trend analysis | — |
| 9 | **embeddings_compute** | Embeds every utterance into a dense vector for semantic search | **Local**: `sentence-transformers/all-MiniLM-L6-v2` (384-d)<br>**API**: OpenAI `text-embedding-3-small` |
| 10 | **topic_modeling** | Clusters utterance embeddings into coherent topics | `BERTopic` (with UMAP + HDBSCAN) |
| 11 | **highlights_extract** | Scores utterances for information density, sentiment spikes, and topic transitions; selects top-N highlights | rule-based scorer |
| 12 | **safety_moderation** | Screens every utterance for hate, violence, sexual content, self-harm, harassment | **Stub** (local, zero-cost) by default<br>**API**: OpenAI `omni-moderation-latest` |
| 13 | **llm_insights** | Generates structured JSON insights: key themes, action items, speaker personas, summary | **Local**: Ollama (`deepseek-r1:1.5b` default)<br>**API**: OpenAI `gpt-4o-mini` |
| 14 | **build_vector_index** | Builds a FAISS `IndexFlatL2` over all utterance embeddings and writes `index/faiss.index` + `index/lookup.json` | `faiss-cpu` |
| 15 | **generate_report** | Assembles a Markdown + JSON report summarising all pipeline outputs | — |
| 16 | **extract_snippets** | Cuts 30-second audio clips for every highlight using `ffmpeg` | `ffmpeg` |

### Model Selection Logic

Models are selected based on the **Approach Profile** chosen at run creation:

| Profile | ASR | Diarization | Embeddings | Safety | LLM Insights |
|---------|-----|-------------|------------|--------|--------------|
| **A (Local-only)** | faster-whisper base | pyannote v3 (local) | all-MiniLM-L6-v2 | stub | Ollama deepseek-r1:1.5b |
| **B (API-first)** | OpenAI Whisper | pyannote v3 (local) | OpenAI text-embedding-3-small | openai omni-moderation | OpenAI gpt-4o-mini |
| **C (Mixed)** | faster-whisper | pyannote v3 (local) | all-MiniLM-L6-v2 | openai omni-moderation | OpenAI gpt-4o-mini |

---

## Tech Stack

### Backend
| Layer | Technology |
|-------|-----------|
| Web framework | FastAPI 0.110+ |
| Database | SQLite via SQLAlchemy 2.0 async |
| Migrations | Alembic |
| Task runner | In-process `asyncio` worker with semaphore |
| Real-time | Server-Sent Events (SSE) via `sse-starlette` |
| Audio download | `yt-dlp` |
| Audio processing | `ffmpeg`, `noisereduce`, `silero-vad` |
| ASR | `faster-whisper` (CTranslate2), OpenAI Whisper API |
| Diarization | `pyannote.audio` v3 |
| Embeddings | `sentence-transformers`, OpenAI Embeddings API |
| Topic modelling | `BERTopic` (UMAP + HDBSCAN) |
| Vector search | `faiss-cpu` |
| LLM | Ollama (local), OpenAI Chat API |
| Package manager | `uv` |

### Frontend
| Layer | Technology |
|-------|-----------|
| Framework | Next.js 15 (App Router) |
| UI | React 19, Tailwind CSS v4, shadcn/ui |
| Charts | Recharts |
| State | Zustand + TanStack React Query |
| Real-time | `eventsource-parser` (SSE client) |
| Type safety | TypeScript 5 |

---

## Approach Profiles

Profiles are defined in `backend/config/approach_profiles.yaml`:

```yaml
profiles:
  A:                         # Local-only, zero-cost
    asr: local_whisper_base
    diarization: local_pyannote
    embeddings: local_minilm
    safety: stub
    llm: local_ollama

  B:                         # Full API (best quality)
    asr: openai_whisper
    diarization: local_pyannote
    embeddings: openai_embed
    safety: openai_moderation
    llm: openai_gpt4o_mini

  C:                         # Mixed (local ASR + API LLM)
    asr: local_whisper_base
    diarization: local_pyannote
    embeddings: local_minilm
    safety: openai_moderation
    llm: openai_gpt4o_mini
```

---

## Feature Guide

### Stage Timeline
- Each pipeline stage shows a **filled green circle** (✅) when complete, a **spinning loader** when running, and a **hollow circle** when pending.
- A vertical connecting line turns green as stages succeed, giving a visual progress bar effect.
- For completed runs, stages are loaded from the DB (`GET /runs/{id}/events`); for live runs they stream via SSE.

### Transcript Tab
- Full paginated transcript with speaker labels and timestamps.
- Click a speaker badge to filter utterances by that speaker.
- Search bar filters in real-time across all utterance text.
- Each utterance has an `utt_id` anchor that the RAG chat can scroll to.

### Insights Tab
- **Topic Distribution** — donut chart of top 6 topics.
- **Topic Trends** — stacked bar chart of topic activity per time window.
- **Speaker Analytics** — horizontal bar chart of utterance count per speaker.
- **Highlights Timeline** — top scored clips with `t0`–`t1` timestamps.
- **Safety Summary** — flagged utterance count by category.
- **Cost & Duration Breakdown** — per-stage cost, billed units, and wall-clock time.

### RAG Chat Tab
- Type any question about the audio. The system:
  1. Embeds the query with the same model used during the pipeline.
  2. Performs FAISS nearest-neighbour search over all utterance embeddings.
  3. Filters by optional time range.
  4. Feeds the top-K retrieved passages to the LLM with a system prompt.
  5. Returns the answer + **citation cards** with timestamps and speaker labels.
- Click a citation card to scroll the Transcript tab to that utterance.

### Safety Tab
- Lists every utterance with at least one non-zero safety score.
- Score breakdown per category: hate, violence, sexual, self-harm, harassment, illicit.
- When safety is disabled (Profile A), a clear "Safety disabled" banner is shown.

### Models Used Card (Progress Tab)
- Auto-extracted from stage metrics after the run completes.
- Shows role, provider, model name, and auxiliary info (token count, dimensions, etc.) for every AI component in the pipeline.

---

## Project Layout

```
audioInsightextraction/
├── backend/
│   ├── app/
│   │   ├── api/           # FastAPI route handlers
│   │   │   ├── runs.py    # Run CRUD, SSE, transcript, insights, chat
│   │   │   ├── configs.py # Profile & model catalog endpoints
│   │   │   └── keys.py    # API key management
│   │   ├── adapters/      # Pluggable model adapters
│   │   │   ├── factory.py         # Adapter factory (profile → concrete adapter)
│   │   │   ├── asr/               # faster-whisper, openai_whisper
│   │   │   ├── diarization/       # pyannote, stub
│   │   │   ├── embeddings/        # sentence-transformers, openai
│   │   │   ├── llm/               # ollama, openai
│   │   │   └── safety/            # stub, openai_moderation
│   │   ├── core/
│   │   │   ├── settings.py        # App configuration (env vars)
│   │   │   └── database.py        # SQLAlchemy async engine + session
│   │   ├── models/
│   │   │   ├── db.py              # ORM models (Run, StageEvent, Artifact, …)
│   │   │   └── schemas.py         # Pydantic v2 request/response schemas
│   │   ├── pipeline/
│   │   │   ├── worker.py          # Async worker, state machine, cancellation
│   │   │   └── stages/            # One module per stage
│   │   │       ├── 01_model_download.py
│   │   │       ├── 02_download_video.py
│   │   │       ├── 03_extract_audio.py
│   │   │       ├── 04_audio_cleaning.py
│   │   │       ├── 05_vad_segment.py
│   │   │       ├── 06_asr_transcribe.py
│   │   │       ├── 07_stitch_speakers.py
│   │   │       ├── 08_segment_windows.py
│   │   │       ├── 09_embeddings.py
│   │   │       ├── 10_topic_modeling.py
│   │   │       ├── 11_highlights.py
│   │   │       ├── 12_safety.py
│   │   │       ├── 13_llm_insights.py
│   │   │       ├── 14_vector_index.py
│   │   │       ├── 15_report.py
│   │   │       └── 16_snippets.py
│   │   ├── services/
│   │   │   ├── artifact_registry.py   # Standardised artifact path helpers
│   │   │   ├── cost_service.py        # CostEstimator + CostLedger
│   │   │   ├── rag_service.py         # FAISS retrieval + LLM synthesis
│   │   │   └── config_loader.py       # YAML config (profiles, pricing)
│   │   └── sse/
│   │       └── manager.py             # SSE publish/subscribe per run_id
│   ├── config/
│   │   ├── approach_profiles.yaml
│   │   ├── model_catalog.yaml
│   │   └── pricing.yaml
│   ├── artifacts/                     # Per-run artifact files (gitignored)
│   │   └── {run_id}/
│   │       ├── video.*
│   │       ├── audio_raw.wav
│   │       ├── audio_clean.wav
│   │       ├── utterances.jsonl       # One JSON per utterance
│   │       ├── topics.json
│   │       ├── highlights.json
│   │       ├── moderation.jsonl
│   │       ├── insights.json
│   │       ├── report.md
│   │       ├── index/
│   │       │   ├── faiss.index        # FAISS binary index
│   │       │   └── lookup.json        # {int_idx: utterance_dict}
│   │       └── snippets/              # 30-s audio clips for highlights
│   └── alembic/                       # DB migrations
├── frontend/
│   ├── src/
│   │   ├── app/                       # Next.js App Router pages
│   │   │   ├── page.tsx               # Home — new run form
│   │   │   ├── runs/[runId]/page.tsx  # Run detail with all tabs
│   │   │   └── settings/page.tsx      # API key management
│   │   ├── components/
│   │   │   ├── run/                   # Per-tab components
│   │   │   │   ├── ProgressTab.tsx    # Stage timeline + models used
│   │   │   │   ├── TranscriptTab.tsx  # Paginated transcript
│   │   │   │   ├── InsightsTab.tsx    # Charts + cost breakdown
│   │   │   │   ├── SafetyTab.tsx      # Safety flags
│   │   │   │   ├── ChatTab.tsx        # RAG chat UI
│   │   │   │   └── ArtifactsTab.tsx   # Raw artifact downloads
│   │   │   └── ui/                    # shadcn/ui primitives
│   │   └── lib/
│   │       ├── api.ts                 # Typed API client + all interfaces
│   │       └── hooks.ts               # useRunProgress (SSE), useRagChat
│   └── package.json
├── scripts/
│   ├── dev_setup.sh       # One-shot dev environment setup
│   ├── verify_deps.py     # Validates all Python + system dependencies
│   └── download_models.sh # Pre-download all local ML models
├── .env                   # Environment variables (see below)
└── README.md
```

---

## Quick Start

### Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.11+ | `pyenv install 3.11` |
| Node.js | 18+ | `nvm install 18` |
| uv | latest | `curl -Lsf https://astral.sh/uv/install.sh \| sh` |
| ffmpeg | any | `brew install ffmpeg` |
| yt-dlp | any | `pip install yt-dlp` |
| Ollama | latest | [ollama.com](https://ollama.com) |

```bash
# 1. Clone and enter
git clone <repo> audio-intelligence-studio
cd audio-intelligence-studio/audioInsightextraction

# 2. Copy environment file
cp .env.example .env          # then edit .env as needed

# 3. Backend
cd backend
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000

# 4. Frontend (new terminal)
cd frontend
npm install
npm run dev                   # http://localhost:3000

# 5. (Optional) Pull Ollama model for local LLM
ollama pull deepseek-r1:1.5b
```

---

## Environment Variables & API Keys

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | SQLAlchemy async DB URL | `sqlite+aiosqlite:///./audio_intelligence.db` |
| `ARTIFACTS_DIR` | Directory for pipeline artifacts | `./artifacts` |
| `OPENAI_API_KEY` | OpenAI API key (for Profile B/C) | — |
| `HF_TOKEN` | HuggingFace token (for pyannote diarization) | — |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `ENCRYPT_KEY` | Fernet key for API key encryption at rest | auto-generated |

API keys can also be stored via the **Settings** page in the UI — they are encrypted with Fernet before being written to the DB.

---

## API Reference

### Runs

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/runs` | Create a new run (JSON body: `source_url`, `profile_id`) |
| `POST` | `/api/v1/runs/upload` | Upload a file and create a run |
| `GET` | `/api/v1/runs` | List all runs (most recent first) |
| `GET` | `/api/v1/runs/{id}` | Get a single run |
| `GET` | `/api/v1/runs/{id}/config` | Get the resolved model config for a run |
| `POST` | `/api/v1/runs/{id}/cancel` | Request cancellation |
| `GET` | `/api/v1/runs/{id}/events` | Historical stage events (JSON) / SSE stream (text/event-stream) |
| `GET` | `/api/v1/runs/{id}/transcript` | Paginated utterances (`page`, `page_size`, `speaker`, `q`) |
| `GET` | `/api/v1/runs/{id}/insights` | Full insights payload (topics, speakers, highlights, cost) |
| `GET` | `/api/v1/runs/{id}/safety` | Safety moderation results |
| `POST` | `/api/v1/runs/{id}/chat` | RAG chat — body: `{ "message": "..." }` |
| `GET` | `/api/v1/runs/{id}/artifacts` | List artifact files |

### Configuration

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/v1/configs` | List all approach profiles |
| `GET` | `/api/v1/configs/{id}` | Get a single profile |

### API Keys

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/v1/keys` | List stored keys (masked) |
| `POST` | `/api/v1/keys` | Store / update a key |
| `DELETE` | `/api/v1/keys/{provider}` | Remove a key |
| `POST` | `/api/v1/keys/{provider}/validate` | Validate key with live API call |

---

## Data Artifacts

Every run writes artifacts to `artifacts/{run_id}/`.

### `utterances.jsonl`
One JSON object per line, one per utterance:
```json
{
  "utt_id": "utt_000042",
  "t0": 120.4,
  "t1": 123.8,
  "text": "The key insight here is to fail fast and iterate.",
  "speaker": "SPEAKER_00",
  "confidence": -0.12,
  "topic_id": "topic_0002",
  "safety_flags": {"hate": 0.0, "violence": 0.0, "sexual": 0.0, "self-harm": 0.0, "harassment": 0.0, "illicit": 0.0},
  "highlight_id": "hl_0003"
}
```

### `topics.json`
```json
[
  {
    "topic_id": "topic_0002",
    "label": "iteration and learning",
    "utterance_count": 12,
    "first_t": 45.0,
    "last_t": 280.0
  }
]
```

### `highlights.json`
```json
[
  {
    "highlight_id": "hl_0003",
    "t0": 120.4,
    "t1": 123.8,
    "score_total": 0.87,
    "score_components": {
      "information_density": 0.9,
      "sentiment_spike": 0.8,
      "topic_transition": 0.7
    },
    "reason": "High information density + topic transition",
    "snippet_path": "artifacts/.../snippets/hl_0003.wav"
  }
]
```

### `index/faiss.index` + `index/lookup.json`
FAISS binary index over 384-d embeddings. `lookup.json` maps integer index positions to full utterance dicts, enabling fast retrieval without re-loading `utterances.jsonl`.

---

## RAG Chat Internals

The RAG pipeline has three phases:

**1. Index (build_vector_index stage)**
```
utterances.jsonl → embed (all-MiniLM-L6-v2) → FAISS IndexFlatL2
                                              → index/faiss.index
                                              → index/lookup.json
```

**2. Query (POST /runs/{id}/chat)**
```
user question → embed → FAISS search (top-K * 3) → time filter → top-K utterances
```

**3. Synthesis**
```
retrieved utterances → build context string with [t0-t1 | speaker]: text
                    → LLM prompt (system + context + question)
                    → answer + CitationOut[] (utt_id, t0, t1, speaker, text)
```

The frontend renders citation cards that scroll to the matching utterance in the Transcript tab.

---

## Cost Accounting

Every stage records:
- `cost_usd` — actual incurred cost (or 0.0 for local inference)
- `billed_units` — quantity (e.g. minutes of audio, number of tokens)
- `billed_unit_type` — unit label (`audio_minutes`, `tokens`, `utterances`, etc.)
- `duration_sec` — wall-clock time for that stage

Pricing rates are loaded from `backend/config/pricing.yaml` at startup. Local models always report `cost_usd = 0.0`. The total run cost is the sum of all stage costs and is visible in the run header and the Insights tab.

---

## Development Notes

- **Cancel a run**: `POST /api/v1/runs/{id}/cancel` — the worker checks for cancellation between stages and performs a clean shutdown.
- **Retry a failed run**: Create a new run; runs are immutable once created.
- **Hot reload**: Both backend (`--reload`) and frontend (`npm run dev`) support hot-reload for rapid iteration.
- **Worker concurrency**: Controlled by `MAX_CONCURRENT_RUNS` in `.env` (default: 1).
