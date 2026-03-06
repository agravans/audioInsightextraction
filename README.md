# Audio Intelligence Studio

A full-stack application that ingests any YouTube video (or uploaded audio/video file), runs an end-to-end ML pipeline, and delivers a rich analytical report — transcript, speaker diarization, topic modelling, highlights, safety moderation, RAG chat, and a live cost breakdown.

---

## Demo

**Example video used for testing:**
[The Subtle Art of Not Giving a F*ck — summary (YouTube)](https://www.youtube.com/watch?v=sXCKgEl9hBo&t=53s)

Paste the URL into the New Run form, select **Profile A (100% Local)**, and the pipeline will:
1. Download the video via `yt-dlp`
2. Transcribe speech with `faster-whisper base`
3. Diarize speakers with `pyannote/speaker-diarization-3.1`
4. Embed every utterance via `all-MiniLM-L6-v2` → FAISS index
5. Extract topics, highlights, and LLM insights via `deepseek-r1:1.5b` (Ollama)
6. Enable RAG chat — ask _"What are the key takeaways about not caring what others think?"_ and get cited answers back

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
| 1 | **model_download** | Pre-flight check: verifies required local models are present; downloads any missing ones | `faster-whisper base`, `sentence-transformers/all-MiniLM-L6-v2` |
| 2 | **download_video** | Downloads the YouTube video to `artifacts/{run_id}/video.*` | `yt-dlp` |
| 3 | **extract_audio** | Converts video to 16 kHz mono WAV | `ffmpeg` |
| 4 | **audio_cleaning** | Noise reduction + volume normalisation | `noisereduce` library |
| 5 | **vad_segment** | Voice Activity Detection — filters silence, splits audio into speech-only chunks | `silero-vad` (PyTorch) |
| 6 | **asr_transcribe** | Speech-to-text with word-level timestamps per VAD segment | **Local**: `faster-whisper base` (CTranslate2, int8, CPU)<br>**API**: Deepgram `nova-2-general` / OpenAI `whisper-1` |
| 7 | **stitch_speakers** | Speaker diarization — labels each utterance with who is speaking | **Local**: `pyannote/speaker-diarization-3.1` (requires HF token + accepted licenses)<br>Graceful fallback to single-speaker if unavailable |
| 8 | **segment_into_windows** | Groups utterances into fixed-duration analysis windows (default 60 s) for trend analysis | — |
| 9 | **embeddings_compute** | Encodes every utterance into a 384-d dense vector for semantic search | **Local**: `sentence-transformers/all-MiniLM-L6-v2` (384-d) |
| 10 | **topic_modeling** | Clusters utterance embeddings into coherent topics | `BERTopic` (UMAP + HDBSCAN) |
| 11 | **highlights_extract** | Scores utterances for information density, sentiment spikes, and topic transitions; selects top-N | rule-based scorer |
| 12 | **safety_moderation** | Screens every utterance for hate, violence, sexual content, self-harm, harassment | **Stub** (zero-cost) by default<br>**API**: OpenAI `omni-moderation-latest` |
| 13 | **llm_insights** | Generates structured JSON insights: key themes, action items, speaker personas, summary | **Local**: Ollama `deepseek-r1:1.5b`<br>**API**: OpenAI `gpt-4o` / `gpt-4o-mini` |
| 14 | **build_vector_index** | Builds FAISS `IndexFlatL2` (small corpora) or `IndexIVFFlat` (large) over utterance embeddings | `faiss-cpu` |
| 15 | **generate_report** | Assembles a Markdown + JSON report summarising all pipeline outputs | — |
| 16 | **extract_snippets** | Cuts 30-second audio clips for every highlight | `ffmpeg` |

### Model Selection by Profile

| Profile | ASR | Diarization | Embeddings | LLM Insights | Safety |
|---------|-----|-------------|------------|--------------|--------|
| **A — 100% Local** | faster-whisper base | pyannote v3 | all-MiniLM-L6-v2 | Ollama deepseek-r1:1.5b | stub |
| **B — Local STT + API LLM** | faster-whisper base | pyannote v3 | all-MiniLM-L6-v2 | OpenAI gpt-4o-mini | openai omni-moderation |
| **C — API STT + Local LLM** | Deepgram nova-2-general | pyannote v3 | all-MiniLM-L6-v2 | Ollama deepseek-r1:1.5b | stub |
| **D — 100% API** | OpenAI whisper-1 | pyannote v3 | all-MiniLM-L6-v2 | OpenAI gpt-4o | openai omni-moderation |
| **E — Selective (VAD only)** | faster-whisper base | pyannote v3 | all-MiniLM-L6-v2 | Ollama deepseek-r1:1.5b | stub |

> **Note:** Diarization (`pyannote/speaker-diarization-3.1`) requires accepting **two separate** HuggingFace gated model licenses:
> 1. [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
> 2. [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
>
> Without these, the pipeline falls back to assigning all speech to `SPEAKER_00`.

---

## Performance Optimizations

Three engineering optimisations were made to reduce end-to-end pipeline latency without any trade-off in accuracy or output quality.

### 1. Parallel Transcription + Diarization
`faster-whisper` (ASR) and `pyannote.audio` (speaker diarization) both operate solely on `audio_clean_path` and are completely independent of each other. Previously they ran sequentially — ASR first, then diarization inside the stitch stage. They are now launched concurrently with `asyncio.gather` in `runner.py`, so the two most expensive stages overlap in wall-clock time. On a 30-minute audio file this typically halves the combined processing time.

```
Before:  [──── ASR ────────────────][──── Diarize ──────]  total: T_asr + T_diar
After:   [──── ASR ────────────────]
         [──── Diarize ────────────]                        total: max(T_asr, T_diar)
```

### 2. GPU Auto-Detection for Pyannote
The pyannote pipeline is now moved to the best available device automatically on load:
- **CUDA** (NVIDIA GPU) → 5–10× faster than CPU
- **MPS** (Apple Silicon GPU) → 2–4× faster than CPU
- **CPU** → fallback if no GPU is present

Device selection is handled in `PyannoteAdapter._best_device()` via `torch.cuda.is_available()` / `torch.backends.mps.is_available()`. The pipeline is then moved with `pipeline.to(torch.device(device))`. The backend log line `pyannote/speaker-diarization-3.1 pipeline loaded OK on cuda|mps|cpu` confirms which device is active.

### 3. Non-Blocking Thread Pool for Pyannote
`pyannote`'s `pipeline(audio)` is a synchronous, CPU/GPU-bound call. Running it directly in an `async` function would freeze the entire `asyncio` event loop for the duration, blocking cancellation signals, health checks, and all other concurrent runs. The call is wrapped in `asyncio.get_running_loop().run_in_executor(None, _run)` so it executes on a background thread while the event loop remains fully responsive. The updated code also uses `get_running_loop()` (the correct modern API) instead of the deprecated `get_event_loop()`.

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
| ASR | `faster-whisper` (CTranslate2 int8), Deepgram API, OpenAI Whisper API |
| Diarization | `pyannote.audio` v3.4 |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-d) |
| Topic modelling | `BERTopic` (UMAP + HDBSCAN) |
| Vector search | `faiss-cpu` (IndexFlatL2 / IndexIVFFlat) |
| LLM | Ollama (`deepseek-r1:1.5b`), OpenAI Chat API |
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

Profiles are defined in `configs/approach_profiles.yaml`:

```yaml
profiles:
  A:                              # 100% Local — zero cost
    stt:    { provider: local,   model: base }              # faster-whisper
    diar:   { provider: local,   adapter: PyannoteAdapter } # pyannote v3
    embed:  { provider: local,   model: all-MiniLM-L6-v2 } # sentence-transformers
    llm:    { provider: local,   model: deepseek-r1:1.5b }  # Ollama
    safety: { provider: stub }

  B:                              # Local STT + API LLM
    stt:    { provider: local,   model: base }              # faster-whisper
    diar:   { provider: local,   adapter: PyannoteAdapter }
    embed:  { provider: local,   model: all-MiniLM-L6-v2 }
    llm:    { provider: openai,  model: gpt-4o-mini }       # OpenAI
    safety: { provider: openai,  model: omni-moderation-latest }

  C:                              # API STT + Local LLM
    stt:    { provider: deepgram, model: nova-2-general }   # Deepgram
    diar:   { provider: local,   adapter: PyannoteAdapter }
    embed:  { provider: local,   model: all-MiniLM-L6-v2 }
    llm:    { provider: local,   model: deepseek-r1:1.5b }  # Ollama
    safety: { provider: stub }

  D:                              # 100% API — best quality
    stt:    { provider: openai,  model: whisper-1 }
    diar:   { provider: local,   adapter: PyannoteAdapter }
    embed:  { provider: local,   model: all-MiniLM-L6-v2 }
    llm:    { provider: openai,  model: gpt-4o }
    safety: { provider: openai,  model: omni-moderation-latest }

  E:                              # Selective / VAD-only (stub)
    stt:    { provider: local,   model: base }
    diar:   { provider: local,   adapter: PyannoteAdapter }
    embed:  { provider: local,   model: all-MiniLM-L6-v2 }
    llm:    { provider: local,   model: deepseek-r1:1.5b }
    safety: { provider: stub }
    vad_only_mode: true
```

---

## Feature Guide

### Stage Timeline
- Each pipeline stage shows a **filled green circle** (✅) when complete, spinning loader when active, hollow circle when pending.
- A vertical connecting line turns green as stages succeed, giving a visual progress bar.
- For completed runs, stages are loaded from the DB (`GET /runs/{id}/events`); for live runs they stream via SSE.
- If diarization fails (e.g. missing HF token or license), the error message is displayed directly in the stage metric row.

### Transcript Tab
- Full paginated transcript with speaker labels and timestamps.
- Click a speaker badge to filter utterances by that speaker.
- Search bar filters in real-time across all utterance text.
- Each utterance has a unique `utt_id` that the RAG chat citations link back to.

### Insights Tab
- **Topic Distribution** — donut chart of top 6 topics.
- **Topic Trends** — stacked bar chart of topic activity per time window.
- **Speaker Analytics** — horizontal bar chart of utterance count per speaker.
- **Highlights Timeline** — top scored clips with `t0`–`t1` timestamps.
- **Safety Summary** — flagged utterance count by category.
- **Cost & Duration Breakdown** — per-stage cost, billed units, and wall-clock time.

### RAG Chat Tab
- Type any question about the audio. The system:
  1. Embeds the query with the same model used during indexing (`all-MiniLM-L6-v2`).
  2. Performs FAISS nearest-neighbour search over all utterance embeddings.
  3. Applies optional time-range filter.
  4. Feeds the top-K retrieved passages to the LLM with a system prompt.
  5. Returns the answer + **citation cards** with timestamps and speaker labels.
- Click a citation card to scroll the Transcript tab to that utterance.
- Request body: `POST /api/v1/runs/{id}/chat` with `{ "message": "your question" }`.

### Safety Tab
- Lists every utterance with at least one non-zero safety score.
- Score breakdown per category: hate, violence, sexual, self-harm, harassment, illicit.
- When safety is disabled (Profile A/C/E), a clear "Safety disabled" banner is shown.

### Models Used Card (Progress Tab)
- Auto-extracted from stage metrics after the run completes.
- Shows role, provider, model name, and auxiliary info (token count, embedding dimensions, etc.) for every AI component used in that run.

### Artifacts Tab
- Lists all raw files produced by the pipeline for download: `utterances.jsonl`, `topics.json`, `highlights.json`, `insights.json`, `report.md`, FAISS index, audio snippets.

---

## Project Layout

```
audioInsightextraction/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── runs.py        # Run CRUD, SSE stream, transcript, insights, chat
│   │   │   ├── configs.py     # Profile & model catalog endpoints
│   │   │   └── keys.py        # API key management (encrypted at rest)
│   │   ├── adapters/
│   │   │   ├── factory.py     # Profile → concrete adapter selection
│   │   │   ├── asr.py         # LocalWhisperAdapter, DeepgramSttAdapter, OpenAISttAdapter
│   │   │   ├── diarization.py # PyannoteAdapter (pyannote.audio v3), NoDiarizationAdapter
│   │   │   ├── embeddings.py  # SentenceTransformersAdapter, OpenAIEmbeddingsAdapter
│   │   │   ├── llm.py         # OllamaChatAdapter, OpenAIChatAdapter
│   │   │   └── safety.py      # SafetyAdapterStub, OpenAIModerationAdapter
│   │   ├── core/
│   │   │   ├── settings.py    # Pydantic-settings (reads .env)
│   │   │   └── database.py    # SQLAlchemy async engine + session factory
│   │   ├── models/
│   │   │   ├── db.py          # ORM models: Run, StageEvent, Artifact, ApiKey
│   │   │   └── schemas.py     # Pydantic v2 request/response schemas
│   │   ├── pipelines/
│   │   │   ├── runner.py      # PipelineRunner: stage orchestration, cancellation
│   │   │   └── stages.py      # All 16 stage functions in one module
│   │   ├── services/
│   │   │   ├── artifact_registry.py  # Artifact path helpers + registration
│   │   │   ├── cost_service.py       # CostEstimator + per-stage CostLedger
│   │   │   ├── rag_service.py        # FAISS retrieval + LLM synthesis (RAG chat)
│   │   │   └── config_loader.py      # YAML config loader (profiles, pricing)
│   │   └── sse/
│   │       └── manager.py     # SSE publish/subscribe per run_id
│   └── alembic/               # DB migrations
├── configs/
│   ├── approach_profiles.yaml # Profiles A–E (adapter + model per stage)
│   ├── model_catalog.yaml     # Available models per provider
│   └── pricing.yaml           # Cost rates per model/unit
├── artifacts/                 # Per-run files (gitignored)
│   └── {run_id}/
│       ├── video.*
│       ├── audio_raw.wav
│       ├── audio_clean.wav
│       ├── utterances.jsonl
│       ├── topics.json
│       ├── highlights.json
│       ├── insights.json
│       ├── report.md
│       ├── index/
│       │   ├── faiss.index     # FAISS binary (IndexFlatL2 or IndexIVFFlat)
│       │   └── lookup.json     # {int_idx: utterance_dict} for fast retrieval
│       └── snippets/           # 30-s audio clips per highlight
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx               # Home — new run form
│   │   │   ├── runs/[runId]/page.tsx  # Run detail (all tabs)
│   │   │   └── settings/page.tsx      # API key management
│   │   ├── components/run/
│   │   │   ├── ProgressTab.tsx        # Stage timeline + Models Used card
│   │   │   ├── TranscriptTab.tsx      # Paginated transcript + search
│   │   │   ├── InsightsTab.tsx        # Charts + cost breakdown
│   │   │   ├── SafetyTab.tsx          # Safety flag viewer
│   │   │   ├── ChatTab.tsx            # RAG chat UI + citation cards
│   │   │   └── ArtifactsTab.tsx       # Raw artifact downloads
│   │   └── lib/
│   │       ├── api.ts                 # Typed API client + all interfaces
│   │       └── hooks.ts               # useRunProgress (SSE), useRagChat
│   └── package.json
├── scripts/
│   ├── dev_setup.sh       # One-shot setup (venv, deps, DB migration, model download)
│   ├── verify_deps.py     # Validates all Python + system dependencies
│   └── download_models.sh # Pre-downloads faster-whisper + sentence-transformers models
├── data/
│   └── studio.db          # SQLite database (gitignored)
├── .env                   # Environment variables
└── README.md
```

---

## Quick Start

### Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.11+ | `pyenv install 3.11` |
| Node.js | 18+ | `nvm install 18` |
| uv | latest | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| ffmpeg | any | `brew install ffmpeg` (macOS) / `apt install ffmpeg` |
| Ollama | latest | [ollama.com](https://ollama.com) |

### Setup (one command)

```bash
cd audioInsightextraction
bash scripts/dev_setup.sh
```

This script creates the `.venv`, installs all Python deps via `uv`, runs Alembic migrations, and pre-downloads the local ML models.

### Manual Setup

```bash
# 1. Clone and enter
git clone <repo>
cd audioInsightextraction

# 2. Copy and edit environment file
cp .env.example .env

# 3. Backend
source .venv/bin/activate
cd backend
uv sync
uv run alembic upgrade head
uvicorn app.main:app --reload --port 8000

# 4. Frontend (new terminal)
cd frontend
npm install
npm run dev        # http://localhost:3000

# 5. Pull Ollama model (needed for Profile A/C/E LLM insights)
ollama pull deepseek-r1:1.5b
```

### Pyannote Diarization Setup

Speaker diarization requires accepting **two** HuggingFace gated model licenses (once, in your browser):

1. Log in at [huggingface.co](https://huggingface.co) with your account
2. Accept: [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
3. Accept: [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
4. Create a token at [hf.co/settings/tokens](https://huggingface.co/settings/tokens)
5. Add to `.env`: `HF_TOKEN=hf_xxxxxxxxxxxx`

The models are then cached locally (`~/.cache/huggingface/hub/`) and no internet is needed after first download.

---

## Environment Variables & API Keys

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | SQLAlchemy async DB URL | `sqlite+aiosqlite:///./data/studio.db` |
| `ARTIFACTS_DIR` | Directory for pipeline artifacts | `./artifacts` |
| `HF_TOKEN` | HuggingFace token (pyannote diarization) | — |
| `OPENAI_API_KEY` | OpenAI key (Profiles B/D, optional) | — |
| `DEEPGRAM_API_KEY` | Deepgram key (Profile C, optional) | — |
| `ASSEMBLYAI_API_KEY` | AssemblyAI key (alternative STT) | — |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `KEY_ENCRYPTION_SECRET` | Fernet key for API key encryption at rest | auto-generated |
| `WHISPER_MODEL_SIZE` | faster-whisper model size | `base` |
| `WHISPER_DEVICE` | CPU or CUDA | `cpu` |

API keys can also be stored via the **Settings** page in the UI — they are encrypted with Fernet before being written to the DB.

---

## API Reference

### Runs

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/runs` | Create a new run — body: `{ "source_url": "...", "profile_id": "A" }` |
| `POST` | `/api/v1/runs/upload` | Upload a file and create a run |
| `GET` | `/api/v1/runs` | List all runs (most recent first) |
| `GET` | `/api/v1/runs/{id}` | Get a single run (includes `resolved_config`) |
| `POST` | `/api/v1/runs/{id}/cancel` | Request cancellation |
| `GET` | `/api/v1/runs/{id}/events` | Historical stage events (JSON) / live SSE stream (`text/event-stream`) |
| `GET` | `/api/v1/runs/{id}/transcript` | Paginated utterances — params: `page`, `page_size`, `speaker`, `q` |
| `GET` | `/api/v1/runs/{id}/insights` | Full insights payload (topics, speakers, highlights, cost) |
| `GET` | `/api/v1/runs/{id}/safety` | Safety moderation results |
| `POST` | `/api/v1/runs/{id}/chat` | RAG chat — body: `{ "message": "your question" }` |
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
| `POST` | `/api/v1/keys/{provider}/validate` | Validate key with a live API call |

---

## Data Artifacts

Every run writes artifacts to `artifacts/{run_id}/`.

### `utterances.jsonl`
One JSON object per line:
```json
{
  "utt_id": "utt_000042",
  "t0": 120.4,
  "t1": 123.8,
  "text": "The key insight here is to fail fast and iterate.",
  "speaker": "SPEAKER_01",
  "confidence": -0.12,
  "topic_id": "topic_0002",
  "safety_flags": {"hate": 0.0, "violence": 0.0, "sexual": 0.0, "self-harm": 0.0},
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
FAISS binary index over 384-d `all-MiniLM-L6-v2` embeddings. Index type is `IndexFlatL2` for smaller corpora and `IndexIVFFlat` for larger ones. `lookup.json` maps integer index positions to full utterance dicts for fast retrieval without re-reading `utterances.jsonl`.

---

## RAG Chat Internals

The RAG pipeline has three phases:

**1. Index (build_vector_index stage)**
```
utterances.jsonl → embed (all-MiniLM-L6-v2, 384-d)
                → FAISS IndexFlatL2 (or IndexIVFFlat for large corpora)
                → index/faiss.index
                → index/lookup.json  {int_idx: utterance_dict}
```

**2. Query (POST /runs/{id}/chat)**
```
user question → embed (same model) → FAISS search (top-K × 3)
             → optional time-range filter → top-K utterances
```

**3. Synthesis**
```
retrieved utterances → build context "[t0-t1 | SPEAKER_01]: text"
                    → LLM prompt (system + context + question)
                    → answer + CitationOut[] {utt_id, t0, t1, speaker, text}
```

The frontend renders citation cards that scroll to the matching utterance in the Transcript tab.

---

## Cost Accounting

Every stage records:
- `cost_usd` — actual incurred cost (always `0.0` for local inference)
- `billed_units` — quantity (e.g. minutes of audio, number of tokens)
- `billed_unit_type` — unit label (`audio_minutes`, `tokens`, `utterances`, etc.)
- `duration_sec` — wall-clock time for that stage

Pricing rates are loaded from `configs/pricing.yaml` at startup. The total run cost is the sum of all stage costs, visible in the run header and the Insights tab.

---

## Development Notes

- **Cancel a run**: `POST /api/v1/runs/{id}/cancel` — the worker checks for cancellation between stages and performs a clean shutdown.
- **Retry a failed run**: Create a new run; runs are immutable once created.
- **Hot reload**: Both backend (`--reload`) and frontend (`npm run dev`) support hot-reload.
- **Worker concurrency**: Controlled by `WORKER_MAX_CONCURRENT` in `.env` (default: 1).
- **Diarization error visibility**: If pyannote fails, the exact error is surfaced in the `stitch_speakers` stage metric row in the UI — not silently swallowed.
