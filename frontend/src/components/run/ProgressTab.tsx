"use client";

import { CheckCircle2, XCircle, Loader2, Clock, SkipForward, AlertTriangle, ExternalLink, Cpu } from "lucide-react";
import Link from "next/link";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Run } from "@/lib/api";
import { StageProgress } from "@/lib/hooks";

const STAGE_LABELS: Record<string, string> = {
  model_download: "Model Download",
  download_video: "Download Video",
  extract_audio: "Extract Audio",
  audio_cleaning: "Audio Cleaning",
  vad_segment: "Voice Activity Detection",
  asr_transcribe: "Speech Recognition",
  stitch_speakers: "Speaker Stitching",
  segment_into_windows: "Window Segmentation",
  embeddings_compute: "Compute Embeddings",
  topic_modeling: "Topic Modeling",
  highlights_extract: "Highlight Extraction",
  safety_moderation: "Safety Moderation",
  llm_insights: "LLM Insights",
  build_vector_index: "Build Vector Index",
  generate_report: "Generate Report",
  extract_snippets: "Extract Snippets",
};

const STAGE_ORDER = Object.keys(STAGE_LABELS);

// ─── Actionable hints for known error patterns ────────────────────────────────
interface Hint {
  test: (msg: string) => boolean;
  title: string;
  body: React.ReactNode;
}

const KNOWN_HINTS: Hint[] = [
  {
    test: (m) => /hf_token|huggingface|pyannote|diarization/i.test(m),
    title: "HuggingFace token required for speaker diarization",
    body: (
      <span>
        Go to{" "}
        <a
          href="https://huggingface.co/pyannote/speaker-diarization-3.1"
          target="_blank"
          rel="noopener noreferrer"
          className="underline font-medium"
        >
          pyannote model page
        </a>{" "}
        and accept the license, then add your{" "}
        <Link href="/settings" className="underline font-medium">
          HuggingFace token in Settings →
        </Link>
      </span>
    ),
  },
  {
    test: (m) => /openai.*key|api key.*openai|missing.*openai/i.test(m),
    title: "OpenAI API key required",
    body: (
      <Link href="/settings" className="underline font-medium">
        Add your OpenAI key in Settings →
      </Link>
    ),
  },
  {
    test: (m) => /ffmpeg|not found|command not found/i.test(m),
    title: "ffmpeg not installed",
    body: (
      <span>
        Run{" "}
        <code className="bg-white/30 px-1 rounded text-xs">brew install ffmpeg</code>{" "}
        then restart the backend.
      </span>
    ),
  },
  {
    test: (m) => /yt.dlp|youtube|download/i.test(m),
    title: "yt-dlp download failed",
    body: (
      <span>
        Check the URL is a valid YouTube video and that{" "}
        <code className="bg-white/30 px-1 rounded text-xs">yt-dlp</code> is installed.
      </span>
    ),
  },
  {
    test: (m) => /ollama|connection refused|localhost:11434/i.test(m),
    title: "Ollama not running",
    body: (
      <span>
        Start Ollama with{" "}
        <code className="bg-white/30 px-1 rounded text-xs">ollama serve</code>{" "}
        and pull a model:{" "}
        <code className="bg-white/30 px-1 rounded text-xs">ollama pull qwen2.5:7b-instruct</code>
      </span>
    ),
  },
];

function matchHints(stages: StageProgress[], runError?: string): Hint[] {
  const allMessages = [
    runError ?? "",
    ...stages.map((s) => s.message ?? ""),
  ].join(" ");
  return KNOWN_HINTS.filter((h) => h.test(allMessages));
}

function StageIcon({ status }: { status: StageProgress["status"] | "pending" }) {
  if (status === "succeeded") return <CheckCircle2 className="w-5 h-5 text-green-500 fill-green-100" />;
  if (status === "failed") return <XCircle className="w-5 h-5 text-red-500 fill-red-100" />;
  if (status === "started") return <Loader2 className="w-5 h-5 text-blue-500 animate-spin" />;
  if (status === "skipped") return <SkipForward className="w-5 h-5 text-gray-400" />;
  // pending — hollow circle
  return <div className="w-5 h-5 rounded-full border-2 border-gray-300 bg-white" />;
}

function MetricBadge({ label, value }: { label: string; value: unknown }) {
  if (value == null || value === "") return null;
  const display =
    typeof value === "number"
      ? value < 1
        ? `${(value * 100).toFixed(1)}%`
        : value.toFixed(2)
      : String(value);
  return (
    <Badge variant="outline" className="text-xs font-mono">
      {label}: {display}
    </Badge>
  );
}

// ─── Model info extraction ──────────────────────────────────────────────────
interface ModelInfo {
  role: string;
  provider: string;
  model: string;
  note?: string;
}

function extractModels(stages: StageProgress[]): ModelInfo[] {
  const byName = new Map(stages.map((s) => [s.stageName, s]));
  const models: ModelInfo[] = [];

  const asr = byName.get("asr_transcribe");
  if (asr?.metrics) {
    models.push({
      role: "Transcription (ASR)",
      provider: String(asr.metrics.provider ?? "local"),
      model: String(asr.metrics.model_id ?? "faster-whisper"),
      note: asr.metrics.billed_minutes
        ? `${Number(asr.metrics.billed_minutes).toFixed(1)} min billed`
        : undefined,
    });
  }

  const stitch = byName.get("stitch_speakers");
  if (stitch?.metrics) {
    const used = stitch.metrics.diarization_used;
    models.push({
      role: "Speaker Diarization",
      provider: used ? "HuggingFace" : "—",
      model: used ? "pyannote/speaker-diarization-3.1" : "skipped (no HF token)",
      note: used ? `${stitch.metrics.speaker_count} speaker(s)` : undefined,
    });
  }

  const emb = byName.get("embeddings_compute");
  if (emb?.metrics) {
    models.push({
      role: "Embeddings",
      provider: "local (sentence-transformers)",
      model: String(emb.metrics.model_id ?? "all-MiniLM-L6-v2"),
      note: emb.metrics.dims ? `${emb.metrics.dims}d` : undefined,
    });
  }

  const safety = byName.get("safety_moderation");
  if (safety?.metrics) {
    const enabled = safety.metrics.safety_enabled;
    models.push({
      role: "Safety / Moderation",
      provider: String(safety.metrics.provider ?? "stub"),
      model: enabled ? "openai/omni-moderation" : "stub (disabled)",
    });
  }

  const insights = byName.get("llm_insights");
  if (insights?.metrics) {
    models.push({
      role: "LLM Insights",
      provider: insights.metrics.llm_provider ? String(insights.metrics.llm_provider) : "local (Ollama)",
      model: insights.metrics.llm_model
        ? String(insights.metrics.llm_model)
        : "deepseek-r1:1.5b",
      note: insights.metrics.input_tokens
        ? `${insights.metrics.input_tokens} in / ${insights.metrics.output_tokens ?? "?"} out tokens`
        : undefined,
    });
  }

  // RAG chat embedding (same model as compute step)
  const vecIdx = byName.get("build_vector_index");
  if (vecIdx?.metrics && !emb?.metrics) {
    models.push({
      role: "RAG Embeddings",
      provider: "local",
      model: String(vecIdx.metrics.model_id ?? "all-MiniLM-L6-v2"),
    });
  }

  return models;
}

function ModelsUsedCard({ stages }: { stages: StageProgress[] }) {
  const models = extractModels(stages);
  if (models.length === 0) return null;
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-base flex items-center gap-2">
          <Cpu className="w-4 h-4 text-purple-500" />
          Models Used
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="divide-y">
          {models.map((m) => (
            <div key={m.role} className="py-2 first:pt-0 last:pb-0 grid grid-cols-[140px_1fr] gap-2 items-start">
              <span className="text-xs font-medium text-muted-foreground">{m.role}</span>
              <div>
                <span className="text-sm font-mono font-medium text-gray-800">{m.model}</span>
                <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                  <Badge variant="outline" className="text-xs px-1.5 py-0 h-4">{m.provider}</Badge>
                  {m.note && (
                    <span className="text-xs text-muted-foreground">{m.note}</span>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}


interface Props {
  runId: string;
  run: Run;
  stages: StageProgress[];
}

export function ProgressTab({ run, stages }: Props) {
  const stageMap = new Map(stages.map((s) => [s.stageName, s]));
  const hints = matchHints(stages, run.error_message ?? undefined);
  const isFailed = run.status === "failed";
  const isCancelled = run.status === "cancelled";
  const isCancelling = run.status === "cancelling";
  const isRunning = run.status === "running" || run.status === "queued";

  return (
    <div className="space-y-4">
      {/* ── Cancelling banner ── */}
      {isCancelling && (
        <div className="rounded-lg border border-orange-300 bg-orange-50 p-3 flex items-start gap-2 text-sm">
          <Loader2 className="w-4 h-4 text-orange-500 mt-0.5 shrink-0 animate-spin" />
          <span className="text-orange-800">
            Cancellation requested — waiting for the worker to finish the current stage…
          </span>
        </div>
      )}

      {/* ── Cancelled banner ── */}
      {isCancelled && (
        <div className="rounded-lg border border-gray-300 bg-gray-50 p-3 flex items-start gap-2 text-sm">
          <XCircle className="w-4 h-4 text-gray-500 mt-0.5 shrink-0" />
          <span className="text-gray-700">
            This run was cancelled.{" "}
            <Link href="/" className="underline font-medium text-gray-800">
              Start a new run →
            </Link>
          </span>
        </div>
      )}

      {/* ── Error banner ── */}
      {isFailed && (
        <div className="rounded-lg border border-red-300 bg-red-50 p-4 space-y-3">
          <div className="flex items-start gap-2">
            <XCircle className="w-5 h-5 text-red-500 mt-0.5 shrink-0" />
            <div className="flex-1">
              <p className="font-semibold text-red-800 text-sm">Run failed</p>
              {run.error_message && (
                <p className="text-xs text-red-700 mt-1 font-mono whitespace-pre-wrap break-all">
                  {run.error_message}
                </p>
              )}
            </div>
          </div>

          {/* Actionable hints */}
          {hints.length > 0 && (
            <div className="space-y-2 pt-1 border-t border-red-200">
              {hints.map((h, i) => (
                <div key={i} className="flex items-start gap-2 text-sm text-red-900">
                  <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 shrink-0" />
                  <div>
                    <p className="font-medium">{h.title}</p>
                    <p className="text-xs text-red-700 mt-0.5">{h.body}</p>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="pt-1">
            <Link href="/settings">
              <Button variant="outline" size="sm" className="text-red-700 border-red-300 hover:bg-red-100">
                <ExternalLink className="w-3 h-3 mr-1" />
                Open Settings
              </Button>
            </Link>
          </div>
        </div>
      )}

      {/* ── Diarization warning (even on success if HF token missing) ── */}
      {!isFailed && stages.some((s) => s.stageName === "stitch_speakers" && s.status === "skipped") && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 flex items-start gap-2 text-sm">
          <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 shrink-0" />
          <span className="text-amber-800">
            Speaker diarization was skipped (no HuggingFace token).{" "}
            <Link href="/settings" className="underline font-medium">
              Add HF token in Settings
            </Link>{" "}
            to enable speaker labels.
          </span>
        </div>
      )}

      {/* ── Run Summary ── */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-base">Run Summary</CardTitle>
        </CardHeader>
        <CardContent>
          <dl className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div>
              <dt className="text-xs text-muted-foreground">Status</dt>
              <dd className={`font-medium capitalize ${
                isFailed ? "text-red-600"
                : isRunning ? "text-blue-600"
                : isCancelling ? "text-orange-600"
                : isCancelled ? "text-gray-500"
                : "text-green-600"
              }`}>
                {run.status}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Profile</dt>
              <dd className="font-medium">{run.profile_id}</dd>
            </div>
            {run.duration_sec != null && (
              <div>
                <dt className="text-xs text-muted-foreground">Duration</dt>
                <dd className="font-medium font-mono">{run.duration_sec.toFixed(1)}s</dd>
              </div>
            )}
            {run.cost_usd_actual != null && (
              <div>
                <dt className="text-xs text-muted-foreground">Cost</dt>
                <dd className="font-medium font-mono">${run.cost_usd_actual.toFixed(4)}</dd>
              </div>
            )}
          </dl>
        </CardContent>
      </Card>

      {/* ── Stage Timeline ── */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-base">Stage Timeline</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="space-y-0">
            {STAGE_ORDER.map((stageName, idx) => {
              const stage = stageMap.get(stageName);
              const label = STAGE_LABELS[stageName] || stageName;
              const status = stage?.status ?? ("pending" as const);
              const isLast = idx === STAGE_ORDER.length - 1;

              return (
                <div key={stageName} className="flex gap-3">
                  {/* Icon column with connecting line */}
                  <div className="flex flex-col items-center">
                    <div className="mt-1">
                      <StageIcon status={status} />
                    </div>
                    {!isLast && (
                      <div className={`w-0.5 flex-1 my-0.5 min-h-[12px] ${
                        status === "succeeded" ? "bg-green-300" : "bg-gray-200"
                      }`} />
                    )}
                  </div>
                  <div className="flex-1 min-w-0 pb-3">
                    <div className="flex items-center gap-2 flex-wrap pt-1">
                      <span
                        className={`text-sm font-medium ${
                          status === "succeeded"
                            ? "text-green-700"
                            : status === "failed"
                            ? "text-red-600"
                            : status === "started"
                            ? "text-blue-700"
                            : status === "skipped"
                            ? "text-gray-400"
                            : "text-gray-400"
                        }`}
                      >
                        {label}
                      </span>
                      {stage?.durationSec != null && stage.durationSec > 0 && (
                        <Badge variant="outline" className="text-xs font-mono text-gray-500">
                          <Clock className="w-2.5 h-2.5 mr-1" />
                          {stage.durationSec.toFixed(1)}s
                        </Badge>
                      )}
                      {stage?.costUsd != null && stage.costUsd > 0 && (
                        <Badge variant="secondary" className="text-xs font-mono">
                          ${stage.costUsd.toFixed(4)}
                        </Badge>
                      )}
                    </div>
                    {stage?.message && (
                      <p
                        className={`text-xs mt-0.5 ${
                          status === "failed"
                            ? "text-red-600 font-mono whitespace-pre-wrap break-all"
                            : "text-muted-foreground"
                        }`}
                      >
                        {stage.message}
                      </p>
                    )}
                    {stage?.metrics && (
                      <div className="flex flex-wrap gap-1 mt-1">
                        {Object.entries(stage.metrics).map(([k, v]) => (
                          <MetricBadge key={k} label={k} value={v} />
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}


            {/* Extra stages not in our known list */}
            {stages
              .filter((s) => !STAGE_ORDER.includes(s.stageName))
              .map((s) => (
                <div key={s.stageName} className="flex gap-3">
                  <div className="flex flex-col items-center">
                    <div className="mt-1"><StageIcon status={s.status} /></div>
                  </div>
                  <div className="min-w-0 pb-3 pt-1">
                    <span className="text-sm font-medium">{s.stageName}</span>
                    {s.message && (
                      <p className={`text-xs mt-0.5 ${s.status === "failed" ? "text-red-600 font-mono" : "text-muted-foreground"}`}>
                        {s.message}
                      </p>
                    )}
                  </div>
                </div>
              ))}
          </div>
        </CardContent>
      </Card>

      {/* ── Models Used (shown for completed runs with stage data) ── */}
      {stages.length > 0 && <ModelsUsedCard stages={stages} />}

      {/* ── Live log note for running / cancelling jobs ── */}
      {(isRunning || isCancelling) && (
        <p className="text-xs text-center text-muted-foreground">
          {isCancelling
            ? "Waiting for cancellation to complete…"
            : "Pipeline running — stages update in real-time via SSE"}
        </p>
      )}
    </div>
  );
}
