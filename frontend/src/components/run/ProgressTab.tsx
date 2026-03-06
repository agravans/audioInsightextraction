"use client";

import { CheckCircle2, XCircle, Loader2, Clock, SkipForward, AlertTriangle, ExternalLink } from "lucide-react";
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

function StageIcon({ status }: { status: StageProgress["status"] }) {
  if (status === "succeeded") return <CheckCircle2 className="w-5 h-5 text-green-500" />;
  if (status === "failed") return <XCircle className="w-5 h-5 text-red-500" />;
  if (status === "started") return <Loader2 className="w-5 h-5 text-blue-500 animate-spin" />;
  if (status === "skipped") return <SkipForward className="w-5 h-5 text-gray-400" />;
  return <div className="w-5 h-5 rounded-full border-2 border-gray-300" />;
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
          <div className="space-y-3">
            {STAGE_ORDER.map((stageName) => {
              const stage = stageMap.get(stageName);
              const label = STAGE_LABELS[stageName] || stageName;
              const status = stage?.status ?? ("pending" as StageProgress["status"]);

              return (
                <div key={stageName} className="flex items-start gap-3">
                  <div className="mt-0.5">
                    <StageIcon status={status} />
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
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
                <div key={s.stageName} className="flex items-start gap-3">
                  <div className="mt-0.5">
                    <StageIcon status={s.status} />
                  </div>
                  <div className="min-w-0">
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
