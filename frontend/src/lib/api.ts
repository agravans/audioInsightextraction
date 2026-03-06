/**
 * API client for the Audio Intelligence Studio backend.
 */

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

// ──────────────────────────────────────────────────────────────────────────────
// Core types
// ──────────────────────────────────────────────────────────────────────────────

export type RunStatus =
  | "queued"
  | "running"
  | "cancelling"   // transient: cancel_requested=True, worker not yet stopped
  | "succeeded"
  | "failed"
  | "cancelled";

export interface Run {
  id: string;
  status: RunStatus;
  profile_id: string;
  source_url?: string;
  source_file?: string;
  audio_title?: string;
  audio_duration_sec?: number;
  created_at: string;
  started_at?: string;
  finished_at?: string;
  duration_sec?: number;
  cost_usd_estimate?: number;
  cost_usd_actual?: number;
  error_message?: string;
  resolved_config?: Record<string, unknown>;
}

export interface StageEventOut {
  id: string;
  run_id: string;
  stage_name: string;
  status: "started" | "succeeded" | "failed" | "skipped";
  message?: string;
  started_at?: string;
  finished_at?: string;
  duration_sec?: number;
  metrics?: Record<string, unknown>;
  cost_usd?: number;
  seq: number;
}

export interface Artifact {
  id: string;
  run_id: string;
  artifact_type: string;
  filename: string;
  mime_type?: string;
  size_bytes?: number;
  created_at: string;
}

export interface Utterance {
  utt_id: string;
  t0: number;
  t1: number;
  speaker: string;
  text: string;
  topic_id?: number;
  topic_label?: string;
  sentiment_score?: number;
  has_safety_flag?: boolean;
  word_count?: number;
}

export interface TranscriptResponse {
  run_id: string;
  utterances: Utterance[];
  /** backend field name */
  total_count: number;
  page: number;
  page_size: number;
  has_more: boolean;
}

export interface TopicOut {
  topic_id: string;
  label: string;
  keywords: string[];
  utterance_count: number;
  first_t: number;
  last_t: number;
}

export interface TopicWindowOut {
  window_id: string;
  t0: number;
  t1: number;
  /** topic_id -> utterance count in this window */
  topics: Record<string, number>;
}

export interface HighlightOut {
  highlight_id: string;
  t0: number;
  t1: number;
  score_total: number;
  score_components: {
    turn_rate?: number;
    novelty?: number;
    sentiment_spike?: number;
    safety?: number;
  };
  reason: string;
  snippet_path?: string;
  snippet_pending?: boolean;
  speaker?: string;
  text_preview?: string;
}

export interface SpeakerMetrics {
  speaker_id: string;
  talk_time_sec: number;
  utterance_count: number;
  avg_utterance_sec: number;
  turn_count: number;
}

export interface VadMetrics {
  audio_minutes_raw?: number;
  audio_minutes_after_vad?: number;
  percent_saved?: number;
  num_segments?: number;
  avg_segment_sec?: number;
  p95_segment_sec?: number;
}

export interface CostBreakdownItem {
  stage: string;
  cost_usd: number;
  billed_units?: number;
  billed_unit_type?: string;
  duration_sec?: number;
}

export interface InsightsResponse {
  run_id: string;
  topics: TopicOut[];
  topic_windows: TopicWindowOut[];
  highlights: HighlightOut[];
  speakers: SpeakerMetrics[];
  vad_metrics?: VadMetrics;
  cost_breakdown: CostBreakdownItem[];
  total_cost_usd: number;
  total_duration_sec: number;
  llm_summary?: string;
}

export interface ModerationCategories {
  hate: number;
  hate_threatening: number;
  harassment: number;
  harassment_threatening: number;
  self_harm: number;
  sexual: number;
  sexual_minors: number;
  violence: number;
  violence_graphic: number;
}

export interface SafetyFlagOut {
  utt_id: string;
  t0: number;
  t1: number;
  categories: ModerationCategories;
  max_score: number;
  provider: string;
  model_id: string;
}

export interface SafetyResponse {
  run_id: string;
  flags: SafetyFlagOut[];
  total_flagged: number;
  provider: string;
  safety_disabled: boolean;
  safety_disabled_reason?: string;
}

export interface ApiKeyStatus {
  provider: string;
  status: "missing" | "saved" | "validated" | "error";
  last_validated_at?: string;
  error_message?: string;
}

export interface ChatCitation {
  utt_id: string;
  t0: number;
  t1: number;
  speaker: string;
  text: string;
}

export interface ChatResponse {
  answer: string;
  citations: ChatCitation[];
  model_used: string;
  tokens_used?: number;
  cost_usd?: number;
}

export interface ApproachProfile {
  id: string;
  label: string;
  description: string;
  icon: string;
  color: string;
  providers: Record<string, string>;
  estimated_cost_note: string;
}

export interface ModelEntry {
  id: string;
  task: string;
  provider: string;
  label: string;
  description?: string;
  requires_key?: string;
}

export interface ConfigsResponse {
  profiles: ApproachProfile[];
  models: ModelEntry[];
  pricing_version: string;
}

// ──────────────────────────────────────────────────────────────────────────────
// HTTP helper
// ──────────────────────────────────────────────────────────────────────────────

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...options?.headers },
    ...options,
  });
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      detail = await res.text();
    }
    throw new Error(`API error ${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

// ──────────────────────────────────────────────────────────────────────────────
// Runs API
// ──────────────────────────────────────────────────────────────────────────────

export async function createRun(params: {
  source_url?: string;
  profile_id: string;
  overrides?: Record<string, unknown>;
}): Promise<Run> {
  return apiFetch<Run>("/runs", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function uploadAndCreateRun(
  file: File,
  profileId: string,
): Promise<Run> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("profile_id", profileId);
  const res = await fetch(`${API_BASE}/runs/upload`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(`Upload error ${res.status}: ${body.detail || ""}`);
  }
  return res.json() as Promise<Run>;
}

export async function listRuns(): Promise<Run[]> {
  return apiFetch<Run[]>("/runs");
}

export async function getRun(runId: string): Promise<Run> {
  return apiFetch<Run>(`/runs/${runId}`);
}

export async function cancelRun(runId: string): Promise<void> {
  await apiFetch<void>(`/runs/${runId}/cancel`, { method: "POST" });
}

export async function getRunStages(runId: string): Promise<StageEventOut[]> {
  // Backend exposes historical stage events at /events (same path used by SSE, but JSON when not streaming)
  return apiFetch<StageEventOut[]>(`/runs/${runId}/events`);
}

export async function getRunConfig(
  runId: string,
): Promise<Record<string, unknown>> {
  return apiFetch<Record<string, unknown>>(`/runs/${runId}/config`);
}

export async function getTranscript(
  runId: string,
): Promise<TranscriptResponse> {
  return apiFetch<TranscriptResponse>(`/runs/${runId}/transcript`);
}

export async function getInsights(runId: string): Promise<InsightsResponse> {
  return apiFetch<InsightsResponse>(`/runs/${runId}/insights`);
}

export async function getSafety(runId: string): Promise<SafetyResponse> {
  return apiFetch<SafetyResponse>(`/runs/${runId}/safety`);
}

export async function listArtifacts(runId: string): Promise<Artifact[]> {
  return apiFetch<Artifact[]>(`/runs/${runId}/artifacts`);
}

export function getArtifactStreamUrl(
  runId: string,
  artifactId: string,
): string {
  return `${API_BASE}/runs/${runId}/artifact/${artifactId}`;
}

export async function chatWithRun(
  runId: string,
  query: string,
  timeFilterStart?: number,
  timeFilterEnd?: number,
): Promise<ChatResponse> {
  // Backend ChatRequest uses field name "message" (not "query")
  return apiFetch<ChatResponse>(`/runs/${runId}/chat`, {
    method: "POST",
    body: JSON.stringify({
      message: query,
      retrieval_params: (timeFilterStart != null || timeFilterEnd != null)
        ? { time_range: [timeFilterStart ?? 0, timeFilterEnd ?? 99999] }
        : undefined,
    }),
  });
}

// ──────────────────────────────────────────────────────────────────────────────
// API Keys
// ──────────────────────────────────────────────────────────────────────────────

export async function saveApiKey(
  provider: string,
  key: string,
): Promise<ApiKeyStatus> {
  return apiFetch<ApiKeyStatus>("/keys", {
    method: "POST",
    body: JSON.stringify({ provider, key }),
  });
}

export async function listApiKeys(): Promise<ApiKeyStatus[]> {
  return apiFetch<ApiKeyStatus[]>("/keys");
}

export async function deleteApiKey(provider: string): Promise<void> {
  await apiFetch<void>(`/keys/${provider}`, { method: "DELETE" });
}

export async function validateApiKey(
  provider: string,
  key: string,
): Promise<ApiKeyStatus> {
  return apiFetch<ApiKeyStatus>("/keys/validate", {
    method: "POST",
    body: JSON.stringify({ provider, key }),
  });
}

// ──────────────────────────────────────────────────────────────────────────────
// Configs
// ──────────────────────────────────────────────────────────────────────────────

export async function getConfigs(): Promise<ConfigsResponse> {
  return apiFetch<ConfigsResponse>("/configs");
}

// ──────────────────────────────────────────────────────────────────────────────
// SSE helpers
// ──────────────────────────────────────────────────────────────────────────────

export function getRunSSEUrl(runId: string): string {
  return `${API_BASE}/runs/${runId}/events/stream`;
}

export function formatDuration(sec: number): string {
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}m ${s}s`;
}

export function formatCost(usd: number): string {
  if (usd === 0) return "$0.00";
  if (usd < 0.001) return "<$0.001";
  return `$${usd.toFixed(4)}`;
}

export function formatTimestamp(sec: number): string {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${m}:${String(s).padStart(2, "0")}`;
}
