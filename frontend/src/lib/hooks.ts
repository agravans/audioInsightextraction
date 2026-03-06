/**
 * Custom hooks for run state management and SSE progress.
 */
"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelRun,
  chatWithRun,
  ChatResponse,
  getInsights,
  getRun,
  getSafety,
  getTranscript,
  InsightsResponse,
  Run,
  RunStatus,
  SafetyResponse,
  StageEventOut,
  TranscriptResponse,
  getRunSSEUrl,
} from "./api";

// ──────────────────────────────────────────────────────────────────────────────
// SSE progress hook
// ──────────────────────────────────────────────────────────────────────────────

export interface StageProgress {
  stageName: string;
  status: "started" | "succeeded" | "failed" | "skipped";
  message?: string;
  metrics?: Record<string, unknown>;
  costUsd?: number;
  durationSec?: number;
  seq: number;
}

export function useRunProgress(runId: string | null) {
  const [stages, setStages] = useState<StageProgress[]>([]);
  const [runStatus, setRunStatus] = useState<RunStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId) return;

    const es = new EventSource(getRunSSEUrl(runId));
    esRef.current = es;

    es.addEventListener("stage_start", (e) => {
      const data = JSON.parse(e.data);
      setStages((prev) => {
        const existing = prev.findIndex((s) => s.stageName === data.stage_name);
        const updated: StageProgress = {
          stageName: data.stage_name,
          status: "started",
          message: data.message,
          seq: data.seq,
        };
        if (existing >= 0) {
          const next = [...prev];
          next[existing] = updated;
          return next;
        }
        return [...prev, updated];
      });
    });

    es.addEventListener("stage_end", (e) => {
      const data = JSON.parse(e.data);
      setStages((prev) => {
        const existing = prev.findIndex((s) => s.stageName === data.stage_name);
        const updated: StageProgress = {
          stageName: data.stage_name,
          status: data.status,
          message: data.message,
          metrics: data.metrics,
          costUsd: data.cost_usd,
          durationSec: data.duration_sec,
          seq: data.seq,
        };
        if (existing >= 0) {
          const next = [...prev];
          next[existing] = updated;
          return next;
        }
        return [...prev, updated];
      });
    });

    es.addEventListener("run_status", (e) => {
      const data = JSON.parse(e.data);
      setRunStatus(data.status as RunStatus);
      if (data.status === "succeeded" || data.status === "failed" || data.status === "cancelled") {
        es.close();
      }
    });

    es.onerror = () => {
      setError("SSE connection lost");
      es.close();
    };

    return () => {
      es.close();
      esRef.current = null;
    };
  }, [runId]);

  const close = useCallback(() => {
    esRef.current?.close();
  }, []);

  return { stages, runStatus, error, close };
}

// ──────────────────────────────────────────────────────────────────────────────
// Run polling hook (for run list page)
// ──────────────────────────────────────────────────────────────────────────────

export function useRunPolling(
  runId: string | null,
  enabled = true,
  intervalMs = 3000,
) {
  const [run, setRun] = useState<Run | null>(null);
  const [loading, setLoading] = useState(false);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const fetch = useCallback(async () => {
    if (!runId) return;
    try {
      setLoading(true);
      const r = await getRun(runId);
      setRun(r);
      if (r.status === "succeeded" || r.status === "failed" || r.status === "cancelled") {
        if (timerRef.current) clearInterval(timerRef.current);
      }
    } catch (_e) {
      // ignore
    } finally {
      setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    if (!runId || !enabled) return;
    fetch();
    timerRef.current = setInterval(fetch, intervalMs);
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [runId, enabled, intervalMs, fetch]);

  return { run, loading, refresh: fetch };
}

// ──────────────────────────────────────────────────────────────────────────────
// Data fetch hooks
// ──────────────────────────────────────────────────────────────────────────────

export function useTranscript(runId: string | null, enabled = true) {
  const [data, setData] = useState<TranscriptResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId || !enabled) return;
    setLoading(true);
    getTranscript(runId)
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, [runId, enabled]);

  return { data, loading, error };
}

export function useInsights(runId: string | null, enabled = true) {
  const [data, setData] = useState<InsightsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId || !enabled) return;
    setLoading(true);
    getInsights(runId)
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, [runId, enabled]);

  return { data, loading, error };
}

export function useSafety(runId: string | null, enabled = true) {
  const [data, setData] = useState<SafetyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId || !enabled) return;
    setLoading(true);
    getSafety(runId)
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, [runId, enabled]);

  return { data, loading, error };
}

// ──────────────────────────────────────────────────────────────────────────────
// RAG chat hook
// ──────────────────────────────────────────────────────────────────────────────

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  citations?: ChatResponse["citations"];
  costUsd?: number;
  isLoading?: boolean;
}

export function useRagChat(runId: string | null) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const sendMessage = useCallback(
    async (
      query: string,
      timeFilterStart?: number,
      timeFilterEnd?: number,
    ) => {
      if (!runId || !query.trim()) return;
      setError(null);

      const userMsg: ChatMessage = { role: "user", content: query };
      const placeholderMsg: ChatMessage = {
        role: "assistant",
        content: "",
        isLoading: true,
      };

      setMessages((prev) => [...prev, userMsg, placeholderMsg]);
      setIsLoading(true);

      try {
        const resp = await chatWithRun(
          runId,
          query,
          timeFilterStart,
          timeFilterEnd,
        );
        setMessages((prev) => {
          const next = [...prev];
          next[next.length - 1] = {
            role: "assistant",
            content: resp.answer,
            citations: resp.citations,
            costUsd: resp.cost_usd,
            isLoading: false,
          };
          return next;
        });
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        setError(msg);
        setMessages((prev) => {
          const next = [...prev];
          next[next.length - 1] = {
            role: "assistant",
            content: `Error: ${msg}`,
            isLoading: false,
          };
          return next;
        });
      } finally {
        setIsLoading(false);
      }
    },
    [runId],
  );

  const clearMessages = useCallback(() => setMessages([]), []);

  return { messages, isLoading, error, sendMessage, clearMessages };
}
