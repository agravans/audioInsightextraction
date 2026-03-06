"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { use } from "react";
import { toast } from "sonner";
import {
  ArrowLeft,
  Loader2,
  CheckCircle2,
  XCircle,
  Clock,
  AlertTriangle,
  RefreshCw,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cancelRun, getRun, getRunStages, Run, StageEventOut, formatDuration, formatCost } from "@/lib/api";
import { useRunProgress, StageProgress } from "@/lib/hooks";
import { ProgressTab } from "@/components/run/ProgressTab";
import { TranscriptTab } from "@/components/run/TranscriptTab";
import { InsightsTab } from "@/components/run/InsightsTab";
import { SafetyTab } from "@/components/run/SafetyTab";
import { ChatTab } from "@/components/run/ChatTab";
import { ArtifactsTab } from "@/components/run/ArtifactsTab";

const STATUS_COLORS: Record<string, string> = {
  queued: "bg-yellow-100 text-yellow-800 border-yellow-200",
  running: "bg-blue-100 text-blue-800 border-blue-200",
  cancelling: "bg-orange-100 text-orange-800 border-orange-200",
  succeeded: "bg-green-100 text-green-800 border-green-200",
  failed: "bg-red-100 text-red-800 border-red-200",
  cancelled: "bg-gray-100 text-gray-800 border-gray-200",
};

export default function RunDetailPage({
  params,
}: {
  params: Promise<{ runId: string }>;
}) {
  const { runId } = use(params);
  const [run, setRun] = useState<Run | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState("progress");
  const [cancelling, setCancelling] = useState(false);
  // Historical stages loaded from DB for completed/failed/cancelled runs
  const [historicalStages, setHistoricalStages] = useState<StageProgress[]>([]);

  // Keep SSE open while the run is active OR cancelling (worker may not have stopped yet)
  const isActive = run?.status === "queued" || run?.status === "running" || run?.status === "cancelling";
  const isCancelling = run?.status === "cancelling";
  const isComplete = run?.status === "succeeded";

  const { stages: liveStages, runStatus } = useRunProgress(isActive ? runId : null);

  // For finished runs, use historical stages from the DB; for live runs use SSE stages
  const stages: StageProgress[] = isActive
    ? liveStages
    : (liveStages.length > 0 ? liveStages : historicalStages);

  useEffect(() => {
    loadRun();
  }, [runId]);

  // Load historical stage data from DB for runs that are already done
  useEffect(() => {
    if (!run) return;
    const isDone = run.status === "succeeded" || run.status === "failed" || run.status === "cancelled";
    if (!isDone) return;
    // Only fetch if we don't already have live SSE data for this run
    if (liveStages.length > 0) return;
    getRunStages(runId)
      .then((events: StageEventOut[]) => {
        const mapped: StageProgress[] = events.map((e) => ({
          stageName: e.stage_name,
          status: e.status as StageProgress["status"],
          message: e.message,
          metrics: e.metrics ?? undefined,
          costUsd: e.cost_usd ?? undefined,
          durationSec: e.duration_sec ?? undefined,
          seq: e.seq,
        }));
        setHistoricalStages(mapped);
      })
      .catch(() => { /* ignore */ });
  }, [run?.status, runId, liveStages.length]);

  // Update run when SSE status changes
  useEffect(() => {
    if (runStatus && runStatus !== run?.status) {
      setRun((prev) => (prev ? { ...prev, status: runStatus } : prev));
      if (runStatus === "succeeded") {
        loadRun(); // Reload to get final cost/duration
        toast.success("Analysis complete!");
      }
      if (runStatus === "failed") {
        loadRun();
        toast.error("Analysis failed");
      }
      if (runStatus === "cancelled") {
        loadRun(); // Reload so finished_at / duration_sec are fresh
        toast.info("Run cancelled");
      }
      // "cancelling" is transient — just reflect in badge, keep SSE open
    }
  }, [runStatus]);

  // Polling safety-net while cancelling: if SSE drops we still notice the final state
  useEffect(() => {
    if (!isCancelling) return;
    const id = setInterval(async () => {
      try {
        const r = await getRun(runId);
        setRun(r);
        if (r.status === "cancelled" || r.status === "failed" || r.status === "succeeded") {
          clearInterval(id);
          if (r.status === "cancelled") toast.info("Run cancelled");
        }
      } catch (_) { /* ignore */ }
    }, 3000);
    return () => clearInterval(id);
  }, [isCancelling, runId]);

  async function loadRun() {
    try {
      const r = await getRun(runId);
      setRun(r);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Failed to load run");
    } finally {
      setLoading(false);
    }
  }

  async function handleCancel() {
    setCancelling(true);
    try {
      await cancelRun(runId);
      toast.success("Cancellation requested");
      setTimeout(loadRun, 1000);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Failed to cancel");
    } finally {
      setCancelling(false);
    }
  }

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
      </div>
    );
  }

  if (!run) {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center gap-4">
        <XCircle className="w-12 h-12 text-red-400" />
        <p className="text-lg font-medium">Run not found</p>
        <Link href="/">
          <Button variant="outline">Back to Home</Button>
        </Link>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="border-b bg-white sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 py-3">
          <div className="flex items-center gap-3">
            <Link href="/">
              <Button variant="ghost" size="sm">
                <ArrowLeft className="w-4 h-4" />
              </Button>
            </Link>

            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-mono text-sm text-muted-foreground">
                  {run.id.slice(0, 16)}…
                </span>
                <Badge className={`text-xs ${STATUS_COLORS[run.status] ?? "bg-gray-100 text-gray-800"}`}>
                  {(run.status === "running" || run.status === "cancelling") && (
                    <Loader2 className="w-3 h-3 mr-1 animate-spin" />
                  )}
                  {run.status === "succeeded" && (
                    <CheckCircle2 className="w-3 h-3 mr-1" />
                  )}
                  {run.status === "failed" && (
                    <XCircle className="w-3 h-3 mr-1" />
                  )}
                  {run.status === "cancelled" && (
                    <XCircle className="w-3 h-3 mr-1 text-gray-500" />
                  )}
                  {run.status}
                </Badge>
                <Badge variant="outline" className="text-xs">
                  Profile {run.profile_id}
                </Badge>
              </div>
              <p className="text-sm font-medium truncate mt-0.5">
                {run.audio_title || run.source_url || run.source_file || "—"}
              </p>
            </div>

            <div className="flex items-center gap-4 shrink-0">
              {run.duration_sec && (
                <div className="text-sm text-muted-foreground flex items-center gap-1">
                  <Clock className="w-4 h-4" />
                  {formatDuration(run.duration_sec)}
                </div>
              )}
              {run.cost_usd_actual != null && (
                <div className="text-sm text-muted-foreground font-mono">
                  {formatCost(run.cost_usd_actual)}
                </div>
              )}

              {isActive && (
                <Button
                  variant="destructive"
                  size="sm"
                  onClick={handleCancel}
                  disabled={cancelling}
                >
                  {cancelling ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    "Cancel"
                  )}
                </Button>
              )}

              <Button variant="ghost" size="sm" onClick={loadRun}>
                <RefreshCw className="w-4 h-4" />
              </Button>
            </div>
          </div>

          {run.error_message && (
            <div className="mt-2 text-sm text-red-600 flex items-start gap-1">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              {run.error_message}
            </div>
          )}
        </div>
      </header>

      {/* Tabs */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="mb-6">
            <TabsTrigger value="progress">Progress</TabsTrigger>
            <TabsTrigger value="transcript" disabled={!isComplete}>
              Transcript
            </TabsTrigger>
            <TabsTrigger value="insights" disabled={!isComplete}>
              Insights
            </TabsTrigger>
            <TabsTrigger value="safety" disabled={!isComplete}>
              Safety
            </TabsTrigger>
            <TabsTrigger value="chat" disabled={!isComplete}>
              Chat
            </TabsTrigger>
            <TabsTrigger value="artifacts" disabled={!isComplete}>
              Artifacts
            </TabsTrigger>
          </TabsList>

          <TabsContent value="progress">
            <ProgressTab runId={runId} run={run} stages={stages} />
          </TabsContent>

          <TabsContent value="transcript">
            <TranscriptTab runId={runId} enabled={isComplete} />
          </TabsContent>

          <TabsContent value="insights">
            <InsightsTab runId={runId} enabled={isComplete} />
          </TabsContent>

          <TabsContent value="safety">
            <SafetyTab runId={runId} enabled={isComplete} />
          </TabsContent>

          <TabsContent value="chat">
            <ChatTab runId={runId} enabled={isComplete} />
          </TabsContent>

          <TabsContent value="artifacts">
            <ArtifactsTab runId={runId} enabled={isComplete} />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
