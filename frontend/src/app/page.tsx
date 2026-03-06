"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { toast } from "sonner";
import {
  Mic2,
  Youtube,
  Upload,
  Play,
  Clock,
  DollarSign,
  CheckCircle2,
  XCircle,
  Loader2,
  Settings,
  RefreshCw,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import {
  createRun,
  listRuns,
  uploadAndCreateRun,
  getConfigs,
  Run,
  ApproachProfile,
  formatDuration,
  formatCost,
} from "@/lib/api";

const STATUS_COLORS: Record<string, string> = {
  queued: "bg-yellow-100 text-yellow-800",
  running: "bg-blue-100 text-blue-800",
  cancelling: "bg-orange-100 text-orange-800",
  succeeded: "bg-green-100 text-green-800",
  failed: "bg-red-100 text-red-800",
  cancelled: "bg-gray-100 text-gray-800",
};

const STATUS_ICONS: Record<string, React.ReactNode> = {
  queued: <Clock className="w-3 h-3" />,
  running: <Loader2 className="w-3 h-3 animate-spin" />,
  cancelling: <Loader2 className="w-3 h-3 animate-spin" />,
  succeeded: <CheckCircle2 className="w-3 h-3" />,
  failed: <XCircle className="w-3 h-3" />,
  cancelled: <XCircle className="w-3 h-3" />,
};

export default function HomePage() {
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [selectedProfile, setSelectedProfile] = useState("A");
  const [profiles, setProfiles] = useState<ApproachProfile[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [creating, setCreating] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [loadingRuns, setLoadingRuns] = useState(false);

  useEffect(() => {
    loadConfigs();
    loadRuns();
  }, []);

  // Poll runs every 5s
  useEffect(() => {
    const t = setInterval(loadRuns, 5000);
    return () => clearInterval(t);
  }, []);

  async function loadConfigs() {
    try {
      const configs = await getConfigs();
      setProfiles(configs.profiles);
    } catch (e) {
      console.error("Failed to load configs:", e);
    }
  }

  async function loadRuns() {
    setLoadingRuns(true);
    try {
      const list = await listRuns();
      setRuns(list.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()));
    } catch (e) {
      console.error("Failed to load runs:", e);
    } finally {
      setLoadingRuns(false);
    }
  }

  async function handleCreateFromUrl() {
    if (!youtubeUrl.trim()) {
      toast.error("Please enter a YouTube URL");
      return;
    }
    setCreating(true);
    try {
      const run = await createRun({
        source_url: youtubeUrl.trim(),
        profile_id: selectedProfile,
      });
      toast.success(`Run created: ${run.id.slice(0, 8)}…`);
      setYoutubeUrl("");
      setRuns((prev) => [run, ...prev]);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Failed to create run");
    } finally {
      setCreating(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const run = await uploadAndCreateRun(file, selectedProfile);
      toast.success(`Run created from ${file.name}`);
      setRuns((prev) => [run, ...prev]);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  const activeProfile = profiles.find((p) => p.id === selectedProfile);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-blue-50">
      {/* Header */}
      <header className="border-b bg-white/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Mic2 className="w-6 h-6 text-blue-600" />
            <span className="font-semibold text-lg">Audio Intelligence Studio</span>
          </div>
          <div className="flex gap-2">
            <Link href="/settings">
              <Button variant="ghost" size="sm">
                <Settings className="w-4 h-4 mr-1" />
                Settings
              </Button>
            </Link>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-8 space-y-8">
        {/* New Run Card */}
        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="text-xl">New Analysis Run</CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            {/* Profile selector */}
            <div>
              <Label className="text-sm font-medium mb-2 block">
                Approach Profile
              </Label>
              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-2">
                {profiles.map((p) => (
                  <button
                    key={p.id}
                    onClick={() => setSelectedProfile(p.id)}
                    className={`text-left p-3 rounded-lg border-2 transition-all ${
                      selectedProfile === p.id
                        ? "border-blue-500 bg-blue-50"
                        : "border-gray-200 hover:border-gray-300"
                    }`}
                  >
                    <div className="text-xl mb-1">{p.icon}</div>
                    <div className="font-medium text-sm">{p.label}</div>
                    <div className="text-xs text-muted-foreground mt-0.5">
                      {p.estimated_cost_note}
                    </div>
                  </button>
                ))}
              </div>
              {activeProfile && (
                <p className="text-sm text-muted-foreground mt-2">
                  {activeProfile.description}
                </p>
              )}
            </div>

            {/* YouTube URL input */}
            <div className="space-y-2">
              <Label htmlFor="yt-url" className="flex items-center gap-1">
                <Youtube className="w-4 h-4 text-red-500" />
                YouTube URL
              </Label>
              <div className="flex gap-2">
                <Input
                  id="yt-url"
                  placeholder="https://www.youtube.com/watch?v=..."
                  value={youtubeUrl}
                  onChange={(e) => setYoutubeUrl(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleCreateFromUrl()}
                />
                <Button
                  onClick={handleCreateFromUrl}
                  disabled={creating || !youtubeUrl.trim()}
                >
                  {creating ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                  <span className="ml-1">Analyze</span>
                </Button>
              </div>
            </div>

            {/* File upload */}
            <div className="relative">
              <div className="absolute inset-0 flex items-center">
                <span className="w-full border-t" />
              </div>
              <div className="relative flex justify-center text-xs uppercase">
                <span className="bg-white px-2 text-muted-foreground">or</span>
              </div>
            </div>

            <div>
              <Label
                htmlFor="audio-upload"
                className="flex items-center gap-1 mb-2"
              >
                <Upload className="w-4 h-4" />
                Upload Audio File
              </Label>
              <div className="flex items-center gap-2">
                <label
                  htmlFor="audio-upload"
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-md border-2 border-dashed cursor-pointer transition-colors ${
                    uploading
                      ? "opacity-50 cursor-not-allowed"
                      : "border-gray-300 hover:border-blue-400 hover:bg-blue-50"
                  }`}
                >
                  {uploading ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Upload className="w-4 h-4 text-gray-400" />
                  )}
                  <span className="text-sm text-muted-foreground">
                    {uploading ? "Uploading…" : "Choose MP3, WAV, M4A, FLAC…"}
                  </span>
                  <input
                    id="audio-upload"
                    type="file"
                    accept="audio/*,video/*"
                    className="hidden"
                    disabled={uploading}
                    onChange={handleFileUpload}
                  />
                </label>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Runs List */}
        <div>
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Recent Runs</h2>
            <Button
              variant="ghost"
              size="sm"
              onClick={loadRuns}
              disabled={loadingRuns}
            >
              <RefreshCw
                className={`w-4 h-4 mr-1 ${loadingRuns ? "animate-spin" : ""}`}
              />
              Refresh
            </Button>
          </div>

          {runs.length === 0 ? (
            <Card>
              <CardContent className="py-16 text-center text-muted-foreground">
                <Mic2 className="w-12 h-12 mx-auto mb-3 opacity-20" />
                <p>No runs yet. Start an analysis above.</p>
              </CardContent>
            </Card>
          ) : (
            <div className="space-y-2">
              {runs.map((run) => (
                <Link key={run.id} href={`/runs/${run.id}`}>
                  <Card className="hover:shadow-md transition-shadow cursor-pointer">
                    <CardContent className="py-4 px-5">
                      <div className="flex items-center justify-between">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2 mb-1">
                            <span className="font-mono text-xs text-muted-foreground">
                              {run.id.slice(0, 12)}…
                            </span>
                            <Badge
                              className={`text-xs px-1.5 py-0 flex items-center gap-0.5 ${STATUS_COLORS[run.status]}`}
                            >
                              {STATUS_ICONS[run.status]}
                              {run.status}
                            </Badge>
                            <Badge variant="outline" className="text-xs">
                              {run.profile_id}
                            </Badge>
                          </div>
                          <p className="text-sm font-medium truncate">
                            {run.audio_title ||
                              run.source_url ||
                              run.source_file ||
                              "—"}
                          </p>
                          {run.status === "running" && (
                            <Progress className="h-1 mt-2 w-48" value={undefined} />
                          )}
                        </div>
                        <div className="text-right text-xs text-muted-foreground ml-4 shrink-0">
                          {run.duration_sec && (
                            <div className="flex items-center gap-1 justify-end">
                              <Clock className="w-3 h-3" />
                              {formatDuration(run.duration_sec)}
                            </div>
                          )}
                          {run.cost_usd_actual != null && (
                            <div className="flex items-center gap-1 justify-end mt-0.5">
                              <DollarSign className="w-3 h-3" />
                              {formatCost(run.cost_usd_actual)}
                            </div>
                          )}
                          <div className="mt-1">
                            {new Date(run.created_at).toLocaleString()}
                          </div>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </Link>
              ))}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
