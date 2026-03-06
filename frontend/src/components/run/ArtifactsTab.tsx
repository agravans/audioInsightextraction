"use client";

import { useEffect, useState } from "react";
import { Loader2, Download, FileText, FileAudio, Database, File } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { listArtifacts, getArtifactStreamUrl, Artifact } from "@/lib/api";

interface Props {
  runId: string;
  enabled: boolean;
}

function ArtifactIcon({ mime }: { mime?: string }) {
  if (!mime) return <File className="w-4 h-4" />;
  if (mime.startsWith("audio/")) return <FileAudio className="w-4 h-4 text-blue-500" />;
  if (mime === "text/markdown" || mime === "text/plain") return <FileText className="w-4 h-4 text-gray-500" />;
  if (mime.includes("json") || mime.includes("csv")) return <Database className="w-4 h-4 text-green-500" />;
  return <File className="w-4 h-4 text-gray-400" />;
}

function formatBytes(bytes?: number): string {
  if (!bytes) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function ArtifactsTab({ runId, enabled }: Props) {
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) return;
    setLoading(true);
    listArtifacts(runId)
      .then(setArtifacts)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, [runId, enabled]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
      </div>
    );
  }
  if (error) return <p className="text-red-500 text-center py-12">{error}</p>;

  return (
    <div className="space-y-2">
      <p className="text-sm text-muted-foreground mb-4">
        {artifacts.length} artifact{artifacts.length !== 1 ? "s" : ""} generated
      </p>
      {artifacts.map((a) => (
        <Card key={a.id}>
          <CardContent className="py-3 px-4">
            <div className="flex items-center gap-3">
              <ArtifactIcon mime={a.mime_type} />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium truncate">{a.filename}</p>
                <div className="flex items-center gap-2 mt-0.5">
                  <Badge variant="outline" className="text-xs">
                    {a.artifact_type}
                  </Badge>
                  {a.mime_type && (
                    <span className="text-xs text-muted-foreground">{a.mime_type}</span>
                  )}
                  <span className="text-xs text-muted-foreground ml-auto">
                    {formatBytes(a.size_bytes)}
                  </span>
                </div>
              </div>
              <a
                href={getArtifactStreamUrl(runId, a.id)}
                download={a.filename}
                target="_blank"
                rel="noopener noreferrer"
              >
                <Button variant="ghost" size="sm">
                  <Download className="w-4 h-4" />
                </Button>
              </a>
            </div>
          </CardContent>
        </Card>
      ))}
    </div>
  );
}
