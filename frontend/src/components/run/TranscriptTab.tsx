"use client";

import { useState, useMemo } from "react";
import { Search, Loader2, User } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { useTranscript } from "@/lib/hooks";
import { formatTimestamp } from "@/lib/api";

const SPEAKER_COLORS = [
  "bg-blue-100 text-blue-800",
  "bg-emerald-100 text-emerald-800",
  "bg-orange-100 text-orange-800",
  "bg-purple-100 text-purple-800",
  "bg-rose-100 text-rose-800",
  "bg-teal-100 text-teal-800",
];

interface Props {
  runId: string;
  enabled: boolean;
}

export function TranscriptTab({ runId, enabled }: Props) {
  const { data, loading, error } = useTranscript(runId, enabled);
  const [search, setSearch] = useState("");
  const [filterSpeaker, setFilterSpeaker] = useState<string | null>(null);

  // Derive unique speakers from utterances since the transcript endpoint doesn't return a speakers list
  const speakers = useMemo(() => {
    if (!data?.utterances) return [];
    const seen = new Set<string>();
    const result: string[] = [];
    for (const u of data.utterances) {
      if (u.speaker && !seen.has(u.speaker)) {
        seen.add(u.speaker);
        result.push(u.speaker);
      }
    }
    return result;
  }, [data?.utterances]);

  const speakerColorMap = useMemo(() => {
    const map = new Map<string, string>();
    speakers.forEach((s, i) => {
      map.set(s, SPEAKER_COLORS[i % SPEAKER_COLORS.length]);
    });
    return map;
  }, [speakers]);

  const filtered = useMemo(() => {
    if (!data?.utterances) return [];
    return data.utterances.filter((u) => {
      if (filterSpeaker && u.speaker !== filterSpeaker) return false;
      if (search && !u.text.toLowerCase().includes(search.toLowerCase())) return false;
      return true;
    });
  }, [data?.utterances, search, filterSpeaker]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
      </div>
    );
  }
  if (error) {
    return <p className="text-red-500 text-center py-12">{error}</p>;
  }
  if (!data) return null;

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex items-center gap-3 flex-wrap">
        <div className="relative flex-1 min-w-48">
          <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
          <Input
            placeholder="Search transcript…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-9"
          />
        </div>
        <div className="flex gap-1 flex-wrap">
          <Badge
            variant={filterSpeaker === null ? "default" : "outline"}
            className="cursor-pointer"
            onClick={() => setFilterSpeaker(null)}
          >
            All ({data.total_count})
          </Badge>
          {speakers.map((s) => (
            <Badge
              key={s}
              className={`cursor-pointer ${filterSpeaker === s ? speakerColorMap.get(s) : "bg-gray-100 text-gray-700"}`}
              onClick={() => setFilterSpeaker(filterSpeaker === s ? null : s)}
            >
              <User className="w-3 h-3 mr-1" />
              {s}
            </Badge>
          ))}
        </div>
      </div>

      <p className="text-xs text-muted-foreground">
        Showing {filtered.length} of {data.total_count} utterances
      </p>

      {/* Transcript */}
      <ScrollArea className="h-[60vh]">
        <div className="space-y-1 pr-2">
          {filtered.map((u) => (
            <div
              key={u.utt_id}
              id={`utt-${u.utt_id}`}
              className="flex gap-3 py-2 px-3 rounded-lg hover:bg-gray-50 group"
            >
              <div className="shrink-0 text-right w-16">
                <span className="text-xs font-mono text-muted-foreground">
                  {formatTimestamp(u.t0)}
                </span>
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-0.5">
                  <Badge
                    className={`text-xs px-1.5 py-0 ${speakerColorMap.get(u.speaker) || "bg-gray-100 text-gray-700"}`}
                  >
                    {u.speaker}
                  </Badge>
                  {u.topic_label && (
                    <span className="text-xs text-muted-foreground">
                      #{u.topic_label}
                    </span>
                  )}
                  {u.has_safety_flag && (
                    <span className="text-xs text-red-500">⚠</span>
                  )}
                </div>
                <p
                  className="text-sm leading-relaxed"
                  dangerouslySetInnerHTML={{
                    __html: search
                      ? u.text.replace(
                          new RegExp(`(${escapeRegex(search)})`, "gi"),
                          '<mark class="bg-yellow-200">$1</mark>',
                        )
                      : u.text,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </ScrollArea>
    </div>
  );
}

function escapeRegex(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
