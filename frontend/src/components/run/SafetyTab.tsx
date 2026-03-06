"use client";

import { Loader2, ShieldAlert, ShieldCheck, ShieldOff } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useSafety } from "@/lib/hooks";
import { formatTimestamp, ModerationCategories } from "@/lib/api";

interface Props {
  runId: string;
  enabled: boolean;
}

function CategoryBar({ label, value }: { label: string; value: number }) {
  const pct = Math.min(value * 100, 100);
  const color =
    pct > 50 ? "bg-red-500" : pct > 20 ? "bg-orange-400" : "bg-green-400";
  return (
    <div className="flex items-center gap-2">
      <span className="text-xs w-28 shrink-0 text-muted-foreground truncate">{label}</span>
      <div className="flex-1 h-2 bg-gray-100 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono w-12 text-right">{(value * 100).toFixed(1)}%</span>
    </div>
  );
}

export function SafetyTab({ runId, enabled }: Props) {
  const { data, loading, error } = useSafety(runId, enabled);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
      </div>
    );
  }
  if (error) return <p className="text-red-500 text-center py-12">{error}</p>;
  if (!data) return null;

  if (data.safety_disabled) {
    return (
      <Card>
        <CardContent className="py-16 text-center">
          <ShieldOff className="w-12 h-12 mx-auto mb-3 text-gray-300" />
          <p className="font-medium text-lg text-muted-foreground">Safety Disabled</p>
          {data.safety_disabled_reason && (
            <p className="text-sm text-muted-foreground mt-1">
              {data.safety_disabled_reason}
            </p>
          )}
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      {/* Summary */}
      <Card>
        <CardContent className="py-4">
          <div className="flex items-center gap-4">
            {data.total_flagged === 0 ? (
              <ShieldCheck className="w-8 h-8 text-green-500" />
            ) : (
              <ShieldAlert className="w-8 h-8 text-red-500" />
            )}
            <div>
              <p className="font-semibold text-lg">
                {data.total_flagged === 0
                  ? "No safety issues found"
                  : `${data.total_flagged} utterance${data.total_flagged > 1 ? "s" : ""} flagged`}
              </p>
              <p className="text-sm text-muted-foreground">
                Provider: {data.provider}
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Flags */}
      {data.flags.length > 0 && (
        <div className="space-y-3">
          {data.flags.map((flag) => (
            <Card
              key={flag.utt_id}
              className="border-red-200 bg-red-50"
            >
              <CardContent className="py-4 px-5">
                <div className="flex items-center gap-2 mb-2">
                  <ShieldAlert className="w-4 h-4 text-red-500" />
                  <span className="text-xs font-mono text-muted-foreground">
                    {formatTimestamp(flag.t0)} – {formatTimestamp(flag.t1)}
                  </span>
                  <Badge className="bg-red-500 text-white text-xs">
                    max: {(flag.max_score * 100).toFixed(1)}%
                  </Badge>
                </div>
                <div className="space-y-1.5">
                  {Object.entries(flag.categories as unknown as ModerationCategories).map(([k, v]) => (
                    <CategoryBar
                      key={k}
                      label={k.replace(/_/g, " ")}
                      value={v as number}
                    />
                  ))}
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
