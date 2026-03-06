"use client";

import { Loader2, TrendingUp, Star, Users, Zap } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useInsights } from "@/lib/hooks";
import { formatTimestamp, formatCost, formatDuration } from "@/lib/api";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  Legend,
  PieChart,
  Pie,
  Cell,
} from "recharts";

const CHART_COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"];

interface Props {
  runId: string;
  enabled: boolean;
}

export function InsightsTab({ runId, enabled }: Props) {
  const { data, loading, error } = useInsights(runId, enabled);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <Loader2 className="w-8 h-8 animate-spin text-blue-500" />
      </div>
    );
  }
  if (error) return <p className="text-red-500 text-center py-12">{error}</p>;
  if (!data) return null;

  // Build topic trend data — windows use w.topics (topic_id -> count)
  const trendData = data.topic_windows.map((w) => ({
    label: formatTimestamp(w.t0),
    ...Object.fromEntries(
      data.topics
        .slice(0, 5)
        .map((t) => [t.label.slice(0, 20), w.topics[String(t.topic_id)] ?? 0])
    ),
  }));

  const topicPieData = data.topics.map((t, i) => ({
    name: t.label.slice(0, 25),
    value: t.utterance_count,
    color: CHART_COLORS[i % CHART_COLORS.length],
  }));

  // Compute speaking ratio from talk_time_sec
  const totalTalkTime = data.speakers.reduce((s, sp) => s + sp.talk_time_sec, 0) || 1;
  const speakerData = data.speakers.map((s) => ({
    name: s.speaker_id,
    talk_min: Math.round(s.talk_time_sec / 60 * 10) / 10,
    utterances: s.utterance_count,
    ratio: s.talk_time_sec / totalTalkTime,
  }));

  return (
    <div className="space-y-6">
      {/* LLM Summary */}
      {data.llm_summary && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-base flex items-center gap-2">
              <Zap className="w-4 h-4 text-yellow-500" />
              AI Summary
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-sm leading-relaxed text-muted-foreground">
              {data.llm_summary}
            </p>
          </CardContent>
        </Card>
      )}

      {/* VAD Metrics */}
      {data.vad_metrics && Object.keys(data.vad_metrics).length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-base">Audio Metrics</CardTitle>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
              {data.vad_metrics.audio_minutes_raw != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">Raw Audio</dt>
                  <dd className="font-mono font-medium">
                    {data.vad_metrics.audio_minutes_raw.toFixed(1)}m
                  </dd>
                </div>
              )}
              {data.vad_metrics.audio_minutes_after_vad != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">Billed Audio</dt>
                  <dd className="font-mono font-medium">
                    {data.vad_metrics.audio_minutes_after_vad.toFixed(1)}m
                  </dd>
                </div>
              )}
              {data.vad_metrics.percent_saved != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">Silence Removed</dt>
                  <dd className="font-mono font-medium text-green-600">
                    {data.vad_metrics.percent_saved.toFixed(1)}%
                  </dd>
                </div>
              )}
              {data.vad_metrics.num_segments != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">Segments</dt>
                  <dd className="font-mono font-medium">{data.vad_metrics.num_segments}</dd>
                </div>
              )}
              {data.vad_metrics.avg_segment_sec != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">Avg Segment</dt>
                  <dd className="font-mono font-medium">
                    {data.vad_metrics.avg_segment_sec.toFixed(1)}s
                  </dd>
                </div>
              )}
              {data.vad_metrics.p95_segment_sec != null && (
                <div>
                  <dt className="text-xs text-muted-foreground">p95 Segment</dt>
                  <dd className="font-mono font-medium">
                    {data.vad_metrics.p95_segment_sec.toFixed(1)}s
                  </dd>
                </div>
              )}
            </dl>
          </CardContent>
        </Card>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Topics Pie */}
        {topicPieData.length > 0 && (
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-base flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-blue-500" />
                Topic Distribution
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={topicPieData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={70}
                      label={({ name, percent }) =>
                        `${name} ${((percent ?? 0) * 100).toFixed(0)}%`
                      }
                      labelLine={false}
                      fontSize={11}
                    >
                      {topicPieData.map((entry, i) => (
                        <Cell key={i} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(v) => [`${v ?? 0} utterances`]} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="space-y-1 mt-2">
                {data.topics.slice(0, 6).map((t, i) => (
                  <div key={t.topic_id} className="flex items-center gap-2 text-xs">
                    <div
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ background: CHART_COLORS[i % CHART_COLORS.length] }}
                    />
                    <span className="truncate">{t.label}</span>
                    <span className="text-muted-foreground ml-auto">
                      {t.utterance_count} utts
                    </span>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        )}

        {/* Speaker Stats */}
        {speakerData.length > 0 && (
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-base flex items-center gap-2">
                <Users className="w-4 h-4 text-emerald-500" />
                Speaker Analytics
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={speakerData} layout="vertical" margin={{ left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={80} />
                    <Tooltip />
                    <Bar dataKey="utterances" fill="#3b82f6" name="Utterances" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="space-y-1 mt-2">
                {data.speakers.map((s) => (
                  <div key={s.speaker_id} className="flex justify-between text-xs">
                    <span className="font-medium">{s.speaker_id}</span>
                    <span className="text-muted-foreground">
                      {((s.talk_time_sec / totalTalkTime) * 100).toFixed(0)}% · {formatDuration(s.talk_time_sec)}
                    </span>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Topic trends */}
      {trendData.length > 1 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-base">Topic Trends Over Time</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trendData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Legend iconSize={10} wrapperStyle={{ fontSize: 11 }} />
                  {data.topics.slice(0, 5).map((t, i) => (
                    <Line
                      key={t.topic_id}
                      type="monotone"
                      dataKey={t.label.slice(0, 20)}
                      stroke={CHART_COLORS[i % CHART_COLORS.length]}
                      dot={false}
                      strokeWidth={2}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Highlights */}
      {data.highlights.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-base flex items-center gap-2">
              <Star className="w-4 h-4 text-yellow-500" />
              Highlights ({data.highlights.length})
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="space-y-3">
              {data.highlights.map((h) => (
                <div
                  key={h.highlight_id}
                  className="flex gap-3 p-3 rounded-lg bg-yellow-50 border border-yellow-200"
                >
                  <div className="shrink-0">
                    <Badge className="text-xs bg-yellow-500 text-white">
                      {(h.score_total * 100).toFixed(0)}
                    </Badge>
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-mono text-muted-foreground">
                        {formatTimestamp(h.t0)} – {formatTimestamp(h.t1)}
                      </span>
                      <Badge variant="outline" className="text-xs">
                        {h.speaker}
                      </Badge>
                    </div>
                    <p className="text-sm">{h.text_preview}</p>
                    {h.reason && (
                      <p className="text-xs text-muted-foreground mt-1">{h.reason}</p>
                    )}
                    <div className="flex gap-1 mt-1 flex-wrap">
                      {Object.entries(h.score_components).map(([k, v]) =>
                        v != null && (v as number) > 0 ? (
                          <Badge key={k} variant="outline" className="text-xs">
                            {k}: {((v as number) * 100).toFixed(0)}
                          </Badge>
                        ) : null
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Cost breakdown */}
      {data.cost_breakdown.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-base">Cost &amp; Duration Breakdown</CardTitle>
          </CardHeader>
          <CardContent>
            <table className="w-full text-sm">
              <thead>
                <tr className="text-xs text-muted-foreground border-b">
                  <th className="text-left py-1">Stage</th>
                  <th className="text-right">Units</th>
                  <th className="text-right">Duration</th>
                  <th className="text-right">Cost</th>
                </tr>
              </thead>
              <tbody>
                {data.cost_breakdown.map((item, i) => (
                  <tr key={i} className="border-b last:border-0">
                    <td className="py-1.5">{item.stage}</td>
                    <td className="text-right font-mono text-xs text-muted-foreground">
                      {item.billed_units != null
                        ? `${item.billed_units.toFixed(2)} ${item.billed_unit_type ?? ""}`
                        : "—"}
                    </td>
                    <td className="text-right font-mono text-xs text-muted-foreground">
                      {item.duration_sec != null ? formatDuration(item.duration_sec) : "—"}
                    </td>
                    <td className="text-right font-mono">{formatCost(item.cost_usd)}</td>
                  </tr>
                ))}
                <tr className="font-semibold">
                  <td colSpan={3} className="pt-2">Total</td>
                  <td className="text-right font-mono">
                    {formatCost(data.total_cost_usd)}
                  </td>
                </tr>
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
