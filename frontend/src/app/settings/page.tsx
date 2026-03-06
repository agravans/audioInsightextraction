"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { toast } from "sonner";
import {
  ArrowLeft,
  Key,
  CheckCircle2,
  XCircle,
  Loader2,
  Eye,
  EyeOff,
  Trash2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import {
  saveApiKey,
  listApiKeys,
  deleteApiKey,
  validateApiKey,
  ApiKeyStatus,
} from "@/lib/api";

const PROVIDERS = [
  {
    id: "openai",
    label: "OpenAI",
    description: "GPT-4 insights, Whisper transcription, moderation API (Profiles B & C)",
    placeholder: "sk-...",
    docsUrl: "https://platform.openai.com/api-keys",
  },
  {
    id: "deepgram",
    label: "Deepgram",
    description: "Nova-2 cloud transcription — faster & cheaper than Whisper for long audio",
    placeholder: "Token ...",
    docsUrl: "https://console.deepgram.com/",
  },
  {
    id: "assemblyai",
    label: "AssemblyAI",
    description: "Best-in-class speaker diarization via API (Profile B & C)",
    placeholder: "Token ...",
    docsUrl: "https://www.assemblyai.com/app/account",
  },
  {
    id: "huggingface",
    label: "HuggingFace",
    description:
      "Required for local pyannote speaker diarization (Profile A). Accept the model license at huggingface.co/pyannote/speaker-diarization-3.1 first.",
    placeholder: "hf_...",
    docsUrl: "https://huggingface.co/settings/tokens",
    important: true,
  },
];

const STATUS_BADGE: Record<
  ApiKeyStatus["status"],
  { color: string; icon: React.ReactNode; label: string }
> = {
  missing: {
    color: "bg-gray-100 text-gray-600",
    icon: <XCircle className="w-3 h-3" />,
    label: "Not set",
  },
  saved: {
    color: "bg-yellow-100 text-yellow-700",
    icon: <Key className="w-3 h-3" />,
    label: "Saved",
  },
  validated: {
    color: "bg-green-100 text-green-700",
    icon: <CheckCircle2 className="w-3 h-3" />,
    label: "Validated",
  },
  error: {
    color: "bg-red-100 text-red-700",
    icon: <XCircle className="w-3 h-3" />,
    label: "Error",
  },
};

function ProviderKeyRow({
  provider,
  currentStatus,
  highlight,
  onSaved,
  onDeleted,
}: {
  provider: (typeof PROVIDERS)[number];
  currentStatus?: ApiKeyStatus;
  highlight?: boolean;
  onSaved: (s: ApiKeyStatus) => void;
  onDeleted: (p: string) => void;
}) {
  const [key, setKey] = useState("");
  const [show, setShow] = useState(false);
  const [saving, setSaving] = useState(false);
  const [validating, setValidating] = useState(false);

  const status = currentStatus?.status ?? "missing";
  const badge = STATUS_BADGE[status];

  async function handleSave() {
    if (!key.trim()) return;
    setSaving(true);
    try {
      const result = await saveApiKey(provider.id, key.trim());
      onSaved(result);
      setKey("");
      toast.success(`${provider.label} key saved`);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Failed to save key");
    } finally {
      setSaving(false);
    }
  }

  async function handleValidate() {
    if (!key.trim()) return;
    setValidating(true);
    try {
      const result = await validateApiKey(provider.id, key.trim());
      onSaved(result);
      if (result.status === "validated") {
        toast.success(`${provider.label} key validated ✓`);
      } else {
        toast.error(`Validation failed: ${result.error_message}`);
      }
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Validation error");
    } finally {
      setValidating(false);
    }
  }

  async function handleDelete() {
    try {
      await deleteApiKey(provider.id);
      onDeleted(provider.id);
      toast.success(`${provider.label} key removed`);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : "Failed to delete key");
    }
  }

  return (
    <Card className={highlight && status === "missing" ? "border-amber-400 bg-amber-50/50" : ""}>
      <CardContent className="py-4 px-5">
        <div className="flex items-start gap-4">
          <div className="flex-1">
            <div className="flex items-center gap-2 mb-1 flex-wrap">
              <h3 className="font-medium">{provider.label}</h3>
              <Badge className={`text-xs flex items-center gap-1 ${badge.color}`}>
                {badge.icon}
                {badge.label}
              </Badge>
              {highlight && status === "missing" && (
                <Badge className="text-xs bg-amber-100 text-amber-700">
                  Required for local diarization
                </Badge>
              )}
              {currentStatus?.error_message && (
                <span className="text-xs text-red-500">
                  {currentStatus.error_message}
                </span>
              )}
            </div>
            <p className="text-xs text-muted-foreground mb-1">
              {provider.description}
            </p>
            {"docsUrl" in provider && (
              <a
                href={(provider as { docsUrl?: string }).docsUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-blue-600 hover:underline mb-3 inline-block"
              >
                Get token →
              </a>
            )}
            <div className="flex gap-2">
              <div className="relative flex-1">
                <Input
                  type={show ? "text" : "password"}
                  placeholder={
                    status !== "missing"
                      ? "Enter new key to replace"
                      : provider.placeholder
                  }
                  value={key}
                  onChange={(e) => setKey(e.target.value)}
                  className="pr-10"
                />
                <button
                  type="button"
                  onClick={() => setShow(!show)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground"
                >
                  {show ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
              <Button
                onClick={handleValidate}
                disabled={validating || !key.trim()}
                variant="outline"
                size="sm"
              >
                {validating ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  "Test"
                )}
              </Button>
              <Button
                onClick={handleSave}
                disabled={saving || !key.trim()}
                size="sm"
              >
                {saving ? <Loader2 className="w-3 h-3 animate-spin" /> : "Save"}
              </Button>
            </div>
          </div>
          {status !== "missing" && (
            <Button
              variant="ghost"
              size="sm"
              onClick={handleDelete}
              className="text-red-400 hover:text-red-600 mt-6"
            >
              <Trash2 className="w-4 h-4" />
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  );
}

export default function SettingsPage() {
  const [keyStatuses, setKeyStatuses] = useState<Record<string, ApiKeyStatus>>({});
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    listApiKeys()
      .then((keys) => {
        const map: Record<string, ApiKeyStatus> = {};
        keys.forEach((k) => (map[k.provider] = k));
        setKeyStatuses(map);
      })
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  function handleSaved(status: ApiKeyStatus) {
    setKeyStatuses((prev) => ({ ...prev, [status.provider]: status }));
  }

  function handleDeleted(provider: string) {
    setKeyStatuses((prev) => {
      const next = { ...prev };
      delete next[provider];
      return next;
    });
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b bg-white sticky top-0 z-10">
        <div className="max-w-3xl mx-auto px-4 py-3 flex items-center gap-3">
          <Link href="/">
            <Button variant="ghost" size="sm">
              <ArrowLeft className="w-4 h-4" />
            </Button>
          </Link>
          <h1 className="font-semibold text-lg">Settings</h1>
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-4 py-8">
        <section>
          <div className="flex items-center gap-2 mb-4">
            <Key className="w-5 h-5 text-blue-600" />
            <h2 className="text-lg font-semibold">API Keys</h2>
          </div>
          <p className="text-sm text-muted-foreground mb-4">
            Keys are encrypted at rest with Fernet. Only required for API-based
            profiles.
          </p>

          {loading ? (
            <div className="flex justify-center py-12">
              <Loader2 className="w-6 h-6 animate-spin text-blue-500" />
            </div>
          ) : (
            <div className="space-y-3">
              {PROVIDERS.map((p) => (
                <ProviderKeyRow
                  key={p.id}
                  provider={p}
                  currentStatus={keyStatuses[p.id]}
                  highlight={"important" in p && !!p.important}
                  onSaved={handleSaved}
                  onDeleted={handleDeleted}
                />
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
