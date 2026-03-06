"use client";

import { useState, useRef, useEffect } from "react";
import { Send, Loader2, MessageSquare, ExternalLink } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { useRagChat, ChatMessage } from "@/lib/hooks";
import { formatTimestamp, formatCost } from "@/lib/api";

interface Props {
  runId: string;
  enabled: boolean;
}

function CitationCard({ citation, onClick }: {
  citation: NonNullable<ChatMessage["citations"]>[number];
  onClick?: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="text-left w-full p-2 rounded bg-blue-50 border border-blue-200 hover:bg-blue-100 transition-colors"
    >
      <div className="flex items-center gap-2 mb-0.5">
        <span className="text-xs font-mono text-blue-600">
          {formatTimestamp(citation.t0)}–{formatTimestamp(citation.t1)}
        </span>
        <Badge variant="outline" className="text-xs px-1 py-0">
          {citation.speaker}
        </Badge>
        <ExternalLink className="w-3 h-3 text-blue-400 ml-auto" />
      </div>
      <p className="text-xs text-gray-700 line-clamp-2">{citation.text}</p>
    </button>
  );
}

function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] bg-blue-600 text-white rounded-2xl rounded-tr-sm px-4 py-2.5">
          <p className="text-sm">{message.content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%]">
        <div className="bg-white border rounded-2xl rounded-tl-sm px-4 py-2.5 shadow-sm">
          {message.isLoading ? (
            <div className="flex items-center gap-2 py-1">
              <Loader2 className="w-4 h-4 animate-spin text-blue-500" />
              <span className="text-sm text-muted-foreground">Searching transcript…</span>
            </div>
          ) : (
            <p className="text-sm whitespace-pre-wrap">{message.content}</p>
          )}
        </div>
        {message.citations && message.citations.length > 0 && (
          <div className="mt-2 space-y-1">
            <p className="text-xs text-muted-foreground ml-1">
              Sources ({message.citations.length}):
            </p>
            {message.citations.map((c, i) => (
              <CitationCard
                key={i}
                citation={c}
                onClick={() => {
                  const el = document.getElementById(`utt-${c.utt_id}`);
                  if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
                }}
              />
            ))}
          </div>
        )}
        {message.costUsd != null && message.costUsd > 0 && (
          <p className="text-xs text-muted-foreground mt-1 ml-1">
            {formatCost(message.costUsd)}
          </p>
        )}
      </div>
    </div>
  );
}

export function ChatTab({ runId, enabled }: Props) {
  const { messages, isLoading, sendMessage, clearMessages } = useRagChat(
    enabled ? runId : null,
  );
  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  async function handleSend() {
    if (!input.trim() || isLoading) return;
    const q = input.trim();
    setInput("");
    await sendMessage(q);
  }

  const SUGGESTIONS = [
    "What are the main topics discussed?",
    "Who spoke the most?",
    "What were the key takeaways?",
    "Are there any action items mentioned?",
  ];

  return (
    <div className="flex flex-col h-[70vh]">
      {/* Messages */}
      <ScrollArea className="flex-1 p-4" ref={scrollRef as React.RefObject<HTMLDivElement>}>
        {messages.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full gap-4 text-center py-12">
            <MessageSquare className="w-12 h-12 text-blue-200" />
            <div>
              <p className="font-medium text-gray-700">Chat with your audio</p>
              <p className="text-sm text-muted-foreground mt-1">
                Ask anything about the transcript. Answers include timestamp citations.
              </p>
            </div>
            <div className="grid grid-cols-2 gap-2 mt-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => sendMessage(s)}
                  className="text-left text-xs px-3 py-2 rounded-lg border border-blue-200 bg-blue-50 hover:bg-blue-100 text-blue-700 transition-colors"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {messages.map((m, i) => (
              <MessageBubble key={i} message={m} />
            ))}
          </div>
        )}
      </ScrollArea>

      {/* Input */}
      <div className="border-t bg-white p-4">
        <div className="flex gap-2">
          <Input
            placeholder="Ask about the audio…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
            disabled={isLoading}
            className="flex-1"
          />
          <Button onClick={handleSend} disabled={isLoading || !input.trim()}>
            {isLoading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Send className="w-4 h-4" />
            )}
          </Button>
          {messages.length > 0 && (
            <Button variant="ghost" onClick={clearMessages} size="sm">
              Clear
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
