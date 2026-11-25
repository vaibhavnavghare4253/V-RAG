"use client";

import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { authService, chatService, documentService } from "@/lib/api";
import { Citation, Conversation, DocumentItem, QueryResponse } from "@/types";
import {
  BookOpen,
  Eye,
  FileText,
  Loader2,
  MessageSquare,
  Send,
  Sparkles,
  X,
} from "lucide-react";

interface ChatMessageUI {
  id: string;
  sender: "user" | "assistant";
  content: string;
  decision?: string;
  uncertainty_score?: number;
  uncertainty_breakdown?: Record<string, unknown>;
  citations?: Citation[];
  latency_ms?: number;
}

function ChatWorkspace() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const initialDocId = searchParams.get("docId") || "";

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string>(initialDocId);
  const [ragMode, setRagMode] = useState<"baseline_a" | "baseline_b" | "baseline_c" | "adaptive" | "proposed">("proposed");
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);
  const [messages, setMessages] = useState<ChatMessageUI[]>([]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [previewPageUrl, setPreviewPageUrl] = useState<string | null>(null);
  const [previewAssetUrl, setPreviewAssetUrl] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  const openCitationPreview = async (cit: Citation) => {
    setActiveCitation(cit);
    setPreviewPageUrl(null);
    setPreviewAssetUrl(null);
    setPreviewLoading(true);
    try {
      const pagePromise = documentService.fetchPageImageUrl(cit.document_id, cit.page_number).catch(() => null);
      const assetPromise = cit.asset_id
        ? documentService.fetchAssetImageUrl(cit.document_id, cit.asset_id).catch(() => null)
        : Promise.resolve(null);
      const [pUrl, aUrl] = await Promise.all([pagePromise, assetPromise]);
      setPreviewPageUrl(pUrl);
      setPreviewAssetUrl(aUrl);
    } finally {
      setPreviewLoading(false);
    }
  };

  useEffect(() => {
    if (!authService.isAuthenticated()) {
      router.push("/login");
      return;
    }
    documentService
      .list(1, 50)
      .then((res) => {
        const indexed = res.items.filter((d) => d.status === "indexed");
        setDocuments(indexed);
      })
      .catch(() => setError("Failed to load indexed documents."));
  }, [router]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || loading) return;

    const userText = query.trim();
    setQuery("");
    setError(null);
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, sender: "user", content: userText },
    ]);
    setLoading(true);

    try {
      const resp: QueryResponse = await chatService.query({
        query: userText,
        conversation_id: conversationId,
        document_id: selectedDocId || undefined,
        rag_mode: ragMode,
      });
      setConversationId(resp.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          id: resp.message_id,
          sender: "assistant",
          content: resp.answer,
          decision: resp.decision,
          uncertainty_score: resp.uncertainty_score,
          uncertainty_breakdown: resp.diagnostics?.uncertainty_breakdown as Record<string, unknown> | undefined,
          citations: resp.citations,
          latency_ms: resp.latency_ms,
        },
      ]);
    } catch (err: any) {
      const detail = err.response?.data?.detail;
      setError(typeof detail === "string" ? detail : "Query failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto flex h-[calc(100vh-8rem)] max-w-6xl flex-col px-4 py-6 sm:px-6 lg:px-8">
      <div className="flex flex-col gap-3 border-b border-gray-800 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center space-x-2">
          <MessageSquare className="h-5 w-5 text-blue-400" />
          <h1 className="text-xl font-bold text-white">Document Q&A</h1>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center space-x-1.5">
            <label className="text-xs text-gray-400">Mode:</label>
            <select
              value={ragMode}
              onChange={(e) => setRagMode(e.target.value as "baseline_a" | "baseline_b" | "baseline_c" | "adaptive" | "proposed")}
              className="rounded-lg border border-gray-700 bg-surface px-2.5 py-1.5 text-xs text-gray-200 focus:border-blue-500 focus:outline-none"
            >
              <option value="proposed">Proposed: Adaptive + Uncertainty</option>
              <option value="adaptive">Adaptive Multimodal (Phase 4)</option>
              <option value="baseline_c">Baseline C: Adaptive RAG</option>
              <option value="baseline_b">Baseline B: Fixed Multimodal</option>
              <option value="baseline_a">Baseline A: Text-Only</option>
            </select>
          </div>
          <div className="flex items-center space-x-1.5">
            <label className="text-xs text-gray-400">Scope:</label>
          <select
            value={selectedDocId}
            onChange={(e) => {
              setSelectedDocId(e.target.value);
              setConversationId(undefined);
              setMessages([]);
            }}
            className="rounded-lg border border-gray-700 bg-surface px-3 py-1.5 text-xs text-gray-200 focus:border-blue-500 focus:outline-none"
          >
            <option value="">All Indexed Workspace Documents</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.filename} ({doc.page_count}p)
              </option>
            ))}
          </select>
          </div>
        </div>
      </div>

      {error && (
        <div className="mt-3 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-400">
          {error}
        </div>
      )}

      <div className="my-4 flex-1 space-y-4 overflow-y-auto pr-2">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center text-gray-500">
            <Sparkles className="mb-3 h-10 w-10 text-blue-500/60" />
            <p className="text-sm font-medium text-gray-300">Ask a question about your uploaded PDFs</p>
            <p className="mt-1 max-w-md text-xs text-gray-500">
              Retrieves top-K text chunks from Qdrant and synthesizes grounded answers with page-level citations.
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${msg.sender === "user" ? "justify-end" : "justify-start"}`}
            >
              <div
                className={`max-w-3xl rounded-2xl px-4 py-3 text-sm ${
                  msg.sender === "user"
                    ? "bg-blue-600 text-white"
                    : "border border-gray-800 bg-surface text-gray-200"
                }`}
              >
                <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>

                {msg.sender === "assistant" && msg.decision && (
                  <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px]">
                    <span
                      className={`rounded-full px-2 py-0.5 font-semibold ${
                        msg.decision === "ABSTAIN"
                          ? "border border-amber-500/30 bg-amber-500/10 text-amber-300"
                          : "border border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      }`}
                    >
                      {msg.decision}
                    </span>
                    {msg.uncertainty_score !== undefined && (
                      <span className="text-gray-400">
                        Confidence: {Math.round((1 - msg.uncertainty_score) * 100)}% (U={msg.uncertainty_score.toFixed(2)})
                      </span>
                    )}
                    {msg.uncertainty_breakdown && typeof msg.uncertainty_breakdown.R === "number" && (
                      <span className="text-gray-500">
                        [R={Number(msg.uncertainty_breakdown.R).toFixed(2)} · E={Number(msg.uncertainty_breakdown.E).toFixed(2)} · C={Number(msg.uncertainty_breakdown.C).toFixed(2)} · M={Number(msg.uncertainty_breakdown.M).toFixed(2)}]
                      </span>
                    )}
                  </div>
                )}

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 border-t border-gray-800 pt-2">
                    <p className="mb-1.5 flex items-center space-x-1 text-[11px] font-semibold uppercase tracking-wider text-gray-400">
                      <BookOpen className="h-3 w-3 text-blue-400" />
                      <span>Retrieved Citations ({msg.citations.length})</span>
                      {msg.latency_ms !== undefined && (
                        <span className="ml-auto font-normal text-gray-500">{msg.latency_ms} ms</span>
                      )}
                    </p>
                    <div className="space-y-1.5">
                      {msg.citations.map((cit, idx) => (
                        <button
                          type="button"
                          onClick={() => openCitationPreview(cit)}
                          key={`${msg.id}-cit-${idx}`}
                          className="w-full rounded-lg border border-gray-800 bg-background/60 p-2 text-left text-xs transition hover:border-blue-500/50 hover:bg-background"
                        >
                          <div className="flex items-center space-x-2 font-medium text-blue-400">
                            <FileText className="h-3 w-3" />
                            <span>
                              {cit.document_name} — Page {cit.page_number}
                            </span>
                            {cit.asset_type && (
                              <span className="rounded bg-purple-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-purple-300">
                                {cit.asset_type}
                              </span>
                            )}
                            <span className="ml-auto inline-flex items-center space-x-1 text-[10px] text-gray-500">
                              <Eye className="h-3 w-3" />
                              <span>Inspect</span>
                            </span>
                          </div>
                          <p className="mt-1 line-clamp-2 text-[11px] text-gray-400">{cit.snippet}</p>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))
        )}
        {loading && (
          <div className="flex items-center space-x-2 text-xs text-gray-400">
            <Loader2 className="h-4 w-4 animate-spin text-blue-400" />
            <span>Retrieving evidence and generating grounded answer...</span>
          </div>
        )}
      </div>

      <form onSubmit={handleSend} className="flex items-center space-x-2 border-t border-gray-800 pt-4">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a question about your documents..."
          className="flex-1 rounded-xl border border-gray-700 bg-surface px-4 py-3 text-sm text-white placeholder-gray-500 focus:border-blue-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="flex items-center space-x-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:opacity-50"
        >
          <Send className="h-4 w-4" />
          <span>Ask</span>
        </button>
      </form>

      {activeCitation && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-2xl border border-gray-800 bg-surface p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-gray-800 pb-3">
              <div>
                <h3 className="text-base font-bold text-white">
                  Visual Evidence Inspector — {activeCitation.document_name} (Page {activeCitation.page_number})
                </h3>
                <p className="text-xs text-gray-400">
                  Modality: {activeCitation.asset_type || "text"}
                  {activeCitation.bounding_box &&
                    ` | BBox: [${Math.round(activeCitation.bounding_box.x0)}, ${Math.round(activeCitation.bounding_box.y0)}, ${Math.round(activeCitation.bounding_box.x1)}, ${Math.round(activeCitation.bounding_box.y1)}]`}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActiveCitation(null)}
                className="rounded-lg p-1.5 text-gray-400 hover:bg-surfaceLight hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-4 space-y-4">
              <div className="rounded-xl border border-gray-800 bg-background/70 p-3 text-xs text-gray-300">
                <p className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-gray-500">
                  Extracted Evidence Snippet
                </p>
                <p className="whitespace-pre-wrap">{activeCitation.snippet}</p>
              </div>

              {previewLoading ? (
                <div className="flex items-center justify-center py-12 text-xs text-gray-400 space-x-2">
                  <Loader2 className="h-5 w-5 animate-spin text-blue-400" />
                  <span>Loading document page and asset previews...</span>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {previewAssetUrl && (
                    <div className="rounded-xl border border-gray-800 bg-background p-3">
                      <p className="mb-2 text-xs font-semibold text-purple-300">Cropped Visual Asset</p>
                      <img src={previewAssetUrl} alt="Cropped visual evidence" className="w-full rounded border border-gray-800" />
                    </div>
                  )}
                  {previewPageUrl && (
                    <div className="rounded-xl border border-gray-800 bg-background p-3">
                      <p className="mb-2 text-xs font-semibold text-blue-300">Page {activeCitation.page_number} Preview</p>
                      <img src={previewPageUrl} alt={`Page ${activeCitation.page_number}`} className="w-full rounded border border-gray-800" />
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ChatPage() {
  return (
    <Suspense fallback={<div className="p-8 text-center text-sm text-gray-400">Loading chat...</div>}>
      <ChatWorkspace />
    </Suspense>
  );
}

