"use client";

import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  FileText,
  Send,
  ShieldCheck,
} from "lucide-react";
import { api } from "@/services/api";
import type { ChatMessage, Paper, ResearchSession } from "@/types/omniagent";

function PaperCard({ paper }: { paper: Paper }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="rounded-lg border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-medium uppercase tracking-wider px-2 py-0.5 rounded bg-slate-100 dark:bg-zinc-800 text-slate-700 dark:text-zinc-300">
              {paper.source.replace("_", " ")}
            </span>
            {paper.publication_year && (
              <span className="text-xs text-slate-500 dark:text-zinc-400">
                {paper.publication_year}
              </span>
            )}
            <span className="text-xs font-mono text-emerald-600 dark:text-emerald-400">
              Rel {(paper.relevance_score * 100).toFixed(0)}%
            </span>
            <span className="text-[11px] text-slate-500 dark:text-zinc-400">
              ({paper.content_level.replace("_", " ")})
            </span>
          </div>
          <h4 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
            {paper.title}
          </h4>
          <p className="text-xs text-slate-600 dark:text-zinc-400">
            {paper.authors.slice(0, 5).join(", ") || "Unknown authors"}
            {paper.authors.length > 5 ? " et al." : ""}
          </p>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {paper.paper_url && (
            <a
              href={paper.paper_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-zinc-700 hover:bg-slate-50 dark:hover:bg-zinc-800"
            >
              Open <ExternalLink className="w-3 h-3" />
            </a>
          )}
          {paper.pdf_url && (
            <a
              href={paper.pdf_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 hover:opacity-90"
            >
              PDF <FileText className="w-3 h-3" />
            </a>
          )}
        </div>
      </div>

      {paper.abstract && (
        <div className="mt-2">
          <button
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-900 dark:text-zinc-400 dark:hover:text-zinc-100"
          >
            {expanded ? "Hide abstract" : "Read abstract"}
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
          {expanded && (
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-zinc-300 bg-slate-50 dark:bg-zinc-950/60 p-3 rounded-md border border-slate-100 dark:border-zinc-800">
              {paper.abstract}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export function ResearchResultsView({
  session,
  chatMessages,
  onSendFollowup,
  sendingChat,
}: {
  session: ResearchSession;
  chatMessages: ChatMessage[];
  onSendFollowup: (msg: string) => Promise<void>;
  sendingChat: boolean;
}) {
  const [followup, setFollowup] = useState("");
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const res = session.result;

  if (!res) return null;

  const findings = res.structured_findings || {};
  const comparison = findings.comparison || [];
  const keyFindings = findings.key_findings || [];
  const gaps = findings.research_gaps || [];
  const limitations = findings.limitations || [];

  const handleCitationClick = (num: number) => {
    setHighlightedCitation(num);
    const el = document.getElementById(`citation-${num}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const renderAnswerWithCitations = (text: string) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, i) => {
      const m = part.match(/^\[(\d+)\]$/);
      if (!m) return <span key={i}>{part}</span>;
      const num = Number(m[1]);
      return (
        <button
          key={i}
          onClick={() => handleCitationClick(num)}
          className="inline-flex items-center px-1.5 py-0.5 mx-0.5 text-[11px] font-mono font-semibold rounded bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300 hover:bg-sky-200 dark:hover:bg-sky-900"
        >
          [{num}]
        </button>
      );
    });
  };

  return (
    <div className="space-y-6">
      {/* Header + Export */}
      <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-500" />
            <span className="text-xs font-medium uppercase tracking-wider text-slate-600 dark:text-zinc-300">
              Verification: {res.verification_status.replace("_", " ")}
            </span>
            <span className="text-xs text-slate-400">• {res.processing_seconds.toFixed(1)}s</span>
          </div>
          <div className="flex items-center gap-2">
            {(["pdf", "markdown", "json"] as const).map((fmt) => (
              <button
                key={fmt}
                onClick={() => api.downloadReport(session.id, fmt)}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200 dark:border-zinc-700 hover:bg-slate-50 dark:hover:bg-zinc-800"
              >
                <Download className="w-3.5 h-3.5" />
                {fmt.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400 mb-1.5">
          Executive Summary
        </h2>
        <p className="text-sm leading-relaxed text-slate-800 dark:text-zinc-200 bg-slate-50 dark:bg-zinc-950/60 p-4 rounded-lg border border-slate-100 dark:border-zinc-800">
          {renderAnswerWithCitations(res.executive_summary)}
        </p>

        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-zinc-400 mt-5 mb-2">
          Detailed Synthesized Answer
        </h2>
        <div className="text-sm leading-7 text-slate-800 dark:text-zinc-200 whitespace-pre-line">
          {renderAnswerWithCitations(res.final_answer)}
        </div>
      </div>

      {/* Key Findings */}
      {keyFindings.length > 0 && (
        <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
          <h3 className="text-sm font-semibold mb-3">Key Findings</h3>
          <ul className="space-y-2">
            {keyFindings.map((item, idx) => (
              <li key={idx} className="flex items-start gap-2.5 text-sm text-slate-700 dark:text-zinc-300">
                <CheckCircle2 className="w-4 h-4 text-emerald-500 mt-0.5 shrink-0" />
                <span>{renderAnswerWithCitations(item)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Cross-Paper Comparison */}
      {comparison.length > 0 && (
        <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5 overflow-x-auto">
          <h3 className="text-sm font-semibold mb-3">Cross-Paper Comparison</h3>
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 dark:border-zinc-800 text-slate-500 dark:text-zinc-400">
                <th className="py-2 pr-4 font-medium">Source</th>
                <th className="py-2 pr-4 font-medium">Methodology</th>
                <th className="py-2 pr-4 font-medium">Key Results</th>
                <th className="py-2 font-medium">Limitations</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-zinc-800/70">
              {comparison.map((row, idx) => (
                <tr key={idx}>
                  <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-zinc-100">{row.source}</td>
                  <td className="py-2.5 pr-4 text-slate-700 dark:text-zinc-300">{row.methodology}</td>
                  <td className="py-2.5 pr-4 text-slate-700 dark:text-zinc-300">{row.results}</td>
                  <td className="py-2.5 text-slate-600 dark:text-zinc-400">{row.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Gaps & Limitations */}
      {(gaps.length > 0 || limitations.length > 0) && (
        <div className="grid md:grid-cols-2 gap-4">
          <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
            <h3 className="text-sm font-semibold mb-2.5">Research Gaps</h3>
            <ul className="space-y-1.5 text-xs text-slate-700 dark:text-zinc-300 list-disc pl-4">
              {gaps.map((g, i) => <li key={i}>{g}</li>)}
            </ul>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
            <h3 className="text-sm font-semibold mb-2.5 flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4 text-amber-500" /> Limitations
            </h3>
            <ul className="space-y-1.5 text-xs text-slate-700 dark:text-zinc-300 list-disc pl-4">
              {limitations.map((l, i) => <li key={i}>{l}</li>)}
            </ul>
          </div>
        </div>
      )}

      {/* Citations */}
      <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
        <h3 className="text-sm font-semibold mb-3">Citations & References ({res.citations.length})</h3>
        {res.citations.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-zinc-400">No verified citations recorded.</p>
        ) : (
          <div className="space-y-2.5">
            {res.citations.map((c) => (
              <div
                key={c.id}
                id={`citation-${c.number}`}
                className={`p-3 rounded-lg border transition-colors ${
                  highlightedCitation === c.number
                    ? "border-sky-500 bg-sky-50/60 dark:bg-sky-950/30"
                    : "border-slate-100 dark:border-zinc-800 bg-slate-50/50 dark:bg-zinc-950/40"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900 dark:text-zinc-100">
                    [{c.number}] {c.title} — {c.authors.slice(0, 3).join(", ") || "Unknown"} — {c.year || "n.d."} —{" "}
                    {c.page_number ? `Page ${c.page_number}` : "Abstract/Metadata"}
                  </span>
                  <div className="flex items-center gap-2">
                    {c.url && (
                      <a
                        href={c.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-xs text-sky-600 dark:text-sky-400 hover:underline inline-flex items-center gap-1"
                      >
                        Source <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                    {c.document_id && (
                      <button
                        onClick={() => api.openDocumentFile(c.document_id!)}
                        className="text-xs text-sky-600 dark:text-sky-400 hover:underline inline-flex items-center gap-1"
                      >
                        Open PDF <FileText className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                </div>
                <p className="mt-1.5 text-xs text-slate-600 dark:text-zinc-400 line-clamp-3">
                  &ldquo;{c.supporting_text}&rdquo;
                </p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Discovered Papers */}
      {session.papers.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-sm font-semibold">Discovered & Analyzed Papers ({session.papers.length})</h3>
          <div className="grid gap-3">
            {session.papers.map((p) => (
              <PaperCard key={p.id} paper={p} />
            ))}
          </div>
        </div>
      )}

      {/* Follow-up Questions */}
      <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
        <h3 className="text-sm font-semibold mb-3">Contextual Follow-up Questions</h3>
        {chatMessages.length > 0 && (
          <div className="space-y-3 mb-4 max-h-80 overflow-y-auto pr-1">
            {chatMessages.map((m) => (
              <div
                key={m.id}
                className={`p-3 rounded-lg text-xs leading-relaxed ${
                  m.role === "user"
                    ? "bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 ml-12"
                    : "bg-slate-100 dark:bg-zinc-800 text-slate-800 dark:text-zinc-200 mr-12"
                }`}
              >
                <div className="font-semibold mb-1 uppercase text-[10px] opacity-70">{m.role}</div>
                <div className="whitespace-pre-line">{m.content}</div>
              </div>
            ))}
          </div>
        )}
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            if (!followup.trim() || sendingChat) return;
            const q = followup.trim();
            setFollowup("");
            await onSendFollowup(q);
          }}
          className="flex gap-2"
        >
          <input
            value={followup}
            onChange={(e) => setFollowup(e.target.value)}
            placeholder="Ask a follow-up question grounded in these sources..."
            className="flex-1 text-sm px-3.5 py-2 rounded-lg border border-slate-200 dark:border-zinc-700 bg-transparent focus:outline-none focus:ring-2 focus:ring-slate-400"
          />
          <button
            type="submit"
            disabled={sendingChat || !followup.trim()}
            className="inline-flex items-center gap-1.5 text-sm font-medium px-4 py-2 rounded-lg bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5" />
            {sendingChat ? "Thinking..." : "Ask"}
          </button>
        </form>
      </div>
    </div>
  );
}
