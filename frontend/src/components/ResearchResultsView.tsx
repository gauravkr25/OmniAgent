"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  ExternalLink,
  FileText,
  MessageSquare,
  Send,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
  Sparkles,
} from "lucide-react";
import { api } from "@/services/api";
import type { ChatMessage, Citation, Paper, ResearchSession } from "@/types/omniagent";

function PaperCard({ paper }: { paper: Paper }) {
  const [expanded, setExpanded] = useState(false);
  const relPct = Math.min(100, Math.max(0, Math.round(paper.relevance_score * 100)));
  const hasFullText = paper.content_level === "full_text";

  return (
    <div className="glass-card glass-card-hover rounded-2xl p-5">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div className="space-y-2 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider px-2.5 py-0.5 rounded-md bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/25">
              {paper.source.replace("_", " ")}
            </span>
            {paper.is_peer_reviewed === true && (
              <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/30">
                Peer-Reviewed
              </span>
            )}
            {paper.is_peer_reviewed === false && (
              <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-md bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30">
                Preprint
              </span>
            )}
            {paper.publication_year && (
              <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
                {paper.publication_year}
              </span>
            )}
            <span
              className={`text-[10px] font-medium px-2 py-0.5 rounded-md border ${
                hasFullText
                  ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/25"
                  : "bg-slate-200/70 dark:bg-white/[0.05] text-slate-600 dark:text-slate-300 border-slate-300/60 dark:border-white/10"
              }`}
            >
              {hasFullText ? "Full-Text Indexed" : paper.content_level === "abstract" ? "Abstract Only" : "Metadata Only"}
            </span>
            <div className="inline-flex items-center gap-1.5 ml-1" title="Relevance score">
              <div className="w-16 h-1.5 rounded-full bg-slate-200 dark:bg-white/10 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-400"
                  style={{ width: `${relPct}%` }}
                />
              </div>
              <span className="text-[11px] font-mono text-violet-600 dark:text-violet-300">
                {relPct}%
              </span>
            </div>
          </div>

          <h4 className="text-sm sm:text-[15px] font-semibold leading-snug">{paper.title}</h4>

          <p className="text-xs text-slate-500 dark:text-slate-400">
            {paper.authors.slice(0, 5).join(", ") || "Unknown authors"}
            {paper.authors.length > 5 ? " et al." : ""}
            {paper.venue ? ` • ${paper.venue}` : ""}
            {paper.doi ? ` • DOI: ${paper.doi}` : ""}
            {paper.arxiv_id ? ` • arXiv:${paper.arxiv_id}` : ""}
            {paper.citation_count !== null && paper.citation_count !== undefined
              ? ` • ${paper.citation_count} citations`
              : ""}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {paper.paper_url && (
            <a
              href={paper.paper_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40 hover:bg-violet-500/10 transition-colors"
            >
              Open Paper <ExternalLink className="w-3 h-3" />
            </a>
          )}
          {paper.pdf_url && (
            <a
              href={paper.pdf_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-violet-600/90 hover:bg-violet-500 text-white transition-colors"
            >
              PDF <FileText className="w-3 h-3" />
            </a>
          )}
        </div>
      </div>

      {paper.abstract && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-medium text-violet-600 dark:text-violet-400 hover:underline"
          >
            {expanded ? "Hide abstract" : "Read abstract"}
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
          <AnimatePresence>
            {expanded && (
              <motion.p
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="mt-2.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300 bg-slate-100/70 dark:bg-black/35 p-3.5 rounded-xl border border-slate-200/70 dark:border-white/[0.06] overflow-hidden"
              >
                {paper.abstract}
              </motion.p>
            )}
          </AnimatePresence>
        </div>
      )}
    </div>
  );
}

function CitationEvidenceCard({
  citation,
  highlighted,
  expanded,
  onToggle,
}: {
  citation: Citation;
  highlighted: boolean;
  expanded: boolean;
  onToggle: () => void;
}) {
  const isPageVerified = citation.verified && citation.page_number !== null && citation.page_number !== undefined;
  const sourceLabel = citation.document_id ? "Uploaded PDF" : "Academic Paper";

  return (
    <div
      id={`citation-${citation.number}`}
      className={`rounded-xl border transition-all ${
        highlighted
          ? "border-violet-500 bg-violet-500/10 shadow-[0_0_26px_-8px_rgba(139,92,246,0.55)]"
          : "border-slate-200/70 dark:border-white/[0.07] bg-slate-50/50 dark:bg-white/[0.02]"
      }`}
    >
      <div className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-mono font-bold px-2 py-0.5 rounded-md bg-violet-500/20 text-violet-700 dark:text-violet-300">
              [{citation.number}]
            </span>
            <span className="text-xs sm:text-sm font-semibold leading-snug">{citation.title}</span>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            <span>{citation.authors.slice(0, 3).join(", ") || "Unknown Author"}</span>
            <span>•</span>
            <span>{citation.year || "n.d."}</span>
            <span>•</span>
            <span>{sourceLabel}</span>
            <span
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-medium ${
                isPageVerified
                  ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/25"
                  : "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25"
              }`}
            >
              {isPageVerified ? `Page ${citation.page_number} Verified` : "Abstract / Metadata (Not Page-Verified)"}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {citation.url && (
            <a
              href={citation.url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs font-medium px-2.5 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40 inline-flex items-center gap-1"
            >
              Source <ExternalLink className="w-3 h-3" />
            </a>
          )}
          {citation.document_id && (
            <button
              type="button"
              onClick={() => api.openDocumentFile(citation.document_id!)}
              className="text-xs font-medium px-2.5 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40 inline-flex items-center gap-1"
            >
              Open PDF <FileText className="w-3 h-3" />
            </button>
          )}
          <button
            type="button"
            onClick={onToggle}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-violet-500/15 text-violet-600 dark:text-violet-300 hover:bg-violet-500/25 inline-flex items-center gap-1 transition-colors"
          >
            {expanded ? "Hide excerpt" : "Evidence"}
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-4 pt-1 border-t border-slate-200/60 dark:border-white/[0.06]">
              <div className="text-[10px] uppercase tracking-wider font-semibold text-slate-400 mb-1.5">
                Retrieved Supporting Passage
              </div>
              <blockquote className="pl-3 border-l-2 border-violet-500/40 text-xs leading-relaxed text-slate-600 dark:text-slate-300 italic">
                &ldquo;{citation.supporting_text || "No excerpt text stored."}&rdquo;
              </blockquote>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function ResearchResultsView({
  session,
  chatMessages,
  onSendFollowup,
  sendingChat,
  onNotify,
}: {
  session: ResearchSession;
  chatMessages: ChatMessage[];
  onSendFollowup: (msg: string) => Promise<void>;
  sendingChat: boolean;
  onNotify?: (msg: string) => void;
}) {
  const [followup, setFollowup] = useState("");
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [expandedCitations, setExpandedCitations] = useState<Record<number, boolean>>({});
  const [exportingFmt, setExportingFmt] = useState<string | null>(null);
  const res = session.result;

  if (!res) return null;

  const findings = res.structured_findings || {};
  const comparison = findings.comparison || [];
  const keyFindings = findings.key_findings || [];
  const gaps = findings.research_gaps || [];
  const limitations = findings.limitations || [];
  const unsupportedClaims = findings.unsupported_claims || [];

  const handleCitationClick = (num: number) => {
    setHighlightedCitation(num);
    setExpandedCitations((prev) => ({ ...prev, [num]: true }));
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
          type="button"
          onClick={() => handleCitationClick(num)}
          className="inline-flex items-center px-1.5 py-0.5 mx-0.5 text-[11px] font-mono font-semibold rounded-md bg-violet-500/15 text-violet-700 dark:text-violet-300 border border-violet-500/30 hover:bg-violet-500/25 hover:border-violet-400 transition-colors"
        >
          [{num}]
        </button>
      );
    });
  };

  const handleExport = async (fmt: "ieee_pdf" | "latex" | "bibtex" | "markdown" | "json") => {
    setExportingFmt(fmt);
    try {
      await api.downloadReport(session.id, fmt);
      const label =
        fmt === "ieee_pdf"
          ? "IEEE Two-Column PDF"
          : fmt === "latex"
          ? "IEEE LaTeX (.tex)"
          : fmt === "bibtex"
          ? "BibTeX (.bib)"
          : fmt.toUpperCase();
      onNotify?.(`Exported ${label} research report.`);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Export failed");
    } finally {
      setExportingFmt(null);
    }
  };

  const verStatus = res.verification_status;
  const verBadge =
    verStatus === "verified"
      ? {
          cls: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/30",
          icon: ShieldCheck,
          label: "Verified (Page-Level)",
        }
      : verStatus === "partially_verified"
      ? {
          cls: "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/30",
          icon: ShieldAlert,
          label: "Partially Verified",
        }
      : {
          cls: "bg-rose-500/10 text-rose-600 dark:text-rose-300 border-rose-500/30",
          icon: ShieldQuestion,
          label: verStatus.replace("_", " "),
        };
  const VerIcon = verBadge.icon;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      {/* Editorial Report Header + Executive Summary + Synthesized Analysis */}
      <article className="glass-panel rounded-2xl p-6 sm:p-8 lg:p-10 relative overflow-hidden">
        <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet-500/60 to-transparent" />

        <div className="space-y-4 pb-6 mb-7 border-b border-slate-200/70 dark:border-white/[0.08]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-[10px] font-semibold uppercase tracking-widest px-2.5 py-1 rounded-full bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/25">
                {session.research_mode} research
              </span>
              <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1 rounded-full border ${verBadge.cls}`}>
                <VerIcon className="w-3.5 h-3.5" />
                {verBadge.label}
              </span>
              <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
                {res.processing_seconds.toFixed(1)}s • {res.citations.length} citations
              </span>
            </div>

            {/* Consistent Segmented Export Controls */}
            <div className="inline-flex flex-wrap items-center rounded-xl border border-slate-200/80 dark:border-white/10 bg-slate-100/60 dark:bg-white/[0.03] p-1 gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 px-2 hidden sm:inline">
                Export
              </span>
              {(
                [
                  { id: "ieee_pdf", label: "IEEE PDF" },
                  { id: "latex", label: "LaTeX" },
                  { id: "bibtex", label: "BibTeX" },
                  { id: "markdown", label: "MD" },
                  { id: "json", label: "JSON" },
                ] as const
              ).map(({ id, label }) => (
                <button
                  key={id}
                  type="button"
                  disabled={exportingFmt !== null}
                  onClick={() => handleExport(id)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg hover:bg-violet-500/15 hover:text-violet-600 dark:hover:text-violet-300 transition-colors disabled:opacity-50"
                >
                  <Download className="w-3 h-3 text-violet-500 dark:text-violet-400" />
                  {exportingFmt === id ? "..." : label}
                </button>
              ))}
            </div>
          </div>

          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight leading-snug text-slate-900 dark:text-slate-50">
            {session.query}
          </h1>
        </div>

        {/* 1. Executive Summary */}
        <section className="mb-8">
          <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-widest text-violet-600 dark:text-violet-400 mb-3">
            <Sparkles className="w-3.5 h-3.5" />
            Executive Summary
          </div>
          <div className="relative rounded-xl p-5 bg-gradient-to-br from-violet-500/[0.09] via-indigo-500/[0.04] to-transparent border border-violet-500/25">
            <div className="absolute left-0 top-3 bottom-3 w-1 rounded-r-full bg-gradient-to-b from-violet-500 to-indigo-400" />
            <p className="editorial-prose text-slate-800 dark:text-slate-100 pl-2">
              {renderAnswerWithCitations(res.executive_summary)}
            </p>
          </div>
        </section>

        {/* 2. Synthesized Research Analysis */}
        <section>
          <h2 className="text-[11px] font-semibold uppercase tracking-widest text-slate-500 dark:text-slate-400 mb-3">
            Synthesized Research Analysis
          </h2>
          <div className="editorial-prose max-w-[78ch] text-slate-700 dark:text-slate-200 whitespace-pre-line">
            {renderAnswerWithCitations(res.final_answer)}
          </div>
        </section>
      </article>

      {/* Flagged Unsupported Claims */}
      {unsupportedClaims.length > 0 && (
        <div className="rounded-2xl border border-rose-500/35 bg-rose-500/[0.07] backdrop-blur-md p-5">
          <h3 className="text-sm font-semibold text-rose-700 dark:text-rose-300 flex items-center gap-2 mb-2.5">
            <ShieldQuestion className="w-4 h-4" />
            Unverified / Flagged Claims ({unsupportedClaims.length})
          </h3>
          <ul className="space-y-1.5 text-xs text-rose-800 dark:text-rose-200/90 list-disc pl-5">
            {unsupportedClaims.map((claim, idx) => (
              <li key={idx}>{claim}</li>
            ))}
          </ul>
        </div>
      )}

      {/* 3. Key Findings */}
      {keyFindings.length > 0 && (
        <div className="glass-panel rounded-2xl p-6">
          <h3 className="text-sm font-semibold mb-4 flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            Key Findings
          </h3>
          <div className="grid sm:grid-cols-2 gap-3">
            {keyFindings.map((item, idx) => (
              <div
                key={idx}
                className="rounded-xl p-4 border border-slate-200/70 dark:border-white/[0.07] bg-slate-50/50 dark:bg-white/[0.02] flex items-start gap-3"
              >
                <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 shrink-0 mt-0.5">
                  {String(idx + 1).padStart(2, "0")}
                </span>
                <div className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                  {renderAnswerWithCitations(item)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cross-Paper Comparison Matrix */}
      {comparison.length > 0 && (
        <div className="glass-panel rounded-2xl p-6 overflow-x-auto">
          <h3 className="text-sm font-semibold mb-4">Cross-Paper Comparison Matrix</h3>
          <table className="w-full text-left text-xs border-collapse min-w-[600px]">
            <thead>
              <tr className="border-b border-slate-200/80 dark:border-white/10 text-slate-500 dark:text-slate-400 uppercase tracking-wider text-[10px]">
                <th className="py-2.5 pr-4 font-semibold">Source</th>
                <th className="py-2.5 pr-4 font-semibold">Methodology</th>
                <th className="py-2.5 pr-4 font-semibold">Key Results</th>
                <th className="py-2.5 font-semibold">Limitations</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/60 dark:divide-white/[0.06]">
              {comparison.map((row, idx) => (
                <tr key={idx} className="hover:bg-violet-500/[0.04] transition-colors">
                  <td className="py-3 pr-4 font-semibold text-slate-900 dark:text-slate-100">{row.source}</td>
                  <td className="py-3 pr-4 text-slate-700 dark:text-slate-300">{row.methodology}</td>
                  <td className="py-3 pr-4 text-slate-700 dark:text-slate-300">{row.results}</td>
                  <td className="py-3 text-slate-600 dark:text-slate-400">{row.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* 4. Visually Distinct Research Gaps & Evidence Limitations */}
      {(gaps.length > 0 || limitations.length > 0) && (
        <div className="grid md:grid-cols-2 gap-4">
          <div className="rounded-2xl border border-indigo-500/25 bg-indigo-500/[0.05] backdrop-blur-md p-6">
            <h3 className="text-sm font-semibold mb-3 flex items-center gap-2 text-indigo-600 dark:text-indigo-300">
              <Compass className="w-4 h-4" />
              Research Gaps & Open Frontiers
            </h3>
            <ul className="space-y-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300 list-disc pl-4">
              {gaps.map((g, i) => (
                <li key={i}>{g}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-2xl border border-amber-500/25 bg-amber-500/[0.05] backdrop-blur-md p-6">
            <h3 className="text-sm font-semibold mb-3 flex items-center gap-2 text-amber-600 dark:text-amber-300">
              <AlertTriangle className="w-4 h-4" />
              Evidence & Study Limitations
            </h3>
            <ul className="space-y-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300 list-disc pl-4">
              {limitations.map((l, i) => (
                <li key={i}>{l}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* 5. Expandable Citations & Evidence Cards */}
      <div className="glass-panel rounded-2xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h3 className="text-sm font-semibold flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-violet-400" />
            Citations & Evidence Cards ({res.citations.length})
          </h3>
          {res.citations.length > 0 && (
            <button
              type="button"
              onClick={() => {
                const allOpen = res.citations.every((c) => expandedCitations[c.number]);
                const next: Record<number, boolean> = {};
                res.citations.forEach((c) => {
                  next[c.number] = !allOpen;
                });
                setExpandedCitations(next);
              }}
              className="text-xs text-violet-600 dark:text-violet-400 hover:underline"
            >
              {res.citations.every((c) => expandedCitations[c.number]) ? "Collapse all" : "Expand all excerpts"}
            </button>
          )}
        </div>
        {res.citations.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-slate-400">
            No verified citations recorded for this session.
          </p>
        ) : (
          <div className="space-y-3">
            {res.citations.map((c) => (
              <CitationEvidenceCard
                key={c.id}
                citation={c}
                highlighted={highlightedCitation === c.number}
                expanded={!!expandedCitations[c.number]}
                onToggle={() =>
                  setExpandedCitations((prev) => ({ ...prev, [c.number]: !prev[c.number] }))
                }
              />
            ))}
          </div>
        )}
      </div>

      {/* 7. Discovered & Analyzed Literature */}
      {session.papers.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-sm font-semibold px-1">
            Discovered & Analyzed Literature ({session.papers.length})
          </h3>
          <div className="grid gap-3">
            {session.papers.map((p) => (
              <PaperCard key={p.id} paper={p} />
            ))}
          </div>
        </div>
      )}

      {/* 9. Premium Contextual Follow-up Conversation Interface */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-violet-500/15 border border-violet-500/25 flex items-center justify-center text-violet-400">
              <MessageSquare className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold">Contextual Follow-up Conversation</h3>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Ask deeper questions grounded in this session&apos;s retrieved sources
              </p>
            </div>
          </div>
        </div>

        {chatMessages.length === 0 ? (
          <div className="flex flex-wrap gap-2">
            {[
              "What are the primary methodological limitations across these sources?",
              "Which evaluation benchmarks or datasets were used?",
            ].map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => setFollowup(prompt)}
                className="text-xs px-3 py-1.5 rounded-full border border-slate-200/80 dark:border-white/10 bg-slate-100/50 dark:bg-white/[0.02] text-slate-600 dark:text-slate-300 hover:border-violet-500/40 hover:text-violet-600 dark:hover:text-violet-300 transition-colors"
              >
                {prompt}
              </button>
            ))}
          </div>
        ) : (
          <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
            {chatMessages.map((m) => (
              <div
                key={m.id}
                className={`p-4 rounded-2xl text-xs sm:text-sm leading-relaxed ${
                  m.role === "user"
                    ? "bg-gradient-to-br from-violet-600 to-indigo-600 text-white ml-6 sm:ml-14 shadow-md"
                    : "bg-slate-100/80 dark:bg-white/[0.035] border border-slate-200/70 dark:border-white/[0.08] text-slate-800 dark:text-slate-200 mr-6 sm:mr-14"
                }`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-semibold uppercase tracking-wider text-[10px] opacity-75">
                    {m.role === "user" ? "Researcher" : "OmniAgent"}
                  </span>
                  <span className="text-[10px] font-mono opacity-60">
                    {new Date(m.created_at).toLocaleTimeString()}
                  </span>
                </div>
                <div className="whitespace-pre-line">{m.content}</div>
                {m.role === "assistant" && m.meta?.live_discovery?.executed && (
                  <div className="mt-3 pt-2.5 border-t border-slate-200/60 dark:border-white/[0.07] space-y-1.5">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-cyan-600 dark:text-cyan-300">
                      Live Academic API Search ({m.meta.live_discovery.papers_count} ranked records)
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {m.meta.live_discovery.providers.map((ps, idx) => (
                        <span
                          key={`${ps.provider}-${idx}`}
                          title={ps.error || `${ps.count} results in ${ps.latency_ms ?? 0}ms`}
                          className={`text-[10px] font-mono px-2 py-0.5 rounded-md border ${
                            ps.status === "ok"
                              ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/25"
                              : ps.status === "rate_limited"
                              ? "bg-amber-500/15 text-amber-600 dark:text-amber-300 border-amber-500/30"
                              : "bg-rose-500/15 text-rose-600 dark:text-rose-300 border-rose-500/30"
                          }`}
                        >
                          {ps.provider}: {ps.status === "ok" ? `${ps.count} OK` : ps.status.replace("_", " ")}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                {m.role === "assistant" && m.meta?.sources && m.meta.sources.length > 0 && (
                  <div className="mt-3 pt-2.5 border-t border-slate-200/60 dark:border-white/[0.07] flex flex-wrap gap-1.5">
                    {m.meta.sources.slice(0, 8).map((s) => {
                      const isLive = s.evidence_origin === "live_academic_api";
                      const pillClass = isLive
                        ? "inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-md bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/25 hover:border-cyan-400"
                        : "inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-md bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/20";
                      const label = `[${s.number}] ${isLive ? "LIVE · " : ""}${s.title.slice(0, 40)}${
                        s.page_number ? ` (p.${s.page_number})` : ""
                      }`;
                      return s.url ? (
                        <a
                          key={s.number}
                          href={s.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className={pillClass}
                        >
                          {label}
                          <ExternalLink className="w-2.5 h-2.5 shrink-0" />
                        </a>
                      ) : (
                        <span key={s.number} className={pillClass}>
                          {label}
                        </span>
                      );
                    })}
                  </div>
                )}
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
          className="flex gap-2.5 pt-1"
        >
          <input
            value={followup}
            onChange={(e) => setFollowup(e.target.value)}
            placeholder="Ask a follow-up question grounded in these sources..."
            className="glass-input flex-1 text-sm px-4 py-2.5 rounded-xl"
          />
          <button
            type="submit"
            disabled={sendingChat || !followup.trim()}
            className="btn-cinematic inline-flex items-center gap-2 text-sm font-medium px-5 py-2.5 rounded-xl disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5" />
            {sendingChat ? "Thinking..." : "Ask"}
          </button>
        </form>
      </div>
    </motion.div>
  );
}
