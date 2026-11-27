"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Circle,
  Clock,
  Cpu,
  FileOutput,
  FileSearch,
  GitCompare,
  Layers,
  Loader2,
  Scale,
  ShieldCheck,
  SkipForward,
  Sparkles,
  XCircle,
} from "lucide-react";
import type { AgentExecution, ResearchMode } from "@/types/omniagent";

const AGENTS = [
  {
    key: "research_discovery",
    step: "01",
    label: "Research Discovery",
    desc: "Query expansion & repository search",
    icon: BookOpen,
  },
  {
    key: "document_analysis",
    step: "02",
    label: "Document Analysis",
    desc: "PDF extraction & semantic chunking",
    icon: FileSearch,
  },
  {
    key: "knowledge_retrieval",
    step: "03",
    label: "Knowledge Retrieval",
    desc: "ChromaDB semantic similarity search",
    icon: Cpu,
  },
  {
    key: "critical_analysis",
    step: "04",
    label: "Critical Analysis",
    desc: "Cross-paper comparison & gap detection",
    icon: GitCompare,
  },
  {
    key: "synthesis",
    step: "05",
    label: "Synthesis",
    desc: "Citation-backed knowledge synthesis",
    icon: Sparkles,
  },
  {
    key: "verification",
    step: "06",
    label: "Verification",
    desc: "Claim auditing & citation validation",
    icon: ShieldCheck,
  },
  {
    key: "report_generation",
    step: "07",
    label: "Report Generation",
    desc: "Markdown, JSON & PDF compilation",
    icon: FileOutput,
  },
] as const;

export interface LiveAgentState {
  status: string;
  elapsed?: number;
  error?: string;
  provider?: string;
  model?: string;
  fallback_from?: string;
}

export function AgentActivityPanel({
  mode,
  executions,
  liveStates,
  status,
}: {
  mode: ResearchMode;
  executions: AgentExecution[];
  liveStates: Record<string, LiveAgentState>;
  status: string;
}) {
  const [selectedAgent, setSelectedAgent] = useState<string | null>(null);

  const execMap = new Map<string, AgentExecution>();
  executions.forEach((e) => execMap.set(e.agent_name, e));

  const getNodeInfo = (key: string) => {
    const isSkipped = mode === "documents" && key === "research_discovery";
    const live = liveStates[key];
    const dbEx = execMap.get(key);
    const state = isSkipped ? "skipped" : live?.status || dbEx?.execution_status || "pending";
    const elapsed = live?.elapsed ?? dbEx?.execution_time;
    const error = live?.error ?? dbEx?.error_message ?? undefined;
    const detail = (dbEx?.detail || {}) as Record<string, unknown>;
    const provider = live?.provider || (typeof detail.llm_provider === "string" ? detail.llm_provider : undefined);
    const model = live?.model || (typeof detail.llm_model === "string" ? detail.llm_model : undefined);
    const fallbackFrom =
      live?.fallback_from || (typeof detail.fallback_from === "string" ? detail.fallback_from : undefined);
    const extraDetail = Object.entries(detail).filter(
      ([k]) => k !== "llm_provider" && k !== "llm_model" && k !== "fallback_from"
    );
    return { state, elapsed, error, provider, model, fallbackFrom, extraDetail, startedAt: dbEx?.started_at };
  };

  const resolvedCount = AGENTS.filter((ag) => {
    const { state } = getNodeInfo(ag.key);
    return state === "completed" || state === "skipped";
  }).length;

  const progressPct = Math.round((resolvedCount / AGENTS.length) * 100);
  const selectedMeta = AGENTS.find((a) => a.key === selectedAgent);
  const selectedInfo = selectedAgent ? getNodeInfo(selectedAgent) : null;

  return (
    <div className="glass-panel rounded-2xl p-5 sm:p-6 relative overflow-hidden">
      <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet-500/60 to-transparent" />

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-violet-500/15 border border-violet-500/30 flex items-center justify-center text-violet-400 shadow-[0_0_20px_-6px_rgba(139,92,246,0.5)]">
            <Scale className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold tracking-tight">
              Seven-Agent LangGraph Execution Pipeline
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {resolvedCount} of {AGENTS.length} stages resolved ({progressPct}%) • Select any agent node to inspect telemetry
            </p>
          </div>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1 rounded-full border capitalize ${
            status === "completed"
              ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/30"
              : status === "quota_exhausted"
              ? "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/30"
              : status === "failed"
              ? "bg-rose-500/10 text-rose-600 dark:text-rose-300 border-rose-500/30"
              : "bg-violet-500/15 text-violet-600 dark:text-violet-300 border-violet-500/35"
          }`}
        >
          {(status === "running" || status === "pending") && (
            <span className="w-1.5 h-1.5 rounded-full bg-violet-400 animate-pulse" />
          )}
          {status.replace("_", " ")}
        </span>
      </div>

      {/* Progress Rail */}
      <div className="h-1 w-full rounded-full bg-slate-200/70 dark:bg-white/[0.06] overflow-hidden mb-5">
        <motion.div
          className="h-full rounded-full bg-gradient-to-r from-indigo-500 via-violet-500 to-violet-300"
          initial={{ width: 0 }}
          animate={{ width: `${progressPct}%` }}
          transition={{ duration: 0.45, ease: "easeOut" }}
        />
      </div>

      {/* Connected 7-Agent Nodes */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-3 relative">
        {AGENTS.map((ag, idx) => {
          const Icon = ag.icon;
          const info = getNodeInfo(ag.key);
          const isSelected = selectedAgent === ag.key;

          const cardTone =
            info.state === "running"
              ? "border-violet-500/70 shadow-[0_0_30px_-8px_rgba(139,92,246,0.75)] bg-violet-500/[0.11]"
              : info.state === "completed"
              ? "border-violet-500/25 bg-violet-500/[0.035]"
              : info.state === "quota_exhausted"
              ? "border-amber-500/45 bg-amber-500/[0.07]"
              : info.state === "failed"
              ? "border-rose-500/45 bg-rose-500/[0.07]"
              : "border-slate-200/70 dark:border-white/[0.07] bg-slate-50/40 dark:bg-white/[0.015]";

          return (
            <div key={ag.key} className="relative flex items-stretch">
              <motion.button
                type="button"
                onClick={() => setSelectedAgent(isSelected ? null : ag.key)}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: idx * 0.03 }}
                className={`w-full text-left rounded-xl border p-3.5 flex flex-col justify-between gap-2.5 transition-all hover:border-violet-400/60 ${cardTone} ${
                  isSelected ? "ring-2 ring-violet-500/60" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`w-6 h-6 rounded-lg font-mono text-[10px] font-semibold flex items-center justify-center border ${
                      info.state === "running"
                        ? "bg-violet-500/25 text-violet-200 border-violet-400/50"
                        : info.state === "completed"
                        ? "bg-violet-500/15 text-violet-500 dark:text-violet-300 border-violet-500/25"
                        : "bg-slate-200/60 dark:bg-white/[0.04] text-slate-500 dark:text-slate-400 border-transparent"
                    }`}
                  >
                    {ag.step}
                  </span>
                  <div className="flex items-center gap-1">
                    {info.state === "completed" ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    ) : info.state === "running" ? (
                      <Loader2 className="w-3.5 h-3.5 text-violet-400 animate-spin" />
                    ) : info.state === "quota_exhausted" ? (
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
                    ) : info.state === "failed" ? (
                      <XCircle className="w-3.5 h-3.5 text-rose-400" />
                    ) : info.state === "skipped" ? (
                      <SkipForward className="w-3.5 h-3.5 text-slate-400" />
                    ) : (
                      <Circle className="w-3.5 h-3.5 text-slate-300 dark:text-slate-700" />
                    )}
                    <ChevronDown
                      className={`w-3 h-3 text-slate-400 transition-transform ${isSelected ? "rotate-180" : ""}`}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center gap-1.5">
                    <Icon className={`w-3.5 h-3.5 shrink-0 ${info.state === "running" ? "text-violet-400" : "text-slate-400"}`} />
                    <span className="text-xs font-semibold leading-tight truncate">{ag.label}</span>
                  </div>
                  <p className="text-[11px] leading-snug text-slate-500 dark:text-slate-400 line-clamp-2">
                    {ag.desc}
                  </p>
                </div>

                <div className="pt-2 border-t border-slate-200/60 dark:border-white/[0.06] flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono">
                  {info.state === "skipped" ? (
                    <span className="text-slate-400">skipped</span>
                  ) : info.elapsed !== undefined && info.elapsed > 0 ? (
                    <span className="text-slate-500 dark:text-slate-300">{info.elapsed.toFixed(2)}s</span>
                  ) : (
                    <span className="text-slate-400 dark:text-slate-600">{info.state}</span>
                  )}
                  {info.provider && (
                    <span className="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/20 truncate max-w-[85px]">
                      {info.provider}
                    </span>
                  )}
                </div>

                {info.fallbackFrom && (
                  <div className="text-[10px] text-indigo-500 dark:text-indigo-300 truncate font-mono">
                    {info.fallbackFrom} → {info.provider}
                  </div>
                )}
              </motion.button>

              {/* Animated connection bridge on xl screens */}
              {idx < AGENTS.length - 1 && (
                <div className="hidden xl:flex items-center -right-3 top-1/2 -translate-y-1/2 absolute z-10 pointer-events-none">
                  <div
                    className={`w-3 h-[2px] rounded-full transition-all ${
                      info.state === "completed" || info.state === "skipped"
                        ? "bg-gradient-to-r from-violet-500 to-indigo-400 shadow-[0_0_8px_rgba(139,92,246,0.7)]"
                        : info.state === "running"
                        ? "bg-violet-400 animate-pulse"
                        : "bg-slate-300/40 dark:bg-white/10"
                    }`}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Professional Agent Telemetry Inspector */}
      <AnimatePresence>
        {selectedMeta && selectedInfo && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="overflow-hidden"
          >
            <div className="mt-5 rounded-2xl border border-violet-500/30 bg-slate-100/75 dark:bg-[#070912]/90 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-200/70 dark:border-white/[0.07]">
                <div className="flex items-center gap-2.5">
                  <span className="px-2 py-0.5 rounded-md bg-violet-500/20 text-violet-600 dark:text-violet-300 font-mono text-xs font-semibold">
                    STAGE {selectedMeta.step}
                  </span>
                  <h4 className="text-sm font-semibold">{selectedMeta.label} — Telemetry Inspector</h4>
                </div>
                {selectedInfo.startedAt && (
                  <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                    Recorded: {new Date(selectedInfo.startedAt).toLocaleTimeString()}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="rounded-xl p-3 border border-slate-200/70 dark:border-white/[0.07] bg-white/60 dark:bg-white/[0.02]">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
                    <Activity className="w-3 h-3 text-violet-400" /> Execution Status
                  </div>
                  <div className="font-semibold mt-1 capitalize">{selectedInfo.state.replace("_", " ")}</div>
                </div>

                <div className="rounded-xl p-3 border border-slate-200/70 dark:border-white/[0.07] bg-white/60 dark:bg-white/[0.02]">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
                    <Clock className="w-3 h-3 text-indigo-400" /> Duration
                  </div>
                  <div className="font-mono font-semibold mt-1">
                    {selectedInfo.elapsed !== undefined ? `${selectedInfo.elapsed.toFixed(3)}s` : "—"}
                  </div>
                </div>

                <div className="rounded-xl p-3 border border-slate-200/70 dark:border-white/[0.07] bg-white/60 dark:bg-white/[0.02]">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
                    <Cpu className="w-3 h-3 text-violet-300" /> Provider & Model
                  </div>
                  <div className="font-mono text-[11px] font-semibold mt-1 truncate">
                    {selectedInfo.provider
                      ? `${selectedInfo.provider}${selectedInfo.model ? ` / ${selectedInfo.model}` : ""}`
                      : "Deterministic / Local"}
                  </div>
                </div>

                <div className="rounded-xl p-3 border border-slate-200/70 dark:border-white/[0.07] bg-white/60 dark:bg-white/[0.02]">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
                    <Layers className="w-3 h-3 text-emerald-400" /> Failover Routing
                  </div>
                  <div className="font-mono text-[11px] font-semibold mt-1 flex items-center gap-1 truncate">
                    {selectedInfo.fallbackFrom ? (
                      <>
                        <span>{selectedInfo.fallbackFrom}</span>
                        <ArrowRight className="w-3 h-3 text-violet-400 shrink-0" />
                        <span>{selectedInfo.provider}</span>
                      </>
                    ) : (
                      <span>Direct (no failover)</span>
                    )}
                  </div>
                </div>
              </div>

              {selectedInfo.error && (
                <div className="p-3 rounded-xl border border-rose-500/30 bg-rose-500/10 text-xs text-rose-600 dark:text-rose-300">
                  <strong>Error Detail:</strong> {selectedInfo.error}
                </div>
              )}

              {selectedInfo.extraDetail.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {selectedInfo.extraDetail.map(([k, v]) => {
                    if (k === "providers" && Array.isArray(v)) {
                      return v.map((item, idx) => {
                        const ps = (item || {}) as Record<string, unknown>;
                        const prov = String(ps.provider ?? "provider");
                        const st = String(ps.status ?? "unknown");
                        const cnt = typeof ps.count === "number" ? ps.count : 0;
                        const ms = typeof ps.latency_ms === "number" ? `${Math.round(ps.latency_ms)}ms` : "";
                        const cachedTag = ps.cached ? " cached" : "";
                        const tone =
                          st === "ok"
                            ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/25"
                            : st === "rate_limited"
                            ? "bg-amber-500/15 text-amber-600 dark:text-amber-300 border-amber-500/30"
                            : "bg-rose-500/15 text-rose-600 dark:text-rose-300 border-rose-500/30";
                        return (
                          <span
                            key={`prov-${prov}-${idx}`}
                            title={typeof ps.error === "string" ? ps.error : undefined}
                            className={`px-2.5 py-1 rounded-lg border font-mono text-[11px] ${tone}`}
                          >
                            {prov}: {st === "ok" ? `${cnt} OK` : st.replace(/_/g, " ")}
                            {ms ? ` (${ms}${cachedTag})` : ""}
                          </span>
                        );
                      });
                    }
                    const formatted =
                      typeof v === "object" && v !== null ? JSON.stringify(v) : String(v);
                    return (
                      <span
                        key={k}
                        className="px-2.5 py-1 rounded-lg bg-white/70 dark:bg-white/[0.04] border border-slate-200/70 dark:border-white/[0.08] font-mono text-[11px]"
                      >
                        <span className="text-slate-400">{k.replace(/_/g, " ")}:</span> {formatted}
                      </span>
                    );
                  })}
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
