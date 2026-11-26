"use client";

import { AlertTriangle, CheckCircle2, Circle, Loader2, SkipForward, XCircle } from "lucide-react";
import { motion } from "framer-motion";
import type { AgentExecution, ResearchMode } from "@/types/omniagent";

const AGENTS: { key: string; label: string; desc: string }[] = [
  { key: "research_discovery", label: "Research Discovery", desc: "Expanding queries & searching arXiv, Semantic Scholar, Crossref" },
  { key: "document_analysis", label: "Document Analysis", desc: "Extracting PDF text, semantic chunking & generating embeddings" },
  { key: "knowledge_retrieval", label: "Knowledge Retrieval", desc: "Semantic similarity search across papers & user documents" },
  { key: "critical_analysis", label: "Critical Analysis", desc: "Comparing methodologies, detecting conflicts & research gaps" },
  { key: "synthesis", label: "Synthesis", desc: "Combining evidence into structured citation-backed answer" },
  { key: "verification", label: "Verification", desc: "Auditing claims against evidence & validating citations" },
  { key: "report_generation", label: "Report Generation", desc: "Compiling structured Markdown & downloadable PDF report" },
];

export function AgentActivityPanel({
  mode,
  executions,
  liveStates,
  status,
}: {
  mode: ResearchMode;
  executions: AgentExecution[];
  liveStates: Record<string, { status: string; elapsed?: number; error?: string }>;
  status: string;
}) {
  const execMap = new Map<string, AgentExecution>();
  executions.forEach((e) => execMap.set(e.agent_name, e));

  return (
    <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
            Multi-Agent LangGraph Pipeline
          </h3>
          <p className="text-xs text-slate-500 dark:text-zinc-400">
            Real-time execution telemetry via Server-Sent Events
          </p>
        </div>
        <span
          className={`text-xs font-medium px-2.5 py-1 rounded-full border ${
            status === "completed"
              ? "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-800"
              : status === "quota_exhausted"
              ? "bg-amber-50 text-amber-800 border-amber-300 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800"
              : status === "failed"
              ? "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/50 dark:text-rose-300 dark:border-rose-800"
              : "bg-sky-50 text-sky-700 border-sky-200 dark:bg-sky-950/50 dark:text-sky-300 dark:border-sky-800"
          }`}
        >
          {status}
        </span>
      </div>

      <div className="space-y-2.5">
        {AGENTS.map((ag, idx) => {
          const isSkipped = mode === "documents" && ag.key === "research_discovery";
          const live = liveStates[ag.key];
          const dbEx = execMap.get(ag.key);
          const state = isSkipped
            ? "skipped"
            : live?.status || dbEx?.execution_status || "pending";
          const elapsed = live?.elapsed ?? dbEx?.execution_time;
          const err = live?.error ?? dbEx?.error_message;

          return (
            <motion.div
              key={ag.key}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.03 }}
              className="flex items-start gap-3 p-2.5 rounded-lg border border-slate-100 dark:border-zinc-800/80 bg-slate-50/60 dark:bg-zinc-950/40"
            >
              <div className="mt-0.5 shrink-0">
                {state === "completed" ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                ) : state === "running" ? (
                  <Loader2 className="w-4 h-4 text-sky-500 animate-spin" />
                ) : state === "quota_exhausted" ? (
                  <AlertTriangle className="w-4 h-4 text-amber-500" />
                ) : state === "failed" ? (
                  <XCircle className="w-4 h-4 text-rose-500" />
                ) : state === "skipped" ? (
                  <SkipForward className="w-4 h-4 text-slate-400" />
                ) : (
                  <Circle className="w-4 h-4 text-slate-300 dark:text-zinc-700" />
                )}
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-800 dark:text-zinc-200">
                    {ag.label}
                  </span>
                  {elapsed !== undefined && elapsed > 0 && (
                    <span className="text-[11px] font-mono text-slate-500 dark:text-zinc-400">
                      {elapsed.toFixed(2)}s
                    </span>
                  )}
                  {state === "skipped" && (
                    <span className="text-[11px] text-slate-400">skipped (doc mode)</span>
                  )}
                </div>
                <p className="text-[11px] text-slate-500 dark:text-zinc-400 truncate">{ag.desc}</p>
                {err && (
                  <p className="text-[11px] text-rose-600 dark:text-rose-400 mt-1">{err}</p>
                )}
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
