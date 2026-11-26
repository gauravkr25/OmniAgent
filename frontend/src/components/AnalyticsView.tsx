"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AnalyticsData, SystemHealth } from "@/types/omniagent";

export function AnalyticsView({
  analytics,
  health,
}: {
  analytics: AnalyticsData | null;
  health: SystemHealth | null;
}) {
  const sourceData = Object.entries(analytics?.sources_breakdown || {}).map(([name, count]) => ({
    name: name.replace("_", " "),
    count,
  }));

  const agentData = (analytics?.agent_stats || []).map((a) => ({
    agent: a.agent.replace("_", " "),
    avg_time: a.avg_time,
    runs: a.runs,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold">Research Analytics & System Configuration</h2>
        <p className="text-xs text-slate-500 dark:text-zinc-400">
          Live metrics computed from stored PostgreSQL / SQLite research sessions and agent executions
        </p>
      </div>

      <div className="grid md:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
          <h3 className="text-sm font-semibold mb-4">Paper Sources Used</h3>
          {sourceData.length === 0 ? (
            <p className="text-xs text-slate-500">Run an autonomous research query to populate source statistics.</p>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sourceData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#33415533" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
          <h3 className="text-sm font-semibold mb-4">Average Agent Execution Time (seconds)</h3>
          {agentData.length === 0 ? (
            <p className="text-xs text-slate-500">No agent execution data recorded yet.</p>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={agentData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#33415533" />
                  <XAxis dataKey="agent" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="avg_time" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5">
        <h3 className="text-sm font-semibold mb-3">Backend & AI Provider Status</h3>
        <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-4 text-xs">
          <div className="p-3 rounded-lg bg-slate-50 dark:bg-zinc-950/60 border border-slate-100 dark:border-zinc-800">
            <div className="text-slate-500 dark:text-zinc-400">API Status</div>
            <div className="font-semibold mt-1">{health?.status || "unknown"}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-50 dark:bg-zinc-950/60 border border-slate-100 dark:border-zinc-800">
            <div className="text-slate-500 dark:text-zinc-400">LLM Provider</div>
            <div className="font-semibold mt-1">
              {health?.llm_configured ? `Configured (${health.llm_model})` : "Not configured"}
            </div>
          </div>
          <div className="p-3 rounded-lg bg-slate-50 dark:bg-zinc-950/60 border border-slate-100 dark:border-zinc-800">
            <div className="text-slate-500 dark:text-zinc-400">Embeddings</div>
            <div className="font-semibold mt-1">{health?.embedding_provider || "local"}</div>
          </div>
          <div className="p-3 rounded-lg bg-slate-50 dark:bg-zinc-950/60 border border-slate-100 dark:border-zinc-800">
            <div className="text-slate-500 dark:text-zinc-400">Vector Store</div>
            <div className="font-semibold mt-1">{health?.vector_backend || "chroma"}</div>
          </div>
        </div>
      </div>
    </div>
  );
}
