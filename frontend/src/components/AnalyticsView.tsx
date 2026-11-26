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
import { Activity, Cpu, Database, Layers, Moon, ShieldCheck, Sun, User as UserIcon } from "lucide-react";
import type { AnalyticsData, SystemHealth, User } from "@/types/omniagent";

export function AnalyticsView({
  analytics,
  health,
  user,
  dark,
  onToggleTheme,
}: {
  analytics: AnalyticsData | null;
  health: SystemHealth | null;
  user: User;
  dark: boolean;
  onToggleTheme: () => void;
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

  const providers = health?.configured_providers || [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight">Analytics & Workspace Settings</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Persisted research telemetry, multi-provider failover status, and account preferences
        </p>
      </div>

      {/* Violet-themed Analytics Charts */}
      <div className="grid lg:grid-cols-2 gap-5">
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h3 className="text-sm font-semibold">Academic Source Distribution</h3>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Papers discovered per repository
              </p>
            </div>
            <Activity className="w-4 h-4 text-violet-400" />
          </div>
          {sourceData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-slate-500 dark:text-slate-400 border border-dashed border-slate-300/60 dark:border-white/10 rounded-xl">
              Run an autonomous or combined research query to populate source analytics.
            </div>
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sourceData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#94a3b8" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "rgba(9, 11, 20, 0.94)",
                      borderColor: "rgba(139, 92, 246, 0.35)",
                      borderRadius: "12px",
                      color: "#f8fafc",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="count" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="glass-panel rounded-2xl p-6">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h3 className="text-sm font-semibold">Average Agent Execution Latency (s)</h3>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Measured per LangGraph pipeline stage
              </p>
            </div>
            <Cpu className="w-4 h-4 text-indigo-400" />
          </div>
          {agentData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-slate-500 dark:text-slate-400 border border-dashed border-slate-300/60 dark:border-white/10 rounded-xl">
              No agent execution timings recorded yet.
            </div>
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={agentData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="agent" tick={{ fontSize: 10, fill: "#94a3b8" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "rgba(9, 11, 20, 0.94)",
                      borderColor: "rgba(167, 139, 250, 0.35)",
                      borderRadius: "12px",
                      color: "#f8fafc",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="avg_time" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Account & Theme Settings */}
      <div className="grid md:grid-cols-2 gap-5">
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <UserIcon className="w-4 h-4 text-violet-400" />
            Account Profile
          </div>
          <div className="space-y-2.5 text-xs">
            <div className="flex justify-between py-2 border-b border-slate-200/60 dark:border-white/[0.06]">
              <span className="text-slate-500 dark:text-slate-400">Name</span>
              <span className="font-medium">{user.name}</span>
            </div>
            <div className="flex justify-between py-2 border-b border-slate-200/60 dark:border-white/[0.06]">
              <span className="text-slate-500 dark:text-slate-400">Email</span>
              <span className="font-mono">{user.email}</span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-slate-500 dark:text-slate-400">Member Since</span>
              <span className="font-mono">{new Date(user.created_at).toLocaleDateString()}</span>
            </div>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 flex flex-col justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold">Appearance & Interface Mode</h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Switch between OmniAgent Dark Cinematic and Light Editorial themes.
            </p>
          </div>
          <div className="flex items-center justify-between p-4 rounded-xl border border-slate-200/70 dark:border-white/[0.08] bg-slate-100/50 dark:bg-white/[0.02]">
            <div className="text-xs">
              <div className="font-semibold">{dark ? "Dark Cinematic" : "Light Editorial"}</div>
              <div className="text-slate-500 dark:text-slate-400">
                {dark ? "Midnight canvas with violet lighting" : "Clean frosted reading surface"}
              </div>
            </div>
            <button
              onClick={onToggleTheme}
              className="inline-flex items-center gap-2 text-xs font-medium px-3.5 py-2 rounded-xl border border-violet-500/35 bg-violet-500/10 text-violet-600 dark:text-violet-300 hover:bg-violet-500/20 transition-colors"
            >
              {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              Switch Theme
            </button>
          </div>
        </div>
      </div>

      {/* Multi-Provider & Infrastructure Status */}
      <div className="glass-panel rounded-2xl p-6 space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold">AI Infrastructure & Failover Chain</h3>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Live status reported by <code>/api/health</code>
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border border-emerald-500/25">
            <ShieldCheck className="w-3.5 h-3.5" />
            {health?.status || "unknown"}
          </span>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3.5 text-xs">
          <div className="glass-card rounded-xl p-4">
            <div className="text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-violet-400" /> Primary Model
            </div>
            <div className="font-semibold mt-1.5 truncate">
              {health?.llm_configured ? health.llm_model : "Not configured"}
            </div>
          </div>

          <div className="glass-card rounded-xl p-4">
            <div className="text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-indigo-400" /> Embeddings
            </div>
            <div className="font-semibold mt-1.5 capitalize">
              {health?.embedding_provider || "local"} (SentenceTransformers)
            </div>
          </div>

          <div className="glass-card rounded-xl p-4">
            <div className="text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-violet-300" /> Vector Store
            </div>
            <div className="font-semibold mt-1.5 capitalize">
              {health?.vector_backend || "chroma"}
            </div>
          </div>

          <div className="glass-card rounded-xl p-4">
            <div className="text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-emerald-400" /> Failover Stack
            </div>
            <div className="font-semibold mt-1.5">
              {providers.length > 0 ? `${providers.length} providers configured` : "Single / None"}
            </div>
          </div>
        </div>

        {providers.length > 0 && (
          <div className="pt-1">
            <div className="text-[11px] uppercase tracking-wider font-semibold text-slate-500 dark:text-slate-400 mb-2.5">
              Failover Priority Order
            </div>
            <div className="flex flex-wrap gap-2.5">
              {providers.map((p, idx) => (
                <div
                  key={p.name}
                  className="inline-flex items-center gap-2 px-3 py-2 rounded-xl border border-slate-200/70 dark:border-white/10 bg-slate-100/60 dark:bg-white/[0.025] text-xs"
                >
                  <span className="w-5 h-5 rounded-full bg-violet-500/20 text-violet-600 dark:text-violet-300 font-mono text-[10px] font-bold flex items-center justify-center">
                    {idx + 1}
                  </span>
                  <span className="font-semibold capitalize">{p.name}</span>
                  <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {p.model}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
