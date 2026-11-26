"use client";

import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  FileText,
  FolderOpen,
  History,
  LogOut,
  Menu,
  Moon,
  Plus,
  Search,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { AgentActivityPanel } from "@/components/AgentActivityPanel";
import { AnalyticsView } from "@/components/AnalyticsView";
import { ResearchResultsView } from "@/components/ResearchResultsView";
import { api, getToken, setToken } from "@/services/api";
import type {
  AnalyticsData,
  ChatMessage,
  DocumentItem,
  ResearchHistoryItem,
  ResearchMode,
  ResearchSession,
  SystemHealth,
  User,
} from "@/types/omniagent";

type NavTab = "research" | "history" | "documents" | "reports" | "settings";

const SUGGESTED_QUERIES = [
  "What are the latest advancements in Retrieval-Augmented Generation?",
  "Compare agentic tool-use frameworks and multi-agent planning methods in LLMs.",
  "What are the primary evaluation benchmarks and hallucination mitigation strategies for RAG?",
];

export default function OmniAgentApp() {
  const [user, setUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authLoading, setAuthLoading] = useState(false);

  const [dark, setDark] = useState(true);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [tab, setTab] = useState<NavTab>("research");

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<ResearchMode>("autonomous");
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [activeSession, setActiveSession] = useState<ResearchSession | null>(null);
  const [liveStates, setLiveStates] = useState<Record<string, { status: string; elapsed?: number; error?: string }>>({});
  const [submitting, setSubmitting] = useState(false);
  const [researchError, setResearchError] = useState<string | null>(null);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docSearch, setDocSearch] = useState("");
  const [uploading, setUploading] = useState(false);
  const [history, setHistory] = useState<ResearchHistoryItem[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsData | null>(null);
  const [health, setHealth] = useState<SystemHealth | null>(null);

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [sendingChat, setSendingChat] = useState(false);

  const sseAbortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    (async () => {
      try {
        const h = await api.health();
        setHealth(h);
      } catch {
        /* backend may be starting */
      }
      if (getToken()) {
        try {
          const me = await api.me();
          setUser(me);
        } catch {
          setToken(null);
        }
      }
      setAuthChecked(true);
    })();
  }, []);

  const refreshWorkspaceData = async () => {
    try {
      const [docs, hist, an] = await Promise.all([
        api.listDocuments(),
        api.getHistory(),
        api.getAnalytics(),
      ]);
      setDocuments(docs);
      setHistory(hist);
      setAnalytics(an);
    } catch {
      /* ignore transient */
    }
  };

  useEffect(() => {
    if (user) refreshWorkspaceData();
  }, [user]);

  useEffect(() => {
    return () => sseAbortRef.current?.abort();
  }, []);

  useEffect(() => {
    if (!activeSession || (activeSession.status !== "pending" && activeSession.status !== "running")) {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const updated = await api.getResearch(activeSession.id);
        setActiveSession(updated);
        if (updated.status === "completed" || updated.status === "failed" || updated.status === "quota_exhausted") {
          refreshWorkspaceData();
        }
      } catch {
        /* ignore transient poll error */
      }
    }, 3500);
    return () => clearInterval(timer);
  }, [activeSession?.id, activeSession?.status]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthLoading(true);
    try {
      const res =
        authMode === "register"
          ? await api.register(authName, authEmail, authPassword)
          : await api.login(authEmail, authPassword);
      setToken(res.access_token);
      setUser(res.user);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setAuthLoading(false);
    }
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      /* ignore */
    }
    setToken(null);
    setUser(null);
    setActiveSession(null);
  };

  const openSession = async (sessionId: string) => {
    sseAbortRef.current?.abort();
    setLiveStates({});
    setResearchError(null);
    const [sess, chats] = await Promise.all([
      api.getResearch(sessionId),
      api.getChatHistory(sessionId),
    ]);
    setActiveSession(sess);
    setChatMessages(chats);
    setTab("research");

    if (sess.status === "pending" || sess.status === "running") {
      subscribeToSession(sess.id);
    }
  };

  const subscribeToSession = (sessionId: string) => {
    sseAbortRef.current?.abort();
    const ctrl = new AbortController();
    sseAbortRef.current = ctrl;

    api.streamResearchEvents(
      sessionId,
      async (ev) => {
        if (ev.type === "agent_started" && ev.agent) {
          setLiveStates((prev) => ({ ...prev, [ev.agent!]: { status: "running" } }));
        } else if (ev.type === "agent_completed" && ev.agent) {
          setLiveStates((prev) => ({
            ...prev,
            [ev.agent!]: { status: "completed", elapsed: ev.elapsed },
          }));
        } else if (ev.type === "agent_failed" && ev.agent) {
          setLiveStates((prev) => ({
            ...prev,
            [ev.agent!]: { status: "failed", error: ev.error },
          }));
        } else if (ev.type === "agent_quota_exhausted" && ev.agent) {
          setLiveStates((prev) => ({
            ...prev,
            [ev.agent!]: { status: "quota_exhausted", error: ev.error },
          }));
        } else if (
          ev.type === "session_completed" ||
          ev.type === "session_failed" ||
          ev.type === "session_quota_exhausted"
        ) {
          const updated = await api.getResearch(sessionId);
          setActiveSession(updated);
          refreshWorkspaceData();
        }
      },
      ctrl.signal
    );
  };

  const handleStartResearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || submitting) return;
    setResearchError(null);
    setSubmitting(true);
    setLiveStates({});
    setChatMessages([]);
    try {
      const sess = await api.startResearch({
        query: query.trim(),
        research_mode: mode,
        document_ids: selectedDocIds,
      });
      setActiveSession(sess);
      subscribeToSession(sess.id);
    } catch (err) {
      setResearchError(err instanceof Error ? err.message : "Failed to start research");
    } finally {
      setSubmitting(false);
    }
  };

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setResearchError(null);
    try {
      const uploaded = await api.uploadDocuments(Array.from(files));
      setSelectedDocIds((prev) => Array.from(new Set([...prev, ...uploaded.map((d) => d.id)])));
      await refreshWorkspaceData();
    } catch (err) {
      setResearchError(err instanceof Error ? err.message : "PDF upload failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDeleteDoc = async (id: string) => {
    await api.deleteDocument(id);
    setSelectedDocIds((prev) => prev.filter((x) => x !== id));
    await refreshWorkspaceData();
  };

  const handleSendFollowup = async (msg: string) => {
    if (!activeSession) return;
    setSendingChat(true);
    try {
      await api.sendChat(activeSession.id, msg);
      const msgs = await api.getChatHistory(activeSession.id);
      setChatMessages(msgs);
    } finally {
      setSendingChat(false);
    }
  };

  if (!authChecked) {
    return (
      <div className="min-h-screen flex items-center justify-center text-sm text-slate-500">
        Initializing OmniAgent...
      </div>
    );
  }

  if (!user) {
    return (
      <div className="min-h-screen flex items-center justify-center p-4 bg-slate-50 dark:bg-zinc-950">
        <div className="w-full max-w-md rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-7 shadow-sm">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-lg bg-slate-900 dark:bg-zinc-100 text-white dark:text-zinc-900 flex items-center justify-center font-bold">
                O
              </div>
              <div>
                <h1 className="text-base font-semibold">OmniAgent</h1>
                <p className="text-xs text-slate-500 dark:text-zinc-400">
                  Autonomous Knowledge Synthesis
                </p>
              </div>
            </div>
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-lg border border-slate-200 dark:border-zinc-700"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>

          <div className="flex gap-1 p-1 rounded-lg bg-slate-100 dark:bg-zinc-800 mb-5 text-xs font-medium">
            <button
              onClick={() => setAuthMode("login")}
              className={`flex-1 py-1.5 rounded-md ${
                authMode === "login" ? "bg-white dark:bg-zinc-900 shadow-sm" : "text-slate-500"
              }`}
            >
              Sign In
            </button>
            <button
              onClick={() => setAuthMode("register")}
              className={`flex-1 py-1.5 rounded-md ${
                authMode === "register" ? "bg-white dark:bg-zinc-900 shadow-sm" : "text-slate-500"
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleAuthSubmit} className="space-y-3.5">
            {authMode === "register" && (
              <div>
                <label className="block text-xs font-medium mb-1">Full Name</label>
                <input
                  required
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  className="w-full text-sm px-3 py-2 rounded-lg border border-slate-200 dark:border-zinc-700 bg-transparent"
                  placeholder="Dr. Ada Lovelace"
                />
              </div>
            )}
            <div>
              <label className="block text-xs font-medium mb-1">Email</label>
              <input
                type="email"
                required
                value={authEmail}
                onChange={(e) => setAuthEmail(e.target.value)}
                className="w-full text-sm px-3 py-2 rounded-lg border border-slate-200 dark:border-zinc-700 bg-transparent"
                placeholder="researcher@lab.org"
              />
            </div>
            <div>
              <label className="block text-xs font-medium mb-1">Password</label>
              <input
                type="password"
                required
                minLength={8}
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                className="w-full text-sm px-3 py-2 rounded-lg border border-slate-200 dark:border-zinc-700 bg-transparent"
                placeholder="Minimum 8 characters"
              />
            </div>
            {authError && (
              <p className="text-xs text-rose-600 dark:text-rose-400">{authError}</p>
            )}
            <button
              type="submit"
              disabled={authLoading}
              className="w-full py-2.5 rounded-lg text-sm font-medium bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 hover:opacity-90 disabled:opacity-50"
            >
              {authLoading ? "Please wait..." : authMode === "register" ? "Create Account" : "Sign In"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  const filteredDocs = documents.filter(
    (d) =>
      !docSearch.trim() ||
      d.filename.toLowerCase().includes(docSearch.toLowerCase()) ||
      (d.title || "").toLowerCase().includes(docSearch.toLowerCase())
  );

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-slate-50 dark:bg-zinc-950">
      {/* Mobile Header */}
      <header className="md:hidden flex items-center justify-between px-4 py-3 border-b border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-slate-900 dark:bg-zinc-100 text-white dark:text-zinc-900 flex items-center justify-center font-bold text-xs">
            O
          </div>
          <span className="text-sm font-semibold">OmniAgent</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setDark((d) => !d)}
            className="p-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
            aria-label="Toggle theme"
          >
            {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="p-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
            aria-label="Toggle navigation"
          >
            {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Sidebar */}
      <aside
        className={`${
          mobileMenuOpen ? "flex" : "hidden"
        } md:flex w-full md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60 flex-col`}
      >
        <div className="hidden md:flex p-4 border-b border-slate-200 dark:border-zinc-800 items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-slate-900 dark:bg-zinc-100 text-white dark:text-zinc-900 flex items-center justify-center font-bold text-sm">
              O
            </div>
            <div>
              <div className="text-sm font-semibold">OmniAgent</div>
              <div className="text-[11px] text-slate-500 dark:text-zinc-400">Research OS</div>
            </div>
          </div>
          <button
            onClick={() => setDark((d) => !d)}
            className="p-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
            aria-label="Toggle theme"
          >
            {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
        </div>

        <nav className="p-3 space-y-1 flex-1 text-sm">
          {[
            { id: "research" as const, label: "New Research", icon: Plus },
            { id: "history" as const, label: "Research History", icon: History },
            { id: "documents" as const, label: "My Documents", icon: FolderOpen },
            { id: "reports" as const, label: "Saved Reports", icon: FileText },
            { id: "settings" as const, label: "Analytics & Settings", icon: BarChart3 },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setTab(item.id);
                  setMobileMenuOpen(false);
                  if (item.id === "research" && activeSession?.status === "completed") {
                    setActiveSession(null);
                  }
                }}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left transition-colors ${
                  active
                    ? "bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 font-medium"
                    : "text-slate-600 dark:text-zinc-400 hover:bg-slate-100 dark:hover:bg-zinc-800/70"
                }`}
              >
                <Icon className="w-4 h-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-slate-200 dark:border-zinc-800 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-medium truncate">{user.name}</div>
            <div className="text-[11px] text-slate-500 dark:text-zinc-400 truncate">{user.email}</div>
          </div>
          <button
            onClick={handleLogout}
            className="p-1.5 rounded-md text-slate-500 hover:text-rose-500"
            title="Sign out"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-6 lg:p-8 max-w-6xl mx-auto w-full">
        {health && !health.llm_configured && (
          <div className="mb-5 p-3.5 rounded-xl border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/30 text-xs text-amber-900 dark:text-amber-200 flex items-center justify-between gap-3">
            <span>
              <strong>LLM Provider Not Configured:</strong> Set <code>LLM_API_KEY</code> in your backend <code>.env</code> to enable live multi-agent synthesis. PDF upload and indexing remain active.
            </span>
          </div>
        )}

        {tab === "research" && (
          <div className="space-y-6">
            {/* KPI Bar */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {[
                { label: "Research Sessions", value: analytics?.total_sessions ?? 0, icon: Activity },
                { label: "Papers Retrieved", value: analytics?.total_papers_retrieved ?? 0, icon: BookOpen },
                { label: "Uploaded PDFs", value: analytics?.ready_documents ?? 0, icon: FileText },
                { label: "Avg Runtime", value: `${analytics?.avg_processing_seconds ?? 0}s`, icon: Sparkles },
              ].map((stat) => {
                const Icon = stat.icon;
                return (
                  <div
                    key={stat.label}
                    className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-4"
                  >
                    <div className="flex items-center justify-between text-xs text-slate-500 dark:text-zinc-400">
                      <span>{stat.label}</span>
                      <Icon className="w-3.5 h-3.5" />
                    </div>
                    <div className="text-xl font-semibold mt-1">{stat.value}</div>
                  </div>
                );
              })}
            </div>

            {/* Query Input Card */}
            <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-6">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                <div>
                  <h1 className="text-lg font-semibold">Multi-Agent Research Workspace</h1>
                  <p className="text-xs text-slate-500 dark:text-zinc-400">
                    Discover academic literature, analyze uploaded PDFs, and synthesize verified answers.
                  </p>
                </div>
                <div className="flex gap-1 p-1 rounded-lg bg-slate-100 dark:bg-zinc-800 text-xs font-medium">
                  {(
                    [
                      { id: "autonomous", label: "Autonomous" },
                      { id: "documents", label: "My PDFs" },
                      { id: "combined", label: "Combined" },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setMode(m.id)}
                      className={`px-3 py-1.5 rounded-md transition-colors ${
                        mode === m.id
                          ? "bg-white dark:bg-zinc-900 shadow-sm text-slate-900 dark:text-zinc-100"
                          : "text-slate-500 dark:text-zinc-400"
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              <form onSubmit={handleStartResearch} className="space-y-4">
                <textarea
                  rows={3}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ask a complex research question (e.g., What are the latest advancements in Retrieval-Augmented Generation?)"
                  className="w-full text-sm p-3.5 rounded-xl border border-slate-200 dark:border-zinc-700 bg-slate-50/50 dark:bg-zinc-950/60 focus:outline-none focus:ring-2 focus:ring-slate-400"
                />

                {(mode === "documents" || mode === "combined") && (
                  <div className="p-3.5 rounded-xl border border-dashed border-slate-300 dark:border-zinc-700 bg-slate-50/40 dark:bg-zinc-950/40 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium">
                        Select PDFs ({selectedDocIds.length} selected)
                      </span>
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        disabled={uploading}
                        className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-md border border-slate-200 dark:border-zinc-700 hover:bg-white dark:hover:bg-zinc-800"
                      >
                        <Upload className="w-3.5 h-3.5" />
                        {uploading ? "Processing PDF..." : "Upload PDFs"}
                      </button>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".pdf,application/pdf"
                        multiple
                        className="hidden"
                        onChange={(e) => handleUploadFiles(e.target.files)}
                      />
                    </div>
                    {documents.length === 0 ? (
                      <p className="text-xs text-slate-500">No PDFs uploaded yet.</p>
                    ) : (
                      <div className="flex flex-wrap gap-2">
                        {documents
                          .filter((d) => d.processing_status === "ready")
                          .map((d) => {
                            const checked = selectedDocIds.includes(d.id);
                            return (
                              <button
                                key={d.id}
                                type="button"
                                onClick={() =>
                                  setSelectedDocIds((prev) =>
                                    checked ? prev.filter((x) => x !== d.id) : [...prev, d.id]
                                  )
                                }
                                className={`text-xs px-2.5 py-1 rounded-md border ${
                                  checked
                                    ? "bg-slate-900 text-white border-slate-900 dark:bg-zinc-100 dark:text-zinc-900"
                                    : "border-slate-200 dark:border-zinc-700"
                                }`}
                              >
                                {d.filename} ({d.page_count}p)
                              </button>
                            );
                          })}
                      </div>
                    )}
                  </div>
                )}

                {researchError && (
                  <p className="text-xs text-rose-600 dark:text-rose-400">{researchError}</p>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap gap-1.5">
                    {SUGGESTED_QUERIES.map((sq) => (
                      <button
                        key={sq}
                        type="button"
                        onClick={() => setQuery(sq)}
                        className="text-[11px] px-2.5 py-1 rounded-full border border-slate-200 dark:border-zinc-800 text-slate-600 dark:text-zinc-400 hover:bg-slate-100 dark:hover:bg-zinc-800 truncate max-w-xs"
                      >
                        {sq}
                      </button>
                    ))}
                  </div>
                  <button
                    type="submit"
                    disabled={submitting || !query.trim()}
                    className="inline-flex items-center gap-2 text-sm font-medium px-5 py-2.5 rounded-xl bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900 hover:opacity-90 disabled:opacity-50"
                  >
                    <Search className="w-4 h-4" />
                    {submitting ? "Launching Agents..." : "Start Research"}
                  </button>
                </div>
              </form>
            </div>

            {/* Active Session Progress & Results */}
            {activeSession && (
              <div className="space-y-6">
                <AgentActivityPanel
                  mode={activeSession.research_mode}
                  executions={activeSession.executions}
                  liveStates={liveStates}
                  status={activeSession.status}
                />
                {(activeSession.status === "failed" || activeSession.status === "quota_exhausted") &&
                  activeSession.error_message && (
                    <div
                      className={`rounded-xl border p-4 text-sm flex flex-wrap items-center justify-between gap-3 ${
                        activeSession.status === "quota_exhausted"
                          ? "border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/30 text-amber-900 dark:text-amber-200"
                          : "border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/30 text-rose-800 dark:text-rose-200"
                      }`}
                    >
                      <div className="space-y-1">
                        <div>
                          <strong>
                            {activeSession.status === "quota_exhausted"
                              ? "Provider Daily or Billing Quota Exhausted:"
                              : "Research Failed:"}
                          </strong>{" "}
                          {activeSession.error_message}
                        </div>
                        <p className="text-xs opacity-85">
                          Completed agent outputs ({activeSession.executions.filter((e) => e.execution_status === "completed").length} stages
                          {activeSession.papers.length > 0 ? `, ${activeSession.papers.length} discovered papers` : ""}) are preserved. No incomplete report was generated.
                        </p>
                      </div>
                      <button
                        onClick={async () => {
                          setResearchError(null);
                          const resumed = await api.resumeResearch(activeSession.id);
                          setActiveSession(resumed);
                          subscribeToSession(resumed.id);
                        }}
                        className={`text-xs font-medium px-3.5 py-2 rounded-lg text-white shrink-0 ${
                          activeSession.status === "quota_exhausted"
                            ? "bg-amber-700 hover:bg-amber-800"
                            : "bg-rose-700 hover:bg-rose-800"
                        }`}
                      >
                        Resume From Paused Agent
                      </button>
                    </div>
                  )}
                {!activeSession.result && activeSession.papers.length > 0 && (
                  <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-5 space-y-2.5">
                    <h3 className="text-sm font-semibold">
                      Preserved Discovered Papers ({activeSession.papers.length})
                    </h3>
                    <div className="grid gap-2">
                      {activeSession.papers.map((p) => (
                        <div
                          key={p.id}
                          className="p-3 rounded-lg border border-slate-100 dark:border-zinc-800 text-xs flex items-center justify-between gap-3"
                        >
                          <div className="min-w-0">
                            <div className="font-medium truncate">{p.title}</div>
                            <div className="text-slate-500 dark:text-zinc-400">
                              {p.source} • {p.publication_year || "n.d."} • {p.content_level.replace("_", " ")}
                            </div>
                          </div>
                          {p.paper_url && (
                            <a
                              href={p.paper_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-sky-600 dark:text-sky-400 hover:underline shrink-0"
                            >
                              Open
                            </a>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {activeSession.result && (
                  <ResearchResultsView
                    session={activeSession}
                    chatMessages={chatMessages}
                    onSendFollowup={handleSendFollowup}
                    sendingChat={sendingChat}
                  />
                )}
              </div>
            )}
          </div>
        )}

        {tab === "documents" && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold">My Documents</h2>
                <p className="text-xs text-slate-500 dark:text-zinc-400">
                  Private, user-isolated PDF repository indexed into ChromaDB
                </p>
              </div>
              <div className="flex items-center gap-2">
                <input
                  value={docSearch}
                  onChange={(e) => setDocSearch(e.target.value)}
                  placeholder="Search documents..."
                  className="text-xs px-3 py-2 rounded-lg border border-slate-200 dark:border-zinc-700 bg-white dark:bg-zinc-900"
                />
                <button
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                  className="inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                >
                  <Upload className="w-3.5 h-3.5" />
                  {uploading ? "Uploading..." : "Upload PDFs"}
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  multiple
                  className="hidden"
                  onChange={(e) => handleUploadFiles(e.target.files)}
                />
              </div>
            </div>

            {filteredDocs.length === 0 ? (
              <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-10 text-center text-sm text-slate-500">
                No documents found. Upload research PDFs to analyze and compare them.
              </div>
            ) : (
              <div className="grid gap-3">
                {filteredDocs.map((doc) => (
                  <div
                    key={doc.id}
                    className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-4 flex items-center justify-between gap-4"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-medium truncate">{doc.title || doc.filename}</span>
                        <span className="text-[11px] px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300">
                          {doc.processing_status}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-zinc-400 mt-0.5">
                        {doc.filename} • {doc.page_count} pages • {doc.chunk_count} semantic chunks
                      </p>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        onClick={() => api.openDocumentFile(doc.id)}
                        className="text-xs px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
                      >
                        View PDF
                      </button>
                      <button
                        onClick={() => {
                          setSelectedDocIds([doc.id]);
                          setMode("documents");
                          setTab("research");
                        }}
                        className="text-xs px-2.5 py-1.5 rounded-md bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                      >
                        Research
                      </button>
                      <button
                        onClick={() => handleDeleteDoc(doc.id)}
                        className="p-1.5 rounded-md text-slate-400 hover:text-rose-500"
                        title="Delete document"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {(tab === "history" || tab === "reports") && (
          <div className="space-y-4">
            <div>
              <h2 className="text-lg font-semibold">
                {tab === "reports" ? "Saved Research Reports" : "Research History"}
              </h2>
              <p className="text-xs text-slate-500 dark:text-zinc-400">
                Reopen previous multi-agent sessions or export structured PDF & Markdown reports
              </p>
            </div>
            {history.length === 0 ? (
              <div className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-10 text-center text-sm text-slate-500">
                No research sessions yet.
              </div>
            ) : (
              <div className="grid gap-3">
                {history.map((h) => (
                  <div
                    key={h.id}
                    className="rounded-xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/70 p-4 flex flex-wrap items-center justify-between gap-3"
                  >
                    <div className="min-w-0 flex-1">
                      <button
                        onClick={() => openSession(h.id)}
                        className="text-sm font-medium text-left hover:underline truncate block max-w-2xl"
                      >
                        {h.query}
                      </button>
                      <p className="text-xs text-slate-500 dark:text-zinc-400 mt-0.5">
                        Mode: {h.research_mode} • Status: {h.status} • {h.paper_count} papers •{" "}
                        {h.citation_count} citations
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => openSession(h.id)}
                        className="text-xs px-3 py-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
                      >
                        Open
                      </button>
                      {h.status === "completed" && (
                        <>
                          <button
                            onClick={() => api.downloadReport(h.id, "pdf")}
                            className="text-xs px-3 py-1.5 rounded-md bg-slate-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                          >
                            PDF
                          </button>
                          <button
                            onClick={() => api.downloadReport(h.id, "markdown")}
                            className="text-xs px-3 py-1.5 rounded-md border border-slate-200 dark:border-zinc-700"
                          >
                            MD
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {tab === "settings" && <AnalyticsView analytics={analytics} health={health} />}
      </main>
    </div>
  );
}
