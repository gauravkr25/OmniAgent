"use client";

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cpu,
  Download,
  FileText,
  FolderOpen,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  Plus,
  RotateCcw,
  Search,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { AgentActivityPanel, type LiveAgentState } from "@/components/AgentActivityPanel";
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

type NavTab = "dashboard" | "research" | "history" | "documents" | "reports" | "settings";

const SUGGESTED_QUERIES = [
  "What are the latest advancements in Retrieval-Augmented Generation?",
  "Compare agentic tool-use frameworks and multi-agent planning methods in LLMs.",
  "Compare dense passage retrieval and hybrid search in Retrieval-Augmented Generation.",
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
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [tab, setTab] = useState<NavTab>("dashboard");
  const [toast, setToast] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<ResearchMode>("autonomous");
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [activeSession, setActiveSession] = useState<ResearchSession | null>(null);
  const [liveStates, setLiveStates] = useState<Record<string, LiveAgentState>>({});
  const [submitting, setSubmitting] = useState(false);
  const [researchError, setResearchError] = useState<string | null>(null);

  const [loadingWorkspace, setLoadingWorkspace] = useState(false);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docSearch, setDocSearch] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [historyFilter, setHistoryFilter] = useState<"all" | "completed" | "failed" | "quota_exhausted">("all");
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [history, setHistory] = useState<ResearchHistoryItem[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsData | null>(null);
  const [health, setHealth] = useState<SystemHealth | null>(null);

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [sendingChat, setSendingChat] = useState(false);

  const sseAbortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3500);
  };

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    (async () => {
      try {
        const h = await api.health();
        setHealth(h);
      } catch {
        /* backend starting */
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
    setLoadingWorkspace(true);
    try {
      const [docs, hist, an, h] = await Promise.all([
        api.listDocuments(),
        api.getHistory(),
        api.getAnalytics(),
        api.health().catch(() => null),
      ]);
      setDocuments(docs);
      setHistory(hist);
      setAnalytics(an);
      if (h) setHealth(h);
    } catch {
      /* ignore transient */
    } finally {
      setLoadingWorkspace(false);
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
      showToast(`Welcome, ${res.user.name}`);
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
            [ev.agent!]: {
              status: "completed",
              elapsed: ev.elapsed,
              provider: ev.provider,
              model: ev.model,
              fallback_from: ev.fallback_from,
            },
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
          if (ev.type === "session_completed") showToast("Research synthesis complete.");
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
      showToast(`Indexed ${uploaded.length} PDF document${uploaded.length > 1 ? "s" : ""}.`);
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
    showToast("Document removed.");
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
      <div className="omni-canvas omni-grid-overlay flex items-center justify-center">
        <div className="glass-panel rounded-2xl px-6 py-4 flex items-center gap-3 text-sm text-slate-400">
          <div className="w-2.5 h-2.5 rounded-full bg-violet-500 animate-pulse" />
          Initializing OmniAgent Intelligence...
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="omni-canvas omni-grid-overlay flex items-center justify-center p-4">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-md glass-panel rounded-3xl p-8 relative overflow-hidden"
        >
          <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet-500/70 to-transparent" />

          <div className="flex items-center justify-between mb-7">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl btn-cinematic flex items-center justify-center font-bold text-base">
                O
              </div>
              <div>
                <h1 className="text-lg font-semibold tracking-tight">OmniAgent</h1>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Autonomous Knowledge Synthesis
                </p>
              </div>
            </div>
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-xl border border-slate-200/80 dark:border-white/10 hover:bg-slate-100 dark:hover:bg-white/[0.06] transition-colors"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-indigo-600" />}
            </button>
          </div>

          <div className="flex gap-1 p-1 rounded-xl bg-slate-200/70 dark:bg-white/[0.04] border border-slate-200/60 dark:border-white/[0.06] mb-6 text-xs font-medium">
            <button
              onClick={() => setAuthMode("login")}
              className={`flex-1 py-2 rounded-lg transition-all ${
                authMode === "login"
                  ? "bg-white dark:bg-white/10 shadow-sm text-slate-900 dark:text-white"
                  : "text-slate-500 dark:text-slate-400"
              }`}
            >
              Sign In
            </button>
            <button
              onClick={() => setAuthMode("register")}
              className={`flex-1 py-2 rounded-lg transition-all ${
                authMode === "register"
                  ? "bg-white dark:bg-white/10 shadow-sm text-slate-900 dark:text-white"
                  : "text-slate-500 dark:text-slate-400"
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleAuthSubmit} className="space-y-4">
            {authMode === "register" && (
              <div>
                <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
                  Full Name
                </label>
                <input
                  required
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  className="glass-input w-full text-sm px-3.5 py-2.5 rounded-xl"
                  placeholder="Dr. Ada Lovelace"
                />
              </div>
            )}
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
                Email Address
              </label>
              <input
                type="email"
                required
                value={authEmail}
                onChange={(e) => setAuthEmail(e.target.value)}
                className="glass-input w-full text-sm px-3.5 py-2.5 rounded-xl"
                placeholder="researcher@lab.org"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
                Password
              </label>
              <input
                type="password"
                required
                minLength={8}
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                className="glass-input w-full text-sm px-3.5 py-2.5 rounded-xl"
                placeholder="Minimum 8 characters"
              />
            </div>
            {authError && (
              <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-500 dark:text-rose-300">
                {authError}
              </div>
            )}
            <button
              type="submit"
              disabled={authLoading}
              className="btn-cinematic w-full py-2.5 rounded-xl text-sm font-medium disabled:opacity-50"
            >
              {authLoading ? "Authenticating..." : authMode === "register" ? "Create Account" : "Sign In"}
            </button>
          </form>
        </motion.div>
      </div>
    );
  }

  const filteredDocs = documents.filter(
    (d) =>
      !docSearch.trim() ||
      d.filename.toLowerCase().includes(docSearch.toLowerCase()) ||
      (d.title || "").toLowerCase().includes(docSearch.toLowerCase())
  );

  const completedReports = history.filter((h) => h.status === "completed");

  const navItems: { id: NavTab; label: string; icon: typeof LayoutDashboard }[] = [
    { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
    { id: "research", label: "New Research", icon: Plus },
    { id: "documents", label: "My PDFs", icon: FolderOpen },
    { id: "history", label: "Research History", icon: History },
    { id: "reports", label: "Saved Reports", icon: FileText },
    { id: "settings", label: "Analytics & Settings", icon: BarChart3 },
  ];

  return (
    <div className="omni-canvas omni-grid-overlay flex flex-col md:flex-row">
      {/* Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 16 }}
            className="fixed bottom-5 right-5 z-50 glass-panel rounded-xl px-4 py-2.5 text-xs font-medium flex items-center gap-2 border-violet-500/40 shadow-2xl"
          >
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span>{toast}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Mobile Header */}
      <header className="md:hidden sticky top-0 z-30 flex items-center justify-between px-4 py-3 glass-panel border-b border-slate-200/70 dark:border-white/[0.08]">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg btn-cinematic flex items-center justify-center font-bold text-xs">
            O
          </div>
          <span className="text-sm font-semibold tracking-tight">OmniAgent</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setDark((d) => !d)}
            className="p-2 rounded-lg border border-slate-200/70 dark:border-white/10"
            aria-label="Toggle theme"
          >
            {dark ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-indigo-600" />}
          </button>
          <button
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="p-2 rounded-lg border border-slate-200/70 dark:border-white/10"
            aria-label="Toggle navigation"
          >
            {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Collapsible Glass Sidebar */}
      <aside
        className={`${
          mobileMenuOpen ? "flex" : "hidden"
        } md:flex flex-col shrink-0 glass-panel border-b md:border-b-0 md:border-r border-slate-200/70 dark:border-white/[0.07] transition-all duration-200 z-20 ${
          sidebarCollapsed ? "md:w-[76px]" : "w-full md:w-64"
        }`}
      >
        {/* Desktop Brand Header */}
        <div className="hidden md:flex p-4 border-b border-slate-200/60 dark:border-white/[0.07] items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-9 h-9 rounded-xl btn-cinematic flex items-center justify-center font-bold text-sm shrink-0">
              O
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="text-sm font-semibold tracking-tight truncate">OmniAgent</div>
                <div className="text-[10px] uppercase tracking-widest text-violet-500 dark:text-violet-400 font-medium">
                  Research OS
                </div>
              </div>
            )}
          </div>
          <button
            onClick={() => setSidebarCollapsed((c) => !c)}
            className="p-1.5 rounded-lg border border-slate-200/70 dark:border-white/10 text-slate-500 hover:text-slate-900 dark:hover:text-white transition-colors"
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {sidebarCollapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="p-3 space-y-1.5 flex-1">
          {navItems.map((item) => {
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
                title={sidebarCollapsed ? item.label : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm transition-all ${
                  sidebarCollapsed ? "md:justify-center" : ""
                } ${
                  active
                    ? "bg-gradient-to-r from-violet-600/20 via-indigo-600/15 to-transparent text-violet-700 dark:text-white font-medium border border-violet-500/30 shadow-[0_0_20px_-8px_rgba(139,92,246,0.5)]"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-200/50 dark:hover:bg-white/[0.04] hover:text-slate-900 dark:hover:text-slate-100 border border-transparent"
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? "text-violet-500 dark:text-violet-400" : ""}`} />
                {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {/* Theme + User Footer */}
        <div className="p-3 border-t border-slate-200/60 dark:border-white/[0.07] space-y-2.5">
          {!sidebarCollapsed && (
            <button
              onClick={() => setDark((d) => !d)}
              className="hidden md:flex w-full items-center justify-between px-3 py-2 rounded-xl border border-slate-200/70 dark:border-white/[0.08] bg-slate-100/50 dark:bg-white/[0.02] text-xs text-slate-600 dark:text-slate-300 hover:border-violet-500/30 transition-colors"
            >
              <span>{dark ? "Dark Cinematic" : "Light Frosted"}</span>
              {dark ? <Sun className="w-3.5 h-3.5 text-amber-300" /> : <Moon className="w-3.5 h-3.5 text-indigo-500" />}
            </button>
          )}
          <div className={`flex items-center ${sidebarCollapsed ? "justify-center" : "justify-between"} gap-2 px-1`}>
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-full bg-gradient-to-br from-violet-500 to-cyan-500 text-white text-xs font-semibold flex items-center justify-center shrink-0">
                {user.name.slice(0, 1).toUpperCase()}
              </div>
              {!sidebarCollapsed && (
                <div className="min-w-0">
                  <div className="text-xs font-semibold truncate">{user.name}</div>
                  <div className="text-[10px] text-slate-500 dark:text-slate-400 truncate">{user.email}</div>
                </div>
              )}
            </div>
            {!sidebarCollapsed && (
              <button
                onClick={handleLogout}
                className="p-1.5 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 transition-colors"
                title="Sign out"
              >
                <LogOut className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* Hidden shared file input */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,application/pdf"
        multiple
        className="hidden"
        onChange={(e) => handleUploadFiles(e.target.files)}
      />

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-5 sm:p-7 lg:p-9 max-w-7xl mx-auto w-full">
        {health && !health.llm_configured && (
          <div className="mb-6 p-4 rounded-2xl border border-amber-500/35 bg-amber-500/10 backdrop-blur-md text-xs text-amber-800 dark:text-amber-200">
            <strong>LLM Provider Not Configured:</strong> Set <code>GEMINI_API_KEY</code>, <code>GROQ_API_KEY</code>, or{" "}
            <code>OPENROUTER_API_KEY</code> in <code>backend/.env</code> to enable live multi-agent synthesis.
          </div>
        )}

        <AnimatePresence mode="wait">
          {/* DASHBOARD VIEW */}
          {tab === "dashboard" && (
            <motion.div
              key="dashboard"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="space-y-7"
            >
              {/* Hero Welcome */}
              <div className="glass-panel hero-spotlight rounded-3xl p-7 sm:p-9 relative overflow-hidden">
                <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet-500/60 to-transparent" />
                <div className="absolute -right-20 -top-20 w-72 h-72 rounded-full bg-violet-600/15 blur-3xl pointer-events-none" />

                <div className="relative flex flex-col lg:flex-row lg:items-end justify-between gap-6">
                  <div className="space-y-3 max-w-2xl">
                    <div className="inline-flex items-center gap-2 text-[11px] font-medium px-3 py-1 rounded-full bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/25">
                      <Sparkles className="w-3.5 h-3.5" />
                      Welcome back, {user.name.split(" ")[0]}
                    </div>
                    <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight leading-[1.15]">
                      Your Research Intelligence Workspace
                    </h1>
                    <p className="text-sm sm:text-[15px] text-slate-600 dark:text-slate-400 leading-relaxed">
                      Orchestrate seven specialized AI agents across arXiv, Semantic Scholar, Crossref, and your private PDF library with verified page-level citations.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 shrink-0">
                    <button
                      onClick={() => {
                        setActiveSession(null);
                        setTab("research");
                      }}
                      className="btn-cinematic inline-flex items-center gap-2 text-sm font-medium px-5 py-3 rounded-xl"
                    >
                      <Plus className="w-4 h-4" />
                      New Research
                    </button>
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-2 text-sm font-medium px-4 py-3 rounded-xl border border-slate-200/80 dark:border-white/10 bg-white/50 dark:bg-white/[0.03] hover:border-violet-500/40 transition-colors"
                    >
                      <Upload className="w-4 h-4 text-violet-500 dark:text-violet-400" />
                      Upload PDFs
                    </button>
                  </div>
                </div>
              </div>

              {/* KPI Grid */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                {[
                  { label: "Research Sessions", value: analytics?.total_sessions ?? 0, icon: Activity, accent: "text-violet-400" },
                  { label: "Papers Retrieved", value: analytics?.total_papers_retrieved ?? 0, icon: BookOpen, accent: "text-cyan-400" },
                  { label: "Indexed PDFs", value: analytics?.ready_documents ?? 0, icon: FileText, accent: "text-indigo-400" },
                  { label: "Avg Runtime", value: `${analytics?.avg_processing_seconds ?? 0}s`, icon: Clock, accent: "text-emerald-400" },
                ].map((stat) => {
                  const Icon = stat.icon;
                  return (
                    <div key={stat.label} className="glass-card glass-card-hover rounded-2xl p-5">
                      <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
                        <span>{stat.label}</span>
                        <Icon className={`w-4 h-4 ${stat.accent}`} />
                      </div>
                      {loadingWorkspace && !analytics ? (
                        <div className="h-7 w-16 mt-2 rounded-md bg-slate-200/70 dark:bg-white/10 animate-pulse" />
                      ) : (
                        <div className="text-2xl font-semibold tracking-tight mt-2">{stat.value}</div>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Bento Overview: Recent Activity + Recent Documents + Agent System Status */}
              <div className="grid lg:grid-cols-3 gap-5">
                <div className="lg:col-span-2 glass-panel rounded-2xl p-6 space-y-4">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold">Recent Research Activity</h2>
                    <button
                      onClick={() => setTab("history")}
                      className="text-xs text-violet-600 dark:text-violet-400 hover:underline inline-flex items-center gap-1"
                    >
                      View all <ArrowRight className="w-3 h-3" />
                    </button>
                  </div>
                  {history.length === 0 ? (
                    <div className="p-8 text-center rounded-xl border border-dashed border-slate-300/70 dark:border-white/10 text-xs text-slate-500">
                      No research sessions yet. Launch your first autonomous or PDF-based query.
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      {history.slice(0, 5).map((h) => (
                        <button
                          key={h.id}
                          onClick={() => openSession(h.id)}
                          className="w-full text-left p-3.5 rounded-xl border border-slate-200/60 dark:border-white/[0.06] bg-slate-50/50 dark:bg-white/[0.02] hover:border-violet-500/40 hover:bg-violet-500/[0.05] transition-all flex items-center justify-between gap-3"
                        >
                          <div className="min-w-0">
                            <div className="text-xs sm:text-sm font-medium truncate">{h.query}</div>
                            <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                              {h.research_mode} • {h.paper_count} papers • {h.citation_count} citations
                            </div>
                          </div>
                          <span
                            className={`text-[10px] font-medium px-2.5 py-1 rounded-full shrink-0 capitalize border ${
                              h.status === "completed"
                                ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/25"
                                : h.status === "quota_exhausted"
                                ? "bg-amber-500/10 text-amber-600 dark:text-amber-300 border-amber-500/25"
                                : "bg-slate-200/70 dark:bg-white/10 text-slate-600 dark:text-slate-300 border-transparent"
                            }`}
                          >
                            {h.status.replace("_", " ")}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="space-y-5">
                  {/* Agent & Provider Status */}
                  <div className="glass-panel rounded-2xl p-5 space-y-3.5">
                    <div className="flex items-center justify-between">
                      <h2 className="text-sm font-semibold flex items-center gap-2">
                        <Cpu className="w-4 h-4 text-cyan-400" />
                        Agent System Status
                      </h2>
                      <span className="w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
                    </div>
                    <div className="text-xs text-slate-500 dark:text-slate-400 space-y-2">
                      <div className="flex justify-between">
                        <span>Pipeline</span>
                        <span className="font-medium text-slate-800 dark:text-slate-200">7 LangGraph Agents</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Primary LLM</span>
                        <span className="font-mono text-[11px] text-violet-600 dark:text-violet-300 truncate max-w-[140px]">
                          {health?.llm_model || "unconfigured"}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Failover Providers</span>
                        <span className="font-medium text-slate-800 dark:text-slate-200">
                          {health?.configured_providers?.length || 0} active
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Saved Reports</span>
                        <span className="font-medium text-slate-800 dark:text-slate-200">{completedReports.length}</span>
                      </div>
                    </div>
                  </div>

                  {/* Recent Documents */}
                  <div className="glass-panel rounded-2xl p-5 space-y-3">
                    <div className="flex items-center justify-between">
                      <h2 className="text-sm font-semibold">Recent PDFs</h2>
                      <button
                        onClick={() => setTab("documents")}
                        className="text-xs text-violet-600 dark:text-violet-400 hover:underline"
                      >
                        Manage
                      </button>
                    </div>
                    {documents.length === 0 ? (
                      <p className="text-xs text-slate-500 dark:text-slate-400">No PDFs uploaded yet.</p>
                    ) : (
                      <div className="space-y-2">
                        {documents.slice(0, 3).map((d) => (
                          <div
                            key={d.id}
                            className="p-2.5 rounded-xl border border-slate-200/60 dark:border-white/[0.06] bg-slate-50/50 dark:bg-white/[0.02] text-xs flex items-center justify-between gap-2"
                          >
                            <span className="truncate font-medium">{d.title || d.filename}</span>
                            <span className="text-[10px] font-mono text-slate-400 shrink-0">{d.page_count}p</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </motion.div>
          )}

          {/* RESEARCH WORKSPACE COMMAND CENTER */}
          {tab === "research" && (
            <motion.div
              key="research"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="space-y-6"
            >
              <div className="glass-panel rounded-3xl p-6 sm:p-7 relative overflow-hidden">
                <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-violet-500/60 to-transparent" />

                <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
                  <div>
                    <h1 className="text-xl font-semibold tracking-tight">AI Research Command Center</h1>
                    <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                      Orchestrate multi-agent literature discovery, RAG document analysis, and citation verification.
                    </p>
                  </div>

                  {/* Mode Segmented Control */}
                  <div className="flex gap-1 p-1 rounded-xl bg-slate-200/70 dark:bg-white/[0.04] border border-slate-200/70 dark:border-white/[0.07] text-xs font-medium">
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
                        className={`px-3.5 py-1.5 rounded-lg transition-all ${
                          mode === m.id
                            ? "bg-violet-600 text-white shadow-sm"
                            : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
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
                    placeholder="Enter a complex research question (e.g., Compare agentic tool-use frameworks and multi-agent planning methods in LLMs)..."
                    className="glass-input w-full text-sm sm:text-[15px] p-4 rounded-2xl resize-none leading-relaxed"
                  />

                  {(mode === "documents" || mode === "combined") && (
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setDragActive(true);
                      }}
                      onDragLeave={() => setDragActive(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setDragActive(false);
                        handleUploadFiles(e.dataTransfer.files);
                      }}
                      className={`p-4 rounded-2xl border border-dashed transition-all space-y-3 ${
                        dragActive
                          ? "border-violet-400 bg-violet-500/10"
                          : "border-slate-300/80 dark:border-white/15 bg-slate-100/40 dark:bg-white/[0.02]"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-medium">
                          Selected PDFs ({selectedDocIds.length}) — drag & drop or select below
                        </span>
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          disabled={uploading}
                          className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40 transition-colors"
                        >
                          <Upload className="w-3.5 h-3.5 text-cyan-400" />
                          {uploading ? "Indexing PDF..." : "Upload PDFs"}
                        </button>
                      </div>
                      {documents.length === 0 ? (
                        <p className="text-xs text-slate-500 dark:text-slate-400">
                          No PDFs indexed yet. Drop research PDFs here to begin.
                        </p>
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
                                  className={`text-xs px-3 py-1.5 rounded-lg border transition-all ${
                                    checked
                                      ? "bg-violet-600/20 text-violet-700 dark:text-violet-200 border-violet-500/50"
                                      : "border-slate-200/70 dark:border-white/10 text-slate-600 dark:text-slate-300 hover:border-violet-500/30"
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
                    <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-500 dark:text-rose-300">
                      {researchError}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                    <div className="flex flex-wrap gap-2">
                      {SUGGESTED_QUERIES.map((sq) => (
                        <button
                          key={sq}
                          type="button"
                          onClick={() => setQuery(sq)}
                          className="text-[11px] px-3 py-1.5 rounded-full border border-slate-200/80 dark:border-white/10 bg-slate-100/50 dark:bg-white/[0.02] text-slate-600 dark:text-slate-300 hover:border-violet-500/40 hover:text-violet-600 dark:hover:text-violet-300 transition-colors truncate max-w-xs"
                        >
                          {sq}
                        </button>
                      ))}
                    </div>
                    <button
                      type="submit"
                      disabled={submitting || !query.trim()}
                      className="btn-cinematic inline-flex items-center gap-2 text-sm font-medium px-6 py-2.5 rounded-xl disabled:opacity-50"
                    >
                      <Search className="w-4 h-4" />
                      {submitting ? "Launching Agents..." : "Launch Research"}
                    </button>
                  </div>
                </form>
              </div>

              {/* Active Session Telemetry & Results */}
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
                        className={`rounded-2xl border p-5 text-sm flex flex-wrap items-center justify-between gap-4 backdrop-blur-md ${
                          activeSession.status === "quota_exhausted"
                            ? "border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-200"
                            : "border-rose-500/35 bg-rose-500/10 text-rose-800 dark:text-rose-200"
                        }`}
                      >
                        <div className="space-y-1">
                          <div>
                            <strong>
                              {activeSession.status === "quota_exhausted"
                                ? "Provider Daily or Billing Quota Exhausted:"
                                : "Research Stage Paused:"}
                            </strong>{" "}
                            {activeSession.error_message}
                          </div>
                          <p className="text-xs opacity-85">
                            Preserved{" "}
                            {activeSession.executions.filter((e) => e.execution_status === "completed").length} completed
                            stages
                            {activeSession.papers.length > 0
                              ? ` and ${activeSession.papers.length} discovered papers`
                              : ""}
                            . No incomplete report was generated.
                          </p>
                        </div>
                        <button
                          onClick={async () => {
                            setResearchError(null);
                            const resumed = await api.resumeResearch(activeSession.id);
                            setActiveSession(resumed);
                            subscribeToSession(resumed.id);
                            showToast("Resuming from paused agent...");
                          }}
                          className="inline-flex items-center gap-2 text-xs font-medium px-4 py-2.5 rounded-xl bg-violet-600 hover:bg-violet-500 text-white shrink-0 transition-colors"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                          Resume From Paused Agent
                        </button>
                      </div>
                    )}

                  {!activeSession.result && activeSession.papers.length > 0 && (
                    <div className="glass-panel rounded-2xl p-5 space-y-3">
                      <h3 className="text-sm font-semibold">
                        Preserved Discovered Papers ({activeSession.papers.length})
                      </h3>
                      <div className="grid gap-2.5">
                        {activeSession.papers.map((p) => (
                          <div
                            key={p.id}
                            className="p-3.5 rounded-xl border border-slate-200/70 dark:border-white/[0.07] bg-slate-50/40 dark:bg-white/[0.02] text-xs flex items-center justify-between gap-3"
                          >
                            <div className="min-w-0">
                              <div className="font-medium truncate">{p.title}</div>
                              <div className="text-slate-500 dark:text-slate-400 mt-0.5">
                                {p.source} • {p.publication_year || "n.d."} • {p.content_level.replace("_", " ")}
                              </div>
                            </div>
                            {p.paper_url && (
                              <a
                                href={p.paper_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-cyan-600 dark:text-cyan-400 hover:underline shrink-0"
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
                      onNotify={showToast}
                    />
                  )}
                </div>
              )}
            </motion.div>
          )}

          {/* MY PDFS VIEW */}
          {tab === "documents" && (
            <motion.div
              key="documents"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="space-y-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-semibold tracking-tight">My PDFs</h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                    User-isolated research library indexed with SentenceTransformers into ChromaDB
                  </p>
                </div>
                <div className="flex items-center gap-2.5">
                  <input
                    value={docSearch}
                    onChange={(e) => setDocSearch(e.target.value)}
                    placeholder="Filter documents..."
                    className="glass-input text-xs px-3.5 py-2 rounded-xl"
                  />
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    disabled={uploading}
                    className="btn-cinematic inline-flex items-center gap-1.5 text-xs font-medium px-4 py-2 rounded-xl"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    {uploading ? "Uploading..." : "Upload PDFs"}
                  </button>
                </div>
              </div>

              {/* Drag & Drop Upload Zone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  handleUploadFiles(e.dataTransfer.files);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`cursor-pointer rounded-2xl border border-dashed p-6 text-center transition-all ${
                  dragActive
                    ? "border-violet-400 bg-violet-500/10"
                    : "border-slate-300/70 dark:border-white/15 bg-slate-100/40 dark:bg-white/[0.015] hover:border-violet-500/40"
                }`}
              >
                <Upload className="w-6 h-6 mx-auto text-violet-400 mb-2" />
                <div className="text-xs font-medium">
                  {uploading ? "Extracting text & generating SentenceTransformer embeddings..." : "Drag and drop research PDFs here, or click to browse"}
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                  PDF files up to 25 MB • Strict per-user vector isolation
                </p>
              </div>

              {filteredDocs.length === 0 ? (
                <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
                  <FolderOpen className="w-8 h-8 mx-auto text-slate-400" />
                  <div className="text-sm font-medium">No documents indexed yet</div>
                  <p className="text-xs text-slate-500 dark:text-slate-400 max-w-sm mx-auto">
                    Upload academic PDFs to run semantic retrieval, methodology comparison, and page-verified citations.
                  </p>
                </div>
              ) : (
                <div className="grid sm:grid-cols-2 gap-4">
                  {filteredDocs.map((doc) => (
                    <div
                      key={doc.id}
                      className="glass-card glass-card-hover rounded-2xl p-5 flex flex-col justify-between gap-4"
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="text-sm font-semibold leading-snug line-clamp-2">
                            {doc.title || doc.filename}
                          </h3>
                          <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border border-emerald-500/25 shrink-0">
                            {doc.processing_status}
                          </span>
                        </div>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1.5 font-mono">
                          {doc.filename} • {doc.page_count} pages • {doc.chunk_count} chunks
                        </p>
                      </div>
                      <div className="flex items-center justify-between gap-2 pt-3 border-t border-slate-200/60 dark:border-white/[0.06]">
                        <div className="flex items-center gap-2">
                          <button
                            onClick={() => api.openDocumentFile(doc.id)}
                            className="text-xs px-3 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:bg-slate-100 dark:hover:bg-white/[0.05]"
                          >
                            View PDF
                          </button>
                          <button
                            onClick={() => {
                              setSelectedDocIds([doc.id]);
                              setMode("documents");
                              setActiveSession(null);
                              setTab("research");
                            }}
                            className="text-xs font-medium px-3 py-1.5 rounded-lg bg-violet-600/90 hover:bg-violet-500 text-white"
                          >
                            Research
                          </button>
                        </div>
                        <button
                          onClick={() => handleDeleteDoc(doc.id)}
                          className="p-1.5 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 transition-colors"
                          title="Delete document"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </motion.div>
          )}

          {/* HISTORY & SAVED REPORTS */}
          {(tab === "history" || tab === "reports") && (
            <motion.div
              key={tab}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              className="space-y-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-semibold tracking-tight">
                    {tab === "reports" ? "Saved Research Reports" : "Research History"}
                  </h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                    Reopen multi-agent sessions, resume paused runs, or export PDF, Markdown, and JSON reports
                  </p>
                </div>
                {tab === "history" && (
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      value={historySearch}
                      onChange={(e) => setHistorySearch(e.target.value)}
                      placeholder="Search sessions..."
                      className="glass-input text-xs px-3.5 py-2 rounded-xl"
                    />
                    <select
                      value={historyFilter}
                      onChange={(e) => setHistoryFilter(e.target.value as typeof historyFilter)}
                      className="glass-input text-xs px-3 py-2 rounded-xl"
                    >
                      <option value="all">All statuses</option>
                      <option value="completed">Completed</option>
                      <option value="quota_exhausted">Quota exhausted</option>
                      <option value="failed">Failed</option>
                    </select>
                  </div>
                )}
              </div>

              {(() => {
                const baseList = tab === "reports" ? completedReports : history;
                const list = baseList.filter((h) => {
                  const matchesQ = !historySearch.trim() || h.query.toLowerCase().includes(historySearch.toLowerCase());
                  const matchesS = tab === "reports" || historyFilter === "all" || h.status === historyFilter;
                  return matchesQ && matchesS;
                });
                if (list.length === 0) {
                  return (
                    <div className="glass-panel rounded-2xl p-12 text-center text-sm text-slate-500">
                      No matching {tab === "reports" ? "saved reports" : "research sessions"}.
                    </div>
                  );
                }
                return (
                  <div className="grid gap-3">
                    {list.map((h) => (
                      <div
                        key={h.id}
                        className="glass-card glass-card-hover rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4"
                      >
                        <div className="min-w-0 flex-1">
                          <button
                            onClick={() => openSession(h.id)}
                            className="text-sm font-semibold text-left hover:text-violet-500 dark:hover:text-violet-300 transition-colors truncate block max-w-2xl"
                          >
                            {h.query}
                          </button>
                          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400 mt-1">
                            <span className="capitalize">{h.research_mode}</span>
                            <span>•</span>
                            <span className="capitalize">{h.status.replace("_", " ")}</span>
                            <span>•</span>
                            <span>{h.paper_count} papers</span>
                            <span>•</span>
                            <span>{h.citation_count} citations</span>
                            {h.verification_status && (
                              <>
                                <span>•</span>
                                <span className="text-emerald-600 dark:text-emerald-400">
                                  {h.verification_status.replace("_", " ")}
                                </span>
                              </>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            onClick={() => openSession(h.id)}
                            className="text-xs font-medium px-3.5 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40"
                          >
                            Open
                          </button>
                          {(h.status === "failed" || h.status === "quota_exhausted") && (
                            <button
                              onClick={async () => {
                                const resumed = await api.resumeResearch(h.id);
                                setActiveSession(resumed);
                                setTab("research");
                                subscribeToSession(resumed.id);
                                showToast("Resuming research session...");
                              }}
                              className="inline-flex items-center gap-1 text-xs font-medium px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white"
                            >
                              <RotateCcw className="w-3 h-3" /> Resume
                            </button>
                          )}
                          {h.status === "completed" && (
                            <>
                              <button
                                onClick={async () => {
                                  await api.downloadReport(h.id, "pdf");
                                  showToast("Downloaded PDF report.");
                                }}
                                className="inline-flex items-center gap-1 text-xs font-medium px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white"
                              >
                                <Download className="w-3 h-3" /> PDF
                              </button>
                              <button
                                onClick={async () => {
                                  await api.downloadReport(h.id, "markdown");
                                  showToast("Downloaded Markdown report.");
                                }}
                                className="text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200/80 dark:border-white/10 hover:border-violet-500/40"
                              >
                                MD
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })()}
            </motion.div>
          )}

          {/* ANALYTICS & SETTINGS */}
          {tab === "settings" && (
            <motion.div
              key="settings"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
            >
              <AnalyticsView
                analytics={analytics}
                health={health}
                user={user}
                dark={dark}
                onToggleTheme={() => setDark((d) => !d)}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
