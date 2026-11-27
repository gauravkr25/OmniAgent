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

function getApiBase(): string {
  if (process.env.NEXT_PUBLIC_API_URL) return process.env.NEXT_PUBLIC_API_URL;
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("omniagent_token");
}

export function setToken(token: string | null): void {
  if (typeof window === "undefined") return;
  if (token) localStorage.setItem("omniagent_token", token);
  else localStorage.removeItem("omniagent_token");
}

export function formatApiError(data: unknown, fallback: string): string {
  if (!data) return fallback;
  if (typeof data === "string") return data.trim() || fallback;

  if (Array.isArray(data)) {
    const parts = data
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const rec = item as Record<string, unknown>;
          const loc = Array.isArray(rec.loc)
            ? rec.loc.filter((p) => p !== "body").join(".")
            : "";
          const msg =
            typeof rec.msg === "string"
              ? rec.msg
              : typeof rec.message === "string"
              ? rec.message
              : typeof rec.detail === "string"
              ? rec.detail
              : "";
          if (loc && msg) return `${loc}: ${msg}`;
          if (msg) return msg;
          return JSON.stringify(rec);
        }
        return String(item);
      })
      .filter(Boolean);
    return parts.length > 0 ? parts.join("; ") : fallback;
  }

  if (typeof data === "object") {
    const rec = data as Record<string, unknown>;
    if ("detail" in rec && rec.detail !== undefined) {
      return formatApiError(rec.detail, fallback);
    }
    if (typeof rec.message === "string" && rec.message.trim()) return rec.message;
    if (typeof rec.error === "string" && rec.error.trim()) return rec.error;
    try {
      const serialized = JSON.stringify(rec);
      return serialized && serialized !== "{}" ? serialized : fallback;
    } catch {
      return fallback;
    }
  }

  return String(data) || fallback;
}

export function toErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof Error) {
    return err.message && err.message !== "[object Object]" ? err.message : fallback;
  }
  return formatApiError(err, fallback);
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${getApiBase()}${path}`, { ...init, headers });
  if (!res.ok) {
    const fallback = `HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""}`;
    let rawPayload: unknown = null;
    let detail = fallback;
    try {
      const contentType = res.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        rawPayload = await res.json();
        detail = formatApiError(rawPayload, fallback);
      } else {
        const text = await res.text();
        rawPayload = text;
        if (text.trim()) detail = text.trim().slice(0, 300);
      }
    } catch {
      /* ignore parse error */
    }
    console.error("[OmniAgent API Error]", {
      path,
      status: res.status,
      detail,
      rawPayload,
    });
    throw new Error(detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<SystemHealth>("/api/health"),

  register: (name: string, email: string, password: string) =>
    apiFetch<{ access_token: string; user: User }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ name, email, password }),
    }),

  login: (email: string, password: string) =>
    apiFetch<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),

  logout: () => apiFetch<{ status: string }>("/api/auth/logout", { method: "POST" }),
  me: () => apiFetch<User>("/api/auth/me"),

  listDocuments: (q?: string) =>
    apiFetch<DocumentItem[]>(`/api/documents${q ? `?q=${encodeURIComponent(q)}` : ""}`),

  uploadDocuments: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return apiFetch<DocumentItem[]>("/api/documents/upload", { method: "POST", body: fd });
  },

  deleteDocument: (id: string) =>
    apiFetch<void>(`/api/documents/${id}`, { method: "DELETE" }),

  openDocumentFile: async (id: string) => {
    const token = getToken();
    const res = await fetch(`${getApiBase()}/api/documents/${id}/file`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw new Error("Failed to open file");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    window.open(url, "_blank", "noopener,noreferrer");
  },

  startResearch: (payload: {
    query: string;
    research_mode: ResearchMode;
    document_ids: string[];
    max_papers?: number;
  }) =>
    apiFetch<ResearchSession>("/api/research/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  resumeResearch: (id: string) =>
    apiFetch<ResearchSession>(`/api/research/${id}/resume`, { method: "POST" }),

  getResearch: (id: string) => apiFetch<ResearchSession>(`/api/research/${id}`),
  getHistory: () => apiFetch<ResearchHistoryItem[]>("/api/research/history"),
  getAnalytics: () => apiFetch<AnalyticsData>("/api/research/analytics"),

  downloadReport: async (id: string, format: "pdf" | "ieee_pdf" | "latex" | "bibtex" | "markdown" | "json") => {
    const token = getToken();
    const res = await fetch(`${getApiBase()}/api/research/${id}/report?format=${format}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw new Error("Report download failed");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const ext =
      format === "markdown"
        ? "md"
        : format === "latex"
        ? "tex"
        : format === "bibtex"
        ? "bib"
        : format === "ieee_pdf"
        ? "pdf"
        : format;
    const prefix = format === "ieee_pdf" || format === "latex" || format === "bibtex" ? "omniagent-ieee" : "omniagent-report";
    a.download = `${prefix}-${id}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },

  sendChat: (session_id: string, message: string) =>
    apiFetch<ChatMessage>("/api/chat/message", {
      method: "POST",
      body: JSON.stringify({ session_id, message }),
    }),

  getChatHistory: (session_id: string) =>
    apiFetch<ChatMessage[]>(`/api/chat/${session_id}/history`),

  streamResearchEvents: async (
    sessionId: string,
    onEvent: (ev: {
      type: string;
      agent?: string;
      elapsed?: number;
      error?: string;
      provider?: string;
      model?: string;
      fallback_from?: string;
    }) => void,
    signal: AbortSignal
  ) => {
    const token = getToken();
    const res = await fetch(`${getApiBase()}/api/research/${sessionId}/events`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      signal,
    });
    if (!res.ok || !res.body) return;
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const part of parts) {
        const line = part.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        try {
          onEvent(JSON.parse(line.slice(6)));
        } catch {
          /* ignore malformed keepalive */
        }
      }
    }
  },
};
