export type ResearchMode = "autonomous" | "documents" | "combined";

export interface User {
  id: string;
  name: string;
  email: string;
  created_at: string;
}

export interface Paper {
  id: string;
  title: string;
  authors: string[];
  abstract?: string | null;
  publication_year?: number | null;
  source: string;
  external_id: string;
  paper_url?: string | null;
  pdf_url?: string | null;
  doi?: string | null;
  arxiv_id?: string | null;
  relevance_score: number;
  content_level: string;
  analyzed: boolean;
  citation_count?: number | null;
  venue?: string | null;
  publication_type?: string;
  is_peer_reviewed?: boolean | null;
  validation_status?: string;
  all_sources?: string[];
}

export interface Citation {
  id: string;
  number: number;
  paper_id?: string | null;
  document_id?: string | null;
  page_number?: number | null;
  supporting_text: string;
  title: string;
  authors: string[];
  year?: number | null;
  url?: string | null;
  verified: boolean;
}

export interface AgentExecution {
  id: string;
  agent_name: string;
  execution_status: "running" | "completed" | "failed" | "quota_exhausted" | "skipped";
  execution_time: number;
  error_message?: string | null;
  detail: Record<string, unknown>;
  started_at: string;
}

export interface ComparisonRow {
  source: string;
  methodology: string;
  results: string;
  limitations: string;
}

export interface ResearchResult {
  id: string;
  executive_summary: string;
  final_answer: string;
  structured_findings: {
    key_findings?: string[];
    comparison?: ComparisonRow[];
    common_conclusions?: string[];
    conflicting_findings?: string[];
    research_gaps?: string[];
    limitations?: string[];
    unsupported_claims?: string[];
  };
  verification_status: string;
  processing_seconds: number;
  citations: Citation[];
}

export interface ResearchSession {
  id: string;
  query: string;
  research_mode: ResearchMode;
  status: "pending" | "running" | "completed" | "failed" | "quota_exhausted";
  document_ids: string[];
  error_message?: string | null;
  created_at: string;
  completed_at?: string | null;
  result?: ResearchResult | null;
  papers: Paper[];
  executions: AgentExecution[];
}

export interface ResearchHistoryItem {
  id: string;
  query: string;
  research_mode: ResearchMode;
  status: string;
  created_at: string;
  completed_at?: string | null;
  paper_count: number;
  citation_count: number;
  verification_status?: string | null;
}

export interface DocumentItem {
  id: string;
  filename: string;
  processing_status: "pending" | "processing" | "ready" | "failed";
  error_message?: string | null;
  title?: string | null;
  authors: string[];
  publication_year?: number | null;
  page_count: number;
  chunk_count: number;
  size_bytes: number;
  uploaded_at: string;
  is_duplicate?: boolean;
}

export interface LiveProviderStatus {
  provider: string;
  status: string;
  count: number;
  cached?: boolean;
  latency_ms?: number;
  http_status?: number | null;
  error?: string | null;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  meta: {
    verification_status?: string;
    unsupported_claims?: string[];
    live_discovery?: {
      executed: boolean;
      queries: string[];
      total_raw: number;
      total_deduped: number;
      papers_count: number;
      providers: LiveProviderStatus[];
    };
    sources?: {
      number: number;
      title: string;
      page_number?: number | null;
      url?: string | null;
      doi?: string | null;
      arxiv_id?: string | null;
      venue?: string | null;
      source?: string | null;
      evidence_origin?: string | null;
      peer_review_status?: string | null;
      verified?: boolean;
    }[];
  };
  created_at: string;
}

export interface AnalyticsData {
  total_sessions: number;
  completed_sessions: number;
  total_documents: number;
  ready_documents: number;
  total_papers_retrieved: number;
  total_papers_analyzed: number;
  avg_processing_seconds: number;
  sources_breakdown: Record<string, number>;
  agent_stats: { agent: string; runs: number; completed: number; failed: number; avg_time: number }[];
}

export interface SystemHealth {
  status: string;
  llm_configured: boolean;
  llm_model?: string | null;
  configured_providers?: { name: string; model: string }[];
  embedding_provider: string;
  vector_backend: string;
}
