from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    email: str
    created_at: datetime


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class ResearchQueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=12000)
    research_mode: Literal["autonomous", "documents", "combined"] = "autonomous"
    document_ids: list[UUID] = Field(default_factory=list)
    max_papers: int = Field(default=5, ge=1, le=12)


class PaperOut(BaseModel):
    id: UUID
    title: str
    authors: list[str]
    abstract: str | None = None
    publication_year: int | None = None
    source: str
    external_id: str
    paper_url: str | None = None
    pdf_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    relevance_score: float = 0.0
    content_level: str = "metadata"
    analyzed: bool = False
    citation_count: int | None = None
    venue: str | None = None
    publication_type: str = "unknown"
    is_peer_reviewed: bool | None = None
    validation_status: str = "provider_metadata"
    all_sources: list[str] = Field(default_factory=list)


class DiscoveredPaperOut(BaseModel):
    title: str
    authors: list[str]
    year: int | None = None
    abstract: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    venue: str | None = None
    publication_type: str = "unknown"
    is_peer_reviewed: bool | None = None
    peer_review_status: str = "unknown"
    validation_status: str = "provider_metadata"
    url: str | None = None
    pdf_url: str | None = None
    source: str
    all_sources: list[str] = Field(default_factory=list)
    citation_count: int | None = None
    relevance_score: float = 0.0


class ProviderStatusOut(BaseModel):
    provider: str
    status: str
    count: int
    cached: bool = False
    latency_ms: float = 0.0
    http_status: int | None = None
    error: str | None = None


class DiscoveryResponseOut(BaseModel):
    query: str
    total_raw: int
    total_deduped: int
    returned: int
    providers: list[ProviderStatusOut] = Field(default_factory=list)
    papers: list[DiscoveredPaperOut] = Field(default_factory=list)


class CitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    number: int
    paper_id: UUID | None = None
    document_id: UUID | None = None
    page_number: int | None = None
    supporting_text: str
    title: str
    authors: list[str]
    year: int | None = None
    url: str | None = None
    verified: bool


class AgentExecutionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    agent_name: str
    execution_status: str
    execution_time: float
    error_message: str | None = None
    detail: dict
    started_at: datetime


class ResearchResultOut(BaseModel):
    id: UUID
    executive_summary: str
    final_answer: str
    structured_findings: dict
    verification_status: str
    processing_seconds: float
    citations: list[CitationOut] = Field(default_factory=list)


class ResearchSessionOut(BaseModel):
    id: UUID
    query: str
    research_mode: str
    status: str
    document_ids: list[UUID] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    result: ResearchResultOut | None = None
    papers: list[PaperOut] = Field(default_factory=list)
    executions: list[AgentExecutionOut] = Field(default_factory=list)


class ResearchHistoryItem(BaseModel):
    id: UUID
    query: str
    research_mode: str
    status: str
    created_at: datetime
    completed_at: datetime | None = None
    paper_count: int = 0
    citation_count: int = 0
    verification_status: str | None = None


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    filename: str
    processing_status: str
    error_message: str | None = None
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    page_count: int
    chunk_count: int
    size_bytes: int
    uploaded_at: datetime
    is_duplicate: bool = False


class ChatMessageRequest(BaseModel):
    session_id: UUID
    message: str = Field(min_length=1, max_length=4000)


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    session_id: UUID
    role: str
    content: str
    meta: dict
    created_at: datetime


class ReportGenerateRequest(BaseModel):
    research_session_id: UUID
    format: Literal["pdf", "ieee_pdf", "latex", "bibtex", "markdown", "json"] = "pdf"


class AnalyticsOut(BaseModel):
    total_sessions: int
    completed_sessions: int
    total_documents: int
    ready_documents: int
    total_papers_retrieved: int
    total_papers_analyzed: int
    avg_processing_seconds: float
    sources_breakdown: dict[str, int]
    agent_stats: list[dict]
