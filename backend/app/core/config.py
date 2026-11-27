"""Environment-driven configuration. No secrets are hardcoded."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    app_env: str = "development"
    database_url: str = "sqlite:///./omniagent.db"
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 12
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # LLM provider (multi-provider OpenAI-compatible with automatic failover)
    llm_provider: str = "openai"  # legacy single-provider toggle ("openai" | "none")
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    llm_provider_priority: str = "gemini,groq,openrouter"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-3-flash-preview"

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o-mini"

    llm_timeout_seconds: float = 90.0
    llm_max_retries: int = 3
    llm_base_backoff_seconds: float = 3.0
    llm_max_backoff_seconds: float = 45.0
    llm_rpm_limit: int = 10

    # Embeddings
    embedding_provider: str = "local"  # "openai" | "local" (SentenceTransformers)
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "all-MiniLM-L6-v2"
    local_embedding_dim: int = 384
    semantic_chunking: bool = True

    # Vector DB
    vector_backend: str = "chroma"
    chroma_path: str = "./data/chroma"

    # Files
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 25
    max_media_upload_mb: int = 150
    max_pdf_pages: int = 400
    max_documents_per_user: int = 200
    groq_whisper_model: str = "whisper-large-v3-turbo"

    # Research APIs
    semantic_scholar_api_key: str = ""
    openalex_api_key: str = ""
    contact_email: str = ""  # used for Crossref & OpenAlex "polite pool"
    research_providers: str = "arxiv,crossref,openalex,semantic_scholar"
    research_cache_ttl_seconds: int = 900
    max_papers_discover: int = 12
    max_papers_analyze: int = 5
    pdf_download_timeout: float = 30.0
    max_pdf_download_mb: int = 25
    http_retries: int = 3

    # Retrieval / workflow
    retrieval_top_k: int = 12
    max_verification_retries: int = 2
    agent_retries: int = 2

    rate_limit_per_minute: int = 120
    auth_rate_limit_per_minute: int = 20

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "none":
            return False
        return bool(
            self.gemini_api_key
            or self.groq_api_key
            or self.openrouter_api_key
            or self.llm_api_key
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
