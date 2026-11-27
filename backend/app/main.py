"""FastAPI application factory for OmniAgent."""
import logging
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.chat_reports_system import chat_router, reports_router, system_router
from app.api.documents import router as documents_router
from app.api.research import router as research_router
from app.core.config import Settings, get_settings
from app.core.rate_limit import SlidingWindowLimiter
from app.database.session import make_engine, make_session_factory
from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import ChromaVectorStore, VectorStore
from app.services.llm import LLMClient, LLMProviderManager
from app.workflows.research_graph import ResearchOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(
    settings: Settings | None = None,
    vector_store: VectorStore | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    s = settings or get_settings()
    Path(s.upload_dir).mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="OmniAgent API",
        description="Autonomous Multi-Agent Knowledge Synthesis System",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        logging.getLogger("app.validation").warning(
            "Request validation failed on %s %s: %s",
            request.method,
            request.url.path,
            errors,
        )
        return JSONResponse(status_code=422, content={"detail": errors})

    engine = make_engine(s.database_url)
    session_factory = make_session_factory(engine)

    embedder = EmbeddingService(
        provider=s.embedding_provider,
        api_key=s.embedding_api_key or s.llm_api_key,
        base_url=s.embedding_base_url or s.llm_base_url,
        model=s.embedding_model,
        local_model=s.local_embedding_model,
        local_dim=s.local_embedding_dim,
    )
    vs = vector_store or ChromaVectorStore(persist_dir=s.chroma_path)
    llm = llm_client or LLMProviderManager.from_settings(s)

    app.state.settings = s
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.embedder = embedder
    app.state.vector_store = vs
    app.state.llm = llm
    app.state.orchestrator = ResearchOrchestrator(
        session_factory=session_factory,
        settings=s,
        llm=llm,
        embedder=embedder,
        vector_store=vs,
    )
    app.state.event_bus = defaultdict(list)
    app.state.background_tasks = set()
    app.state.api_limiter = SlidingWindowLimiter(s.rate_limit_per_minute)
    app.state.auth_limiter = SlidingWindowLimiter(s.auth_rate_limit_per_minute)

    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(research_router)
    app.include_router(chat_router)
    app.include_router(reports_router)
    app.include_router(system_router)

    return app


app = create_app()
