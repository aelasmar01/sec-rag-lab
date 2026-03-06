from fastapi import FastAPI
from src.core.config import get_settings

from apps.api.routers.health import router as health_router

settings = get_settings()

app = FastAPI(
    title="SecRAG Lab API",
    version="0.1.0",
    description="Adaptive security RAG backend",
)

app.include_router(health_router)


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    return {
        "name": "SecRAG Lab API",
        "environment": settings.app_env,
    }
