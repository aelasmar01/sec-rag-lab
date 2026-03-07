from apps.api.routers.health import router as health_router
from apps.api.routers.query import router as query_router

__all__ = [
    "health_router",
    "query_router",
]
