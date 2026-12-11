from fastapi import FastAPI

from app.core.observability import initialize_observability
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.query import router as query_router


app = FastAPI(title="Agentic GraphRAG", version="0.1.0")
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(query_router)
initialize_observability(app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
