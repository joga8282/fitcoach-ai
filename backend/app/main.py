from pathlib import Path
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.routes import router
from app.core.config import settings
from app.db.database import init_db

init_db()

app = FastAPI(
    title="FitCoach AI — Real-time Posture Analysis API",
    version="0.1.0",
    description="MLOps 기반 실시간 피트니스 자세 교정 백엔드 API & WebSocket 추론 서버",
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

_candidates = [
    Path(__file__).resolve().parents[2] / "frontend",  # local repo root
    Path(__file__).resolve().parents[1] / "frontend",  # docker /app/frontend
]
FRONTEND_DIR = next((p for p in _candidates if p.exists()), None)
if FRONTEND_DIR is not None:
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
