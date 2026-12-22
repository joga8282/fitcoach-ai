import json
import time
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from prometheus_client import Counter, Histogram

from app.db.database import DB_BACKEND
from app.db.repository import (
    create_session_record,
    get_dashboard_summary,
    get_session_record,
    list_session_records,
    upsert_session_metrics,
)
from app.schemas.posture import (
    BatchAnalyzeRequest,
    FramePayload,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionReportResponse,
    TimelineEntry,
)
from app.services.posture_analyzer import SessionState, analyzer, session_store

router = APIRouter()

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

FRAMES_ANALYZED = Counter(
    "fitcoach_frames_analyzed_total",
    "Total number of pose frames analyzed",
    ["exercise", "is_correct"],
)
INFERENCE_LATENCY = Histogram(
    "fitcoach_inference_latency_seconds",
    "Frame posture inference latency in seconds",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2),
)


def _record_to_report(rec) -> SessionReportResponse:
    raw_timeline = json.loads(rec.timeline_json or "[]")
    return SessionReportResponse(
        session_id=rec.session_id,
        user_id=rec.user_id,
        exercise=rec.exercise,
        source=rec.source,
        status=rec.status,
        total_frames=rec.total_frames,
        rep_count=rec.rep_count,
        correct_ratio=rec.correct_ratio,
        error_counts=json.loads(rec.error_counts_json or "{}"),
        model_engine=rec.model_engine,
        video_filename=rec.video_filename or "",
        created_at=rec.created_at.isoformat() if rec.created_at else None,
        timeline=[TimelineEntry.model_validate(item) for item in raw_timeline],
    )


def _persist_live_state(state: SessionState, status: str = "completed") -> None:
    model_info = analyzer.get_active_model_info(exercise=state.exercise)
    upsert_session_metrics(
        session_id=state.session_id,
        user_id=state.user_id,
        exercise=state.exercise,
        total_frames=state.total_frames,
        correct_frames=state.correct_frames,
        rep_count=state.rep_count,
        error_counts=state.error_counts,
        model_engine=model_info.get("engine", "onnx"),
        status=status,
    )


@router.get("/health", tags=["system"])
def health_check():
    return {
        "status": "ok",
        "db_backend": DB_BACKEND,
        "model": analyzer.model_meta,
    }


@router.get("/api/v1/mlops/models/active", tags=["mlops"])
def get_active_model(exercise: Optional[str] = None):
    return analyzer.get_active_model_info(exercise=exercise)


@router.get("/api/v1/dashboard/summary", tags=["dashboard"])
def dashboard_summary():
    summary = get_dashboard_summary()
    summary["db_backend"] = DB_BACKEND
    return summary


@router.get("/api/v1/sessions", response_model=List[SessionReportResponse], tags=["sessions"])
def list_sessions(limit: int = 20, exercise: Optional[str] = None):
    records = list_session_records(limit=limit, exercise=exercise)
    return [_record_to_report(r) for r in records]


@router.post("/api/v1/sessions", response_model=SessionCreateResponse, tags=["sessions"])
def create_session(req: SessionCreateRequest):
    session_id = f"sess_{uuid.uuid4().hex[:10]}"
    session_store[session_id] = SessionState(
        session_id=session_id,
        user_id=req.user_id,
        exercise=req.exercise,
    )
    model_info = analyzer.get_active_model_info(exercise=req.exercise)
    create_session_record(
        session_id=session_id,
        user_id=req.user_id,
        exercise=req.exercise,
        model_engine=model_info.get("engine", "onnx"),
        source=req.source,
    )
    return SessionCreateResponse(
        session_id=session_id,
        user_id=req.user_id,
        exercise=req.exercise,
        ws_url=f"/ws/v1/analyze/{session_id}",
    )


@router.get(
    "/api/v1/sessions/{session_id}/report",
    response_model=SessionReportResponse,
    tags=["sessions"],
)
def get_session_report(session_id: str):
    live = session_store.get(session_id)
    if live is not None and live.total_frames > 0:
        _persist_live_state(live, status="completed")

    rec = get_session_record(session_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _record_to_report(rec)


@router.post("/api/v1/sessions/{session_id}/video", tags=["video"])
async def upload_session_video(session_id: str, file: UploadFile = File(...)):
    """Save uploaded workout video (.mp4/.webm/.mov) and attach to session record."""
    rec = get_session_record(session_id)
    if rec is None:
        create_session_record(
            session_id=session_id,
            user_id="web_user",
            exercise="squat",
            model_engine=analyzer.model_meta.get("engine", "onnx"),
            source="video_upload",
        )
        rec = get_session_record(session_id)

    ext = Path(file.filename or "workout.mp4").suffix.lower() or ".mp4"
    safe_name = f"{session_id}{ext}"
    dest = UPLOAD_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)

    upsert_session_metrics(
        session_id=session_id,
        user_id=rec.user_id,
        exercise=rec.exercise,
        total_frames=rec.total_frames,
        correct_frames=rec.correct_frames,
        rep_count=rec.rep_count,
        error_counts=json.loads(rec.error_counts_json or "{}"),
        model_engine=rec.model_engine,
        status=rec.status,
        source="video_upload",
        video_filename=safe_name,
    )
    return {
        "session_id": session_id,
        "video_filename": safe_name,
        "size_bytes": len(content),
        "status": "uploaded",
    }


@router.post(
    "/api/v1/sessions/{session_id}/analyze-batch",
    response_model=SessionReportResponse,
    tags=["video"],
)
def analyze_video_batch(session_id: str, req: BatchAnalyzeRequest):
    """Analyze a full sequence of keypoints extracted from a recorded video and persist timeline report."""
    if not req.frames:
        raise HTTPException(status_code=400, detail="frames list must not be empty")

    existing = get_session_record(session_id)
    user_id = existing.user_id if existing else "web_user"
    state = SessionState(session_id=session_id, user_id=user_id, exercise=req.exercise)

    timeline: List[dict] = []
    engine_used = "onnx"
    for idx, frame in enumerate(req.frames):
        frame.session_id = session_id
        frame.exercise = req.exercise
        if frame.frame_index == 0:
            frame.frame_index = idx + 1

        t0 = time.perf_counter()
        fb = analyzer.analyze_frame(frame, state)
        INFERENCE_LATENCY.observe(time.perf_counter() - t0)
        FRAMES_ANALYZED.labels(
            exercise=req.exercise,
            is_correct=str(fb.is_correct).lower(),
        ).inc()
        engine_used = fb.engine

        timeline.append(
            TimelineEntry(
                frame_index=fb.frame_index,
                timestamp_ms=frame.timestamp_ms,
                phase=fb.phase,
                is_correct=fb.is_correct,
                confidence=fb.confidence,
                rep_count=fb.rep_count,
                error_codes=[e.code for e in fb.errors],
                primary_message=fb.errors[0].message if fb.errors else "정자세",
            ).model_dump()
        )

    rec = upsert_session_metrics(
        session_id=session_id,
        user_id=user_id,
        exercise=req.exercise,
        total_frames=state.total_frames,
        correct_frames=state.correct_frames,
        rep_count=state.rep_count,
        error_counts=state.error_counts,
        model_engine=engine_used,
        status="completed",
        source="video_upload",
        video_filename=req.video_filename or (existing.video_filename if existing else ""),
        timeline=timeline,
    )
    return _record_to_report(rec)


@router.websocket("/ws/v1/analyze/{session_id}")
async def ws_analyze(websocket: WebSocket, session_id: str):
    await websocket.accept()
    state = session_store.setdefault(session_id, SessionState(session_id=session_id))
    timeline_entries: List[dict] = []
    try:
        while True:
            raw = await websocket.receive_json()
            raw.setdefault("session_id", session_id)
            payload = FramePayload.model_validate(raw)
            state.exercise = payload.exercise

            t0 = time.perf_counter()
            feedback = analyzer.analyze_frame(payload, state)
            elapsed = time.perf_counter() - t0

            INFERENCE_LATENCY.observe(elapsed)
            FRAMES_ANALYZED.labels(
                exercise=payload.exercise,
                is_correct=str(feedback.is_correct).lower(),
            ).inc()

            if len(timeline_entries) < 300:
                timeline_entries.append(
                    TimelineEntry(
                        frame_index=feedback.frame_index,
                        timestamp_ms=payload.timestamp_ms,
                        phase=feedback.phase,
                        is_correct=feedback.is_correct,
                        confidence=feedback.confidence,
                        rep_count=feedback.rep_count,
                        error_codes=[e.code for e in feedback.errors],
                        primary_message=feedback.errors[0].message if feedback.errors else "정자세",
                    ).model_dump()
                )

            await websocket.send_json(feedback.model_dump())
    except WebSocketDisconnect:
        if state.total_frames > 0:
            model_info = analyzer.get_active_model_info(exercise=state.exercise)
            upsert_session_metrics(
                session_id=state.session_id,
                user_id=state.user_id,
                exercise=state.exercise,
                total_frames=state.total_frames,
                correct_frames=state.correct_frames,
                rep_count=state.rep_count,
                error_counts=state.error_counts,
                model_engine=model_info.get("engine", "onnx"),
                status="completed",
                timeline=timeline_entries,
            )
        return
