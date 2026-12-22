import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy import desc, select

from app.db.database import SessionLocal
from app.db.models import WorkoutSessionRecord


def create_session_record(
    session_id: str,
    user_id: str,
    exercise: str,
    model_engine: str,
    source: str = "realtime",
) -> WorkoutSessionRecord:
    with SessionLocal() as db:
        rec = WorkoutSessionRecord(
            session_id=session_id,
            user_id=user_id,
            exercise=exercise,
            source=source,
            status="active",
            model_engine=model_engine,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return rec


def upsert_session_metrics(
    session_id: str,
    user_id: str,
    exercise: str,
    total_frames: int,
    correct_frames: int,
    rep_count: int,
    error_counts: Dict[str, int],
    model_engine: str,
    status: str = "completed",
    source: Optional[str] = None,
    video_filename: Optional[str] = None,
    timeline: Optional[List[Dict]] = None,
) -> WorkoutSessionRecord:
    correct_ratio = round(correct_frames / total_frames, 3) if total_frames > 0 else 0.0
    with SessionLocal() as db:
        rec = db.get(WorkoutSessionRecord, session_id)
        if rec is None:
            rec = WorkoutSessionRecord(
                session_id=session_id,
                user_id=user_id,
                exercise=exercise,
                source=source or "realtime",
            )
            db.add(rec)
        rec.total_frames = total_frames
        rec.correct_frames = correct_frames
        rec.rep_count = rep_count
        rec.correct_ratio = correct_ratio
        rec.model_engine = model_engine
        rec.status = status
        if source is not None:
            rec.source = source
        if video_filename is not None:
            rec.video_filename = video_filename
        rec.error_counts_json = json.dumps(error_counts, ensure_ascii=False)
        if timeline is not None:
            rec.timeline_json = json.dumps(timeline, ensure_ascii=False)
        rec.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(rec)
        return rec


def get_session_record(session_id: str) -> Optional[WorkoutSessionRecord]:
    with SessionLocal() as db:
        return db.get(WorkoutSessionRecord, session_id)


def list_session_records(limit: int = 30, exercise: Optional[str] = None) -> List[WorkoutSessionRecord]:
    with SessionLocal() as db:
        stmt = select(WorkoutSessionRecord).order_by(desc(WorkoutSessionRecord.created_at)).limit(limit)
        if exercise:
            stmt = stmt.where(WorkoutSessionRecord.exercise == exercise)
        return list(db.scalars(stmt).all())


def get_dashboard_summary() -> Dict:
    records = list_session_records(limit=200)
    completed = [r for r in records if r.total_frames > 0]
    total_sessions = len(completed)
    total_reps = sum(r.rep_count for r in completed)
    avg_accuracy = (
        round(sum(r.correct_ratio for r in completed) / total_sessions, 3)
        if total_sessions > 0
        else 0.0
    )

    by_exercise: Dict[str, Dict] = {}
    agg_errors: Dict[str, int] = {}
    for r in completed:
        bucket = by_exercise.setdefault(r.exercise, {"sessions": 0, "reps": 0, "accuracy_sum": 0.0})
        bucket["sessions"] += 1
        bucket["reps"] += r.rep_count
        bucket["accuracy_sum"] += r.correct_ratio
        for code, cnt in json.loads(r.error_counts_json or "{}").items():
            agg_errors[code] = agg_errors.get(code, 0) + int(cnt)

    for ex, b in by_exercise.items():
        b["avg_accuracy"] = round(b["accuracy_sum"] / b["sessions"], 3) if b["sessions"] else 0.0
        del b["accuracy_sum"]

    return {
        "total_sessions": total_sessions,
        "total_reps": total_reps,
        "avg_correct_ratio": avg_accuracy,
        "by_exercise": by_exercise,
        "top_errors": dict(sorted(agg_errors.items(), key=lambda x: -x[1])[:6]),
    }
