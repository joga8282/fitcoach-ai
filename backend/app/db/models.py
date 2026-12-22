from datetime import datetime, timezone
from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


class WorkoutSessionRecord(Base):
    __tablename__ = "workout_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    user_id: Mapped[str] = mapped_column(String(64), default="demo_user", index=True)
    exercise: Mapped[str] = mapped_column(String(32), default="squat", index=True)
    source: Mapped[str] = mapped_column(String(32), default="realtime")  # realtime | video_upload
    status: Mapped[str] = mapped_column(String(24), default="active")  # active | completed
    total_frames: Mapped[int] = mapped_column(Integer, default=0)
    correct_frames: Mapped[int] = mapped_column(Integer, default=0)
    rep_count: Mapped[int] = mapped_column(Integer, default=0)
    correct_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    model_engine: Mapped[str] = mapped_column(String(32), default="onnx")
    video_filename: Mapped[str] = mapped_column(String(255), default="")
    error_counts_json: Mapped[str] = mapped_column(Text, default="{}")
    timeline_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
