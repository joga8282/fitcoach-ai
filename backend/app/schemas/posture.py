from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class Keypoint(BaseModel):
    name: str
    x: float
    y: float
    z: float = 0.0
    score: float = 1.0


class FramePayload(BaseModel):
    session_id: str = ""
    exercise: Literal["squat", "pushup", "lunge"] = "squat"
    timestamp_ms: int = 0
    frame_index: int = 0
    aspect_ratio: float = 1.0  # videoWidth / videoHeight for isotropic angle calculation
    keypoints: List[Keypoint] = Field(default_factory=list)


class PostureError(BaseModel):
    code: str
    severity: Literal["low", "medium", "high"]
    message: str
    joint_angles: Dict[str, float] = Field(default_factory=dict)


class FrameFeedback(BaseModel):
    frame_index: int
    is_correct: bool
    confidence: float
    rep_count: int
    phase: Literal["standing", "descending", "bottom", "ascending", "unknown"]
    engine: Literal["onnx", "rule_fallback"]
    joint_angles: Dict[str, float] = Field(default_factory=dict)
    errors: List[PostureError] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    frame_index: int
    timestamp_ms: int
    phase: str
    is_correct: bool
    confidence: float
    rep_count: int
    error_codes: List[str] = Field(default_factory=list)
    primary_message: str = ""


class BatchAnalyzeRequest(BaseModel):
    exercise: Literal["squat", "pushup", "lunge"] = "squat"
    video_filename: str = ""
    frames: List[FramePayload] = Field(default_factory=list)


class SessionCreateRequest(BaseModel):
    user_id: str = "demo_user"
    exercise: Literal["squat", "pushup", "lunge"] = "squat"
    source: Literal["realtime", "video_upload"] = "realtime"


class SessionCreateResponse(BaseModel):
    session_id: str
    user_id: str
    exercise: str
    ws_url: str


class SessionReportResponse(BaseModel):
    session_id: str
    user_id: str
    exercise: str
    source: str = "realtime"
    status: str = "completed"
    total_frames: int
    rep_count: int
    correct_ratio: float
    error_counts: Dict[str, int]
    model_engine: str
    video_filename: str = ""
    created_at: Optional[str] = None
    timeline: List[TimelineEntry] = Field(default_factory=list)
