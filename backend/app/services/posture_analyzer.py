import json
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Literal, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.schemas.posture import FrameFeedback, FramePayload, PostureError
from app.services.pose_features import (
    SQUAT_FEATURE_NAMES,
    extract_squat_features,
    features_to_vector,
)

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:
    ort = None


@dataclass
class SessionState:
    session_id: str
    user_id: str = "demo_user"
    exercise: str = "squat"
    rep_count: int = 0
    phase: Literal["standing", "descending", "bottom", "ascending", "unknown"] = "standing"
    total_frames: int = 0
    correct_frames: int = 0
    error_counts: Dict[str, int] = field(default_factory=dict)
    reached_bottom: bool = False
    prob_history: Dict[str, Deque[float]] = field(default_factory=dict)


@dataclass
class ConditionModelEntry:
    condition: str
    slug: str
    code: str
    severity: Literal["low", "medium", "high"]
    message: str
    threshold: float
    session: object
    input_name: str


@dataclass
class ExerciseModelBundle:
    exercise: str
    aihub_exercise_name: str
    model_version: str
    feature_names: List[str]
    condition_models: List[ConditionModelEntry]
    meta: Dict


class PostureAnalyzer:
    """
    Multi-exercise ONNX inference engine supporting AI-Hub #231 multi-label models
    for squat, pushup, and lunge with per-exercise rep counting and 5-frame temporal smoothing.
    """

    def __init__(self, model_path: str, meta_path: str) -> None:
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.models_dir = self.meta_path.parent
        self.exercise_models: Dict[str, ExerciseModelBundle] = {}
        self.single_onnx_session = None
        self.model_meta: Dict = {
            "engine": "rule_fallback",
            "model_version": "0.1.0-rule",
            "model_path": str(self.model_path),
            "loaded": False,
            "exercises": {},
        }
        self._try_load_models()

    def _load_multilabel_manifest(self, manifest_path: Path) -> Optional[ExerciseModelBundle]:
        if ort is None or not manifest_path.exists():
            return None
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if meta.get("model_type") != "multilabel_lightgbm_onnx" or not meta.get("conditions"):
                return None

            loaded_entries: List[ConditionModelEntry] = []
            for cond in meta["conditions"]:
                onnx_file = manifest_path.parent / cond["onnx_file"]
                if not onnx_file.exists():
                    raise FileNotFoundError(f"Missing condition ONNX file: {onnx_file}")
                sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
                loaded_entries.append(
                    ConditionModelEntry(
                        condition=cond["condition"],
                        slug=cond["slug"],
                        code=cond["code"],
                        severity=cond.get("severity", "high"),
                        message=cond["message"],
                        threshold=float(cond.get("threshold", 0.5)),
                        session=sess,
                        input_name=sess.get_inputs()[0].name,
                    )
                )

            ex = str(meta.get("exercise", manifest_path.stem.split("_")[0]))
            bundle_meta = {
                "engine": "onnx",
                "model_type": "multilabel_lightgbm_onnx",
                "dataset": meta.get("dataset", "AI-Hub #231"),
                "exercise": ex,
                "aihub_exercise_name": meta.get("aihub_exercise_name", ex),
                "model_version": meta.get("model_version", "1.0.0"),
                "summary_metrics": meta.get("summary_metrics", {}),
                "conditions": [
                    {
                        "condition": c["condition"],
                        "code": c["code"],
                        "val_clip_f1": c.get("metrics", {}).get("val_clip_f1"),
                    }
                    for c in meta["conditions"]
                ],
                "model_path": str(manifest_path),
                "loaded": True,
            }
            return ExerciseModelBundle(
                exercise=ex,
                aihub_exercise_name=bundle_meta["aihub_exercise_name"],
                model_version=bundle_meta["model_version"],
                feature_names=list(meta.get("features", SQUAT_FEATURE_NAMES)),
                condition_models=loaded_entries,
                meta=bundle_meta,
            )
        except Exception as exc:
            logger.warning("Failed to load multi-label manifest %s: %s", manifest_path, exc)
            return None

    def _try_load_models(self) -> None:
        if ort is None:
            logger.info("onnxruntime not installed; using rule_fallback engine.")
            return

        # Scan models_dir for all *_multilabel_meta.json manifests (squat, pushup, lunge, ...)
        if self.models_dir.exists():
            for manifest in sorted(self.models_dir.glob("*_multilabel_meta.json")):
                bundle = self._load_multilabel_manifest(manifest)
                if bundle is not None:
                    self.exercise_models[bundle.exercise] = bundle
                    logger.info(
                        "Loaded AI-Hub multi-label ONNX bundle [%s] (%d conditions)",
                        bundle.exercise,
                        len(bundle.condition_models),
                    )

        if self.exercise_models:
            primary = self.exercise_models.get("squat") or next(iter(self.exercise_models.values()))
            self.model_meta = dict(primary.meta)
            self.model_meta["available_exercises"] = sorted(self.exercise_models.keys())
            self.model_meta["exercises"] = {k: v.meta for k, v in self.exercise_models.items()}
            return

        # Fallback to single binary ONNX model
        if self.model_path.exists():
            self.single_onnx_session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            self.model_meta = {
                "engine": "onnx",
                "model_type": "binary_lightgbm_onnx",
                "model_version": "1.0.0",
                "exercise": "squat",
                "model_path": str(self.model_path),
                "loaded": True,
                "available_exercises": ["squat"],
                "exercises": {},
            }

    def get_active_model_info(self, exercise: Optional[str] = None) -> Dict:
        if exercise and exercise in self.exercise_models:
            info = dict(self.exercise_models[exercise].meta)
            info["available_exercises"] = sorted(self.exercise_models.keys())
            return info
        return self.model_meta

    def _update_rep_state(self, state: SessionState, features: Dict[str, float], exercise: str) -> None:
        if exercise == "pushup":
            primary_angle = (features["left_elbow_deg"] + features["right_elbow_deg"]) / 2.0
            bottom_th, stand_th = 112.0, 148.0
        elif exercise == "lunge":
            primary_angle = min(features["left_knee_deg"], features["right_knee_deg"])
            bottom_th, stand_th = 115.0, 152.0
        else:
            primary_angle = (features["left_knee_deg"] + features["right_knee_deg"]) / 2.0
            bottom_th, stand_th = 115.0, 152.0

        if primary_angle < bottom_th:
            state.phase = "bottom"
            state.reached_bottom = True
        elif primary_angle < stand_th:
            state.phase = "ascending" if state.reached_bottom else "descending"
        else:
            if state.reached_bottom:
                state.rep_count += 1
                state.reached_bottom = False
            state.phase = "standing"

    @staticmethod
    def _extract_prob_positive(outputs: list) -> float:
        if len(outputs) > 1 and isinstance(outputs[1], list) and outputs[1]:
            prob_map = outputs[1][0]
            if isinstance(prob_map, dict):
                return float(prob_map.get(1, 0.5))
        return float(int(outputs[0][0]) == 1)

    def _is_condition_corroborated(
        self,
        exercise: str,
        code: str,
        features: Dict[str, float],
        visible_names: set,
        smooth_prob_ok: float,
    ) -> bool:
        """
        Domain-adaptation guard bridging AI-Hub #231 annotation offsets and live MediaPipe keypoints.
        Prevents false-positive alerts on clean form while preserving strong ONNX detection of real errors.
        """
        # Require confident ONNX error signal (< 0.40) plus visible landmarks & biomechanical plausibility
        if smooth_prob_ok >= 0.40:
            return False

        if exercise in ("squat", "lunge"):
            if code == "KNEE_VALGUS":
                if not ({"left_knee", "right_knee", "left_hip", "right_hip"} <= visible_names):
                    return False
                # Only flag when knees actually narrow relative to hips/ankles
                return (
                    features["knee_hip_width_ratio"] < 0.88
                    or features["knee_ankle_width_ratio"] < 0.82
                )
            if code in ("SPINE_NOT_NEUTRAL", "TORSO_EXCESSIVE_LEAN"):
                return features["back_tilt_deg"] > 42.0 or features["shoulder_level_diff"] > 0.18
            if code in ("HEAD_NOT_FRONT", "HEAD_NOT_NEUTRAL"):
                if "nose" not in visible_names:
                    return False
                return features["head_tilt_deg"] > 55.0 or abs(features["nose_rel_x"]) > 0.35
            if code == "HEEL_LIFT":
                if not ({"left_foot", "right_foot", "left_ankle", "right_ankle"} <= visible_names):
                    return False
                return (
                    abs(features["foot_ankle_y_left"] - features["foot_ankle_y_right"]) > 0.08
                    or features["ankle_level_diff"] > 0.12
                    or min(features["foot_ankle_y_left"], features["foot_ankle_y_right"]) < 0.02
                )
            if code in ("FRONT_KNEE_ANGLE_OFF", "BACK_KNEE_ANGLE_OFF"):
                return smooth_prob_ok < 0.35 and (
                    min(features["left_knee_deg"], features["right_knee_deg"]) > 118.0
                    or min(features["left_knee_deg"], features["right_knee_deg"]) < 62.0
                )

        if exercise == "pushup":
            if code == "SPINE_NOT_NEUTRAL":
                return features["body_line_deg"] < 158.0
            if code == "ELBOW_ANGLE_OFF":
                return smooth_prob_ok < 0.35 and min(features["left_elbow_deg"], features["right_elbow_deg"]) > 118.0
            if code == "HEAD_NOT_NEUTRAL":
                return "nose" in visible_names and (features["head_tilt_deg"] > 65.0 or features["nose_rel_y"] > 0.35)
            return smooth_prob_ok < 0.32

        return smooth_prob_ok < 0.35

    def _infer_bundle(
        self,
        bundle: ExerciseModelBundle,
        features: Dict[str, float],
        visible_names: set,
        state: SessionState,
    ) -> Tuple[bool, float, List[PostureError]]:
        vec = features_to_vector(features, bundle.feature_names)
        angles = {
            "left_knee_deg": features["left_knee_deg"],
            "right_knee_deg": features["right_knee_deg"],
            "left_elbow_deg": features["left_elbow_deg"],
            "right_elbow_deg": features["right_elbow_deg"],
            "back_tilt_deg": features["back_tilt_deg"],
            "body_line_deg": features["body_line_deg"],
            "knee_hip_width_ratio": features["knee_hip_width_ratio"],
        }

        errors: List[PostureError] = []
        confidences: List[float] = []

        for entry in bundle.condition_models:
            outputs = entry.session.run(None, {entry.input_name: vec})
            raw_prob_ok = self._extract_prob_positive(outputs)

            hist = state.prob_history.setdefault(f"{bundle.exercise}:{entry.slug}", deque(maxlen=5))
            hist.append(raw_prob_ok)
            smooth_prob_ok = float(np.mean(hist))
            confidences.append(max(smooth_prob_ok, 1.0 - smooth_prob_ok))

            if state.phase in ("descending", "bottom", "ascending") and self._is_condition_corroborated(
                bundle.exercise, entry.code, features, visible_names, smooth_prob_ok
            ):
                errors.append(
                    PostureError(
                        code=entry.code,
                        severity=entry.severity,
                        message=entry.message,
                        joint_angles=angles,
                    )
                )

        # Immediate biomechanical safety guards for clear form breakdowns
        if bundle.exercise in ("squat", "lunge") and state.phase in ("descending", "bottom", "ascending"):
            if (
                {"left_knee", "right_knee", "left_hip", "right_hip"} <= visible_names
                and features["knee_hip_width_ratio"] < 0.75
                and all(e.code != "KNEE_VALGUS" for e in errors)
            ):
                errors.insert(
                    0,
                    PostureError(
                        code="KNEE_VALGUS",
                        severity="high",
                        message="무릎이 안쪽으로 모였습니다. 발끝 방향으로 무릎을 벌려주세요.",
                        joint_angles=angles,
                    ),
                )
            if features["back_tilt_deg"] > 50.0 and all(e.code != "SPINE_NOT_NEUTRAL" for e in errors):
                errors.append(
                    PostureError(
                        code="SPINE_NOT_NEUTRAL",
                        severity="high",
                        message="상체가 너무 앞으로 숙여졌습니다. 가슴을 펴고 척추 중립을 유지해 주세요.",
                        joint_angles=angles,
                    )
                )

        severity_rank = {"high": 0, "medium": 1, "low": 2}
        errors.sort(key=lambda e: severity_rank.get(e.severity, 3))

        is_correct = len(errors) == 0
        avg_conf = round(float(np.mean(confidences)) if confidences else 0.9, 3)
        return is_correct, avg_conf, errors

    def _detect_rule_errors(self, features: Dict[str, float], phase: str, exercise: str) -> List[PostureError]:
        errors: List[PostureError] = []
        angles = {
            "left_knee_deg": features["left_knee_deg"],
            "right_knee_deg": features["right_knee_deg"],
            "left_elbow_deg": features["left_elbow_deg"],
            "back_tilt_deg": features["back_tilt_deg"],
            "body_line_deg": features["body_line_deg"],
        }
        if exercise == "pushup":
            if phase in ("descending", "bottom", "ascending") and features["body_line_deg"] < 155.0:
                errors.append(
                    PostureError(
                        code="SPINE_NOT_NEUTRAL",
                        severity="high",
                        message="허리가 꺾이거나 엉덩이가 들렸습니다. 몸을 일직선으로 유지하세요.",
                        joint_angles=angles,
                    )
                )
        else:
            if features["back_tilt_deg"] > 45.0:
                errors.append(
                    PostureError(
                        code="SPINE_NOT_NEUTRAL",
                        severity="high",
                        message="상체가 너무 앞으로 숙여졌습니다. 척추 중립을 유지해 주세요.",
                        joint_angles=angles,
                    )
                )
            if phase in ("descending", "bottom", "ascending") and features["knee_hip_width_ratio"] < 0.78:
                errors.append(
                    PostureError(
                        code="KNEE_VALGUS",
                        severity="high",
                        message="무릎이 안쪽으로 모였습니다. 발끝 방향으로 무릎을 벌려주세요.",
                        joint_angles=angles,
                    )
                )
        return errors

    def analyze_frame(self, payload: FramePayload, state: SessionState) -> FrameFeedback:
        exercise = payload.exercise or state.exercise
        bundle = self.exercise_models.get(exercise)

        visible_names = {kp.name for kp in payload.keypoints if kp.score >= 0.4}
        features = extract_squat_features(
            payload.keypoints,
            aspect_ratio=payload.aspect_ratio,
        )
        if features is None:
            return FrameFeedback(
                frame_index=payload.frame_index,
                is_correct=False,
                confidence=0.0,
                rep_count=state.rep_count,
                phase="unknown",
                engine="onnx" if (bundle or self.single_onnx_session) else "rule_fallback",
                errors=[
                    PostureError(
                        code="KEYPOINTS_MISSING",
                        severity="low",
                        message="전신이 화면에 잘 보이도록 카메라 위치를 조정해 주세요.",
                    )
                ],
            )

        self._update_rep_state(state, features, exercise)

        engine: Literal["onnx", "rule_fallback"] = "rule_fallback"
        if bundle is not None:
            engine = "onnx"
            is_correct, confidence, errors = self._infer_bundle(bundle, features, visible_names, state)
        elif self.single_onnx_session is not None and exercise == "squat":
            engine = "onnx"
            inp_name = self.single_onnx_session.get_inputs()[0].name
            vec = features_to_vector(features, SQUAT_FEATURE_NAMES[:8])
            outputs = self.single_onnx_session.run(None, {inp_name: vec})
            prob_ok = self._extract_prob_positive(outputs)
            errors = self._detect_rule_errors(features, state.phase, exercise)
            is_correct = (prob_ok >= 0.5) and (len(errors) == 0)
            confidence = round(max(prob_ok, 1.0 - prob_ok), 3)
        else:
            errors = self._detect_rule_errors(features, state.phase, exercise)
            is_correct = len(errors) == 0
            confidence = 0.92 if is_correct else 0.88

        state.total_frames += 1
        if is_correct:
            state.correct_frames += 1
        for err in errors:
            state.error_counts[err.code] = state.error_counts.get(err.code, 0) + 1

        return FrameFeedback(
            frame_index=payload.frame_index,
            is_correct=is_correct,
            confidence=confidence,
            rep_count=state.rep_count,
            phase=state.phase,
            engine=engine,
            joint_angles=features,
            errors=errors,
        )


analyzer = PostureAnalyzer(
    model_path=settings.active_model_path,
    meta_path=settings.active_model_meta_path,
)
session_store: Dict[str, SessionState] = {}
