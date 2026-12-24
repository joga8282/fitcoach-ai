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
    STANDARD_JOINTS_17,
    extract_normalized_joint_map_17,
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
    feature_history: Dict[str, Deque[np.ndarray]] = field(default_factory=dict)
    joint2d_history: Dict[str, Deque[np.ndarray]] = field(default_factory=dict)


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
    cnn_weight: float = 0.0
    cnn_index: int = -1
    cnn2d_weight: float = 0.0
    cnn2d_index: int = -1
    bigru_weight: float = 0.0
    bigru_index: int = -1
    lgbm_weight: Optional[float] = None


@dataclass
class SequenceModelEntry:
    session: object
    input_name: str
    seq_len: int
    norm_mean: np.ndarray
    norm_std: np.ndarray


@dataclass
class Cnn2DModelEntry:
    session: object
    input_name: str
    seq_len: int
    joints: List[str]
    norm_mean: np.ndarray
    norm_std: np.ndarray


@dataclass
class BiGRUModelEntry:
    session: object
    input_name: str
    seq_len: int


@dataclass
class ExerciseModelBundle:
    exercise: str
    aihub_exercise_name: str
    model_version: str
    feature_names: List[str]
    condition_models: List[ConditionModelEntry]
    meta: Dict
    seq_model: Optional[SequenceModelEntry] = None
    cnn2d_model: Optional[Cnn2DModelEntry] = None
    bigru_model: Optional[BiGRUModelEntry] = None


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
            valid_types = (
                "multilabel_lightgbm_onnx",
                "hybrid_lgbm_1dcnn_onnx",
                "hybrid_lgbm_2dcnn_onnx",
                "super_ensemble_2dcnn_bigru_lgbm_onnx",
            )
            if meta.get("model_type") not in valid_types or not meta.get("conditions"):
                return None

            loaded_entries: List[ConditionModelEntry] = []
            for idx, cond in enumerate(meta["conditions"]):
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
                        cnn_weight=float(cond.get("cnn_weight", 0.0)),
                        cnn_index=int(cond.get("cnn_index", idx)),
                        cnn2d_weight=float(cond.get("cnn2d_weight", 0.0)),
                        cnn2d_index=int(cond.get("cnn2d_index", idx)),
                        bigru_weight=float(cond.get("bigru_weight", 0.0)),
                        bigru_index=int(cond.get("bigru_index", idx)),
                        lgbm_weight=(
                            float(cond["lgbm_weight"]) if "lgbm_weight" in cond and cond["lgbm_weight"] is not None else None
                        ),
                    )
                )

            seq_entry: Optional[SequenceModelEntry] = None
            seq_cfg = meta.get("sequence_model")
            if isinstance(seq_cfg, dict) and seq_cfg.get("onnx_file"):
                seq_onnx = manifest_path.parent / seq_cfg["onnx_file"]
                if seq_onnx.exists():
                    seq_sess = ort.InferenceSession(str(seq_onnx), providers=["CPUExecutionProvider"])
                    seq_entry = SequenceModelEntry(
                        session=seq_sess,
                        input_name=seq_sess.get_inputs()[0].name,
                        seq_len=int(seq_cfg.get("seq_len", 16)),
                        norm_mean=np.array(seq_cfg["norm_mean"], dtype=np.float32).reshape(1, -1, 1),
                        norm_std=np.array(seq_cfg["norm_std"], dtype=np.float32).reshape(1, -1, 1),
                    )

            cnn2d_entry: Optional[Cnn2DModelEntry] = None
            c2d_cfg = meta.get("cnn2d_model")
            if isinstance(c2d_cfg, dict) and c2d_cfg.get("onnx_file"):
                c2d_onnx = manifest_path.parent / c2d_cfg["onnx_file"]
                if c2d_onnx.exists():
                    c2d_sess = ort.InferenceSession(str(c2d_onnx), providers=["CPUExecutionProvider"])
                    cnn2d_entry = Cnn2DModelEntry(
                        session=c2d_sess,
                        input_name=c2d_sess.get_inputs()[0].name,
                        seq_len=int(c2d_cfg.get("seq_len", 16)),
                        joints=list(c2d_cfg.get("joints", STANDARD_JOINTS_17)),
                        norm_mean=np.array(c2d_cfg["norm_mean"], dtype=np.float32).reshape(1, 4, 1, 1),
                        norm_std=np.array(c2d_cfg["norm_std"], dtype=np.float32).reshape(1, 4, 1, 1),
                    )

            bigru_entry: Optional[BiGRUModelEntry] = None
            gru_cfg = meta.get("bigru_model")
            if isinstance(gru_cfg, dict) and gru_cfg.get("onnx_file"):
                gru_onnx = manifest_path.parent / gru_cfg["onnx_file"]
                if gru_onnx.exists():
                    gru_sess = ort.InferenceSession(str(gru_onnx), providers=["CPUExecutionProvider"])
                    bigru_entry = BiGRUModelEntry(
                        session=gru_sess,
                        input_name=gru_sess.get_inputs()[0].name,
                        seq_len=int(gru_cfg.get("seq_len", 16)),
                    )

            ex = str(meta.get("exercise", manifest_path.stem.split("_")[0]))
            if cnn2d_entry is not None and bigru_entry is not None:
                effective_type = "super_ensemble_2dcnn_bigru_lgbm_onnx"
            elif cnn2d_entry is not None:
                effective_type = "hybrid_lgbm_2dcnn_onnx"
            elif seq_entry is not None:
                effective_type = "hybrid_lgbm_1dcnn_onnx"
            else:
                effective_type = "multilabel_lightgbm_onnx"

            bundle_meta = {
                "engine": "onnx",
                "model_type": effective_type,
                "dataset": meta.get("dataset", "AI-Hub #231"),
                "exercise": ex,
                "aihub_exercise_name": meta.get("aihub_exercise_name", ex),
                "model_version": meta.get("model_version", "1.0.0"),
                "summary_metrics": meta.get("summary_metrics", {}),
                "conditions": [
                    {
                        "condition": c["condition"],
                        "code": c["code"],
                        "cnn2d_weight": c.get("cnn2d_weight", 0.0),
                        "bigru_weight": c.get("bigru_weight", 0.0),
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
                seq_model=seq_entry,
                cnn2d_model=cnn2d_entry,
                bigru_model=bigru_entry,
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
        joint_map_17: Optional[np.ndarray] = None,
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

        # 1. Run 2D-CNN (4x17x16 raw skeleton spatio-temporal map) + optional BiGRU-v2 (1x16x68)
        cnn2d_probs: Optional[np.ndarray] = None
        bigru_probs: Optional[np.ndarray] = None
        if bundle.cnn2d_model is not None and joint_map_17 is not None:
            jhist = state.joint2d_history.setdefault(
                bundle.exercise, deque(maxlen=bundle.cnn2d_model.seq_len)
            )
            jhist.append(joint_map_17)
            if len(jhist) >= 4:
                seq = np.stack(list(jhist), axis=0).astype(np.float32)  # (L, 17, 2)
                if len(seq) != bundle.cnn2d_model.seq_len:
                    sidx = np.linspace(0, len(seq) - 1, bundle.cnn2d_model.seq_len).round().astype(int)
                    seq = seq[sidx]
                vel = np.diff(seq, axis=0, prepend=seq[:1])
                img2d = np.stack(
                    [seq[:, :, 0].T, seq[:, :, 1].T, vel[:, :, 0].T, vel[:, :, 1].T],
                    axis=0,
                )[np.newaxis, :, :, :]  # (1, 4, 17, 16)
                img2d = ((img2d - bundle.cnn2d_model.norm_mean) / bundle.cnn2d_model.norm_std).astype(np.float32)
                logits2d = bundle.cnn2d_model.session.run(None, {bundle.cnn2d_model.input_name: img2d})[0][0]
                cnn2d_probs = 1.0 / (1.0 + np.exp(-np.clip(logits2d, -30.0, 30.0)))

                if bundle.bigru_model is not None:
                    gru_x = img2d.transpose(0, 3, 1, 2).reshape(1, bundle.bigru_model.seq_len, -1).astype(np.float32)
                    logits_gru = bundle.bigru_model.session.run(None, {bundle.bigru_model.input_name: gru_x})[0][0]
                    bigru_probs = 1.0 / (1.0 + np.exp(-np.clip(logits_gru, -30.0, 30.0)))

        # 2. Fallback 1D-CNN (16-frame feature sequence) if no 2D-CNN
        cnn_probs: Optional[np.ndarray] = None
        if cnn2d_probs is None and bundle.seq_model is not None:
            fhist = state.feature_history.setdefault(
                bundle.exercise, deque(maxlen=bundle.seq_model.seq_len)
            )
            fhist.append(vec[0].copy())
            if len(fhist) >= 4:
                arr = np.stack(list(fhist), axis=0).astype(np.float32)
                if len(arr) != bundle.seq_model.seq_len:
                    sidx = np.linspace(0, len(arr) - 1, bundle.seq_model.seq_len).round().astype(int)
                    arr = arr[sidx]
                delta = np.diff(arr, axis=0, prepend=arr[:1])
                seq_x = np.concatenate([arr, delta], axis=1).T[np.newaxis, :, :]
                seq_x = ((seq_x - bundle.seq_model.norm_mean) / bundle.seq_model.norm_std).astype(np.float32)
                logits = bundle.seq_model.session.run(None, {bundle.seq_model.input_name: seq_x})[0][0]
                cnn_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        for entry in bundle.condition_models:
            outputs = entry.session.run(None, {entry.input_name: vec})
            lgbm_prob_ok = self._extract_prob_positive(outputs)

            if cnn2d_probs is not None and bigru_probs is not None and (entry.cnn2d_weight > 0.0 or entry.bigru_weight > 0.0):
                w2 = entry.cnn2d_weight
                wg = entry.bigru_weight
                wl = entry.lgbm_weight if entry.lgbm_weight is not None else max(0.0, 1.0 - w2 - wg)
                p2 = float(cnn2d_probs[entry.cnn2d_index]) if 0 <= entry.cnn2d_index < len(cnn2d_probs) else lgbm_prob_ok
                pg = float(bigru_probs[entry.bigru_index]) if 0 <= entry.bigru_index < len(bigru_probs) else lgbm_prob_ok
                raw_prob_ok = float(w2 * p2 + wg * pg + wl * lgbm_prob_ok)
            elif cnn2d_probs is not None and entry.cnn2d_weight > 0.0 and 0 <= entry.cnn2d_index < len(cnn2d_probs):
                raw_prob_ok = float(
                    entry.cnn2d_weight * float(cnn2d_probs[entry.cnn2d_index])
                    + (1.0 - entry.cnn2d_weight) * lgbm_prob_ok
                )
            elif cnn_probs is not None and entry.cnn_weight > 0.0 and 0 <= entry.cnn_index < len(cnn_probs):
                raw_prob_ok = float(
                    entry.cnn_weight * float(cnn_probs[entry.cnn_index])
                    + (1.0 - entry.cnn_weight) * lgbm_prob_ok
                )
            else:
                raw_prob_ok = lgbm_prob_ok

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
            jmap = (
                extract_normalized_joint_map_17(
                    payload.keypoints,
                    aspect_ratio=payload.aspect_ratio,
                    joint_order=bundle.cnn2d_model.joints,
                )
                if bundle.cnn2d_model is not None
                else None
            )
            is_correct, confidence, errors = self._infer_bundle(
                bundle, features, visible_names, state, joint_map_17=jmap
            )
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
