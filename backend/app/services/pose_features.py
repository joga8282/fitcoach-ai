import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.schemas.posture import Keypoint

# Core 22 features used by squat model (kept backwards-compatible)
SQUAT_FEATURE_NAMES: List[str] = [
    "left_knee_deg",
    "right_knee_deg",
    "knee_deg_diff",
    "left_hip_deg",
    "right_hip_deg",
    "back_tilt_deg",
    "knee_hip_width_ratio",
    "knee_ankle_width_ratio",
    "ankle_hip_width_ratio",
    "knee_foot_offset_left",
    "knee_foot_offset_right",
    "hip_below_knee_norm",
    "shoulder_level_diff",
    "hip_level_diff",
    "ankle_level_diff",
    "shoulder_width_norm",
    "head_tilt_deg",
    "nose_rel_x",
    "nose_rel_y",
    "ear_level_diff",
    "foot_ankle_y_left",
    "foot_ankle_y_right",
]

# Full 29 biomechanical features (adds arm/elbow/wrist/body-line metrics for pushup & lunge)
ALL_POSTURE_FEATURE_NAMES: List[str] = SQUAT_FEATURE_NAMES + [
    "left_elbow_deg",
    "right_elbow_deg",
    "elbow_deg_diff",
    "body_line_deg",
    "wrist_shoulder_x_diff",
    "wrist_shoulder_y_diff",
    "hip_knee_y_diff_lr",
]

# 17 standard joints in anatomical order matching Skeleton2DCNN (4, 17, 16)
STANDARD_JOINTS_17: List[str] = [
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
]


def _angle_deg(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cos_val = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return round(math.degrees(math.acos(cos_val)), 2)


def _vertical_tilt_deg(top: Tuple[float, float], bottom: Tuple[float, float]) -> float:
    vec = np.array([top[0] - bottom[0], top[1] - bottom[1]], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(vec, np.array([0.0, -1.0])) / norm, -1.0, 1.0))
    return round(math.degrees(math.acos(cos_val)), 2)


def _mid(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if a and b:
        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return a or b


def extract_squat_features_from_dict(
    raw_pts: Dict[str, Tuple[float, float]],
    aspect_ratio: float = 1.0,
) -> Optional[Dict[str, float]]:
    """
    Universal 29-feature extractor operating on {keypoint_name: (x, y)}.
    Applies aspect_ratio (videoWidth / videoHeight) to x so normalized 0..1 MediaPipe
    coordinates become isotropic (matching AI-Hub square pixel space) before computing
    angles and torso-length scaling.
    """
    if not raw_pts:
        return None

    ar = aspect_ratio if (aspect_ratio and 0.25 <= aspect_ratio <= 4.0) else 1.0
    iso_pts: Dict[str, Tuple[float, float]] = {
        k: (x * ar, y) for k, (x, y) in raw_pts.items()
    }

    hip_mid_raw = _mid(iso_pts.get("left_hip"), iso_pts.get("right_hip"))
    if hip_mid_raw is None:
        return None

    sh_mid_raw = _mid(iso_pts.get("left_shoulder"), iso_pts.get("right_shoulder"))
    scale = 1.0
    if sh_mid_raw is not None:
        torso = math.hypot(sh_mid_raw[0] - hip_mid_raw[0], sh_mid_raw[1] - hip_mid_raw[1])
        if torso > 1e-4:
            scale = torso

    pts: Dict[str, Tuple[float, float]] = {
        k: ((x - hip_mid_raw[0]) / scale, (y - hip_mid_raw[1]) / scale)
        for k, (x, y) in iso_pts.items()
    }

    def side_angle(a: str, b: str, c: str, fallback: float = 175.0) -> float:
        if a in pts and b in pts and c in pts:
            return _angle_deg(pts[a], pts[b], pts[c])
        return fallback

    left_knee_deg = side_angle("left_hip", "left_knee", "left_ankle")
    right_knee_deg = side_angle("right_hip", "right_knee", "right_ankle", fallback=left_knee_deg)
    if "left_knee" not in pts and "right_knee" in pts:
        left_knee_deg = right_knee_deg
    knee_deg_diff = round(abs(left_knee_deg - right_knee_deg), 2)

    left_hip_deg = side_angle("left_shoulder", "left_hip", "left_knee")
    right_hip_deg = side_angle("right_shoulder", "right_hip", "right_knee", fallback=left_hip_deg)
    if "left_hip" not in pts and "right_hip" in pts:
        left_hip_deg = right_hip_deg

    left_elbow_deg = side_angle("left_shoulder", "left_elbow", "left_wrist")
    right_elbow_deg = side_angle("right_shoulder", "right_elbow", "right_wrist", fallback=left_elbow_deg)
    if "left_elbow" not in pts and "right_elbow" in pts:
        left_elbow_deg = right_elbow_deg
    elbow_deg_diff = round(abs(left_elbow_deg - right_elbow_deg), 2)

    l_sh, r_sh = pts.get("left_shoulder"), pts.get("right_shoulder")
    l_wr, r_wr = pts.get("left_wrist"), pts.get("right_wrist")
    l_hip, r_hip = pts.get("left_hip"), pts.get("right_hip")
    l_kn, r_kn = pts.get("left_knee"), pts.get("right_knee")
    l_an, r_an = pts.get("left_ankle"), pts.get("right_ankle")
    l_ft, r_ft = pts.get("left_foot"), pts.get("right_foot")
    l_ear, r_ear = pts.get("left_ear"), pts.get("right_ear")
    nose = pts.get("nose")

    sh_mid = _mid(l_sh, r_sh)
    hip_mid = _mid(l_hip, r_hip)
    an_mid = _mid(l_an, r_an)
    wr_mid = _mid(l_wr, r_wr)

    back_tilt_deg = _vertical_tilt_deg(sh_mid, hip_mid) if (sh_mid and hip_mid) else 0.0
    body_line_deg = _angle_deg(sh_mid, hip_mid, an_mid) if (sh_mid and hip_mid and an_mid) else 175.0

    # Wrist relative to shoulder (push-up chest depth & hand placement)
    wrist_shoulder_x_diff = round(abs(wr_mid[0] - sh_mid[0]), 3) if (wr_mid and sh_mid) else 0.0
    wrist_shoulder_y_diff = round(wr_mid[1] - sh_mid[1], 3) if (wr_mid and sh_mid) else 0.5

    # Lunge front/back knee vertical separation
    hip_knee_y_diff_lr = round(abs(l_kn[1] - r_kn[1]), 3) if (l_kn and r_kn) else 0.0

    # Width ratios (front/oblique alignment & knee valgus cues)
    hip_w = abs(l_hip[0] - r_hip[0]) if (l_hip and r_hip) else 0.0
    knee_w = abs(l_kn[0] - r_kn[0]) if (l_kn and r_kn) else 0.0
    ankle_w = abs(l_an[0] - r_an[0]) if (l_an and r_an) else 0.0
    shoulder_width_norm = round(abs(l_sh[0] - r_sh[0]), 3) if (l_sh and r_sh) else 0.5

    knee_hip_width_ratio = round(knee_w / hip_w, 3) if hip_w > 0.05 else 1.0
    knee_ankle_width_ratio = round(knee_w / ankle_w, 3) if ankle_w > 0.05 else 1.0
    ankle_hip_width_ratio = round(ankle_w / hip_w, 3) if hip_w > 0.05 else 1.0

    knee_foot_offset_left = round(l_kn[0] - (l_ft[0] if l_ft else l_an[0]), 3) if (l_kn and (l_ft or l_an)) else 0.0
    knee_foot_offset_right = round(r_kn[0] - (r_ft[0] if r_ft else r_an[0]), 3) if (r_kn and (r_ft or r_an)) else 0.0

    hip_y = [p[1] for p in (l_hip, r_hip) if p is not None]
    knee_y = [p[1] for p in (l_kn, r_kn) if p is not None]
    hip_below_knee_norm = round(float(np.mean(hip_y) - np.mean(knee_y)), 3) if (hip_y and knee_y) else -0.5

    shoulder_level_diff = round(abs(l_sh[1] - r_sh[1]), 3) if (l_sh and r_sh) else 0.0
    hip_level_diff = round(abs(l_hip[1] - r_hip[1]), 3) if (l_hip and r_hip) else 0.0
    ankle_level_diff = round(abs(l_an[1] - r_an[1]), 3) if (l_an and r_an) else 0.0

    # Head alignment features
    head_ref = nose or _mid(l_ear, r_ear)
    head_tilt_deg = _vertical_tilt_deg(head_ref, sh_mid) if (head_ref and sh_mid) else 0.0
    nose_rel_x = round(nose[0] - sh_mid[0], 3) if (nose and sh_mid) else 0.0
    nose_rel_y = round(nose[1] - sh_mid[1], 3) if (nose and sh_mid) else -0.35
    ear_level_diff = round(abs(l_ear[1] - r_ear[1]), 3) if (l_ear and r_ear) else 0.0

    # Foot stability features
    foot_ankle_y_left = round(l_ft[1] - l_an[1], 3) if (l_ft and l_an) else 0.08
    foot_ankle_y_right = round(r_ft[1] - r_an[1], 3) if (r_ft and r_an) else 0.08

    return {
        "left_knee_deg": left_knee_deg,
        "right_knee_deg": right_knee_deg,
        "knee_deg_diff": knee_deg_diff,
        "left_hip_deg": left_hip_deg,
        "right_hip_deg": right_hip_deg,
        "back_tilt_deg": back_tilt_deg,
        "knee_hip_width_ratio": knee_hip_width_ratio,
        "knee_ankle_width_ratio": knee_ankle_width_ratio,
        "ankle_hip_width_ratio": ankle_hip_width_ratio,
        "knee_foot_offset_left": knee_foot_offset_left,
        "knee_foot_offset_right": knee_foot_offset_right,
        "hip_below_knee_norm": hip_below_knee_norm,
        "shoulder_level_diff": shoulder_level_diff,
        "hip_level_diff": hip_level_diff,
        "ankle_level_diff": ankle_level_diff,
        "shoulder_width_norm": shoulder_width_norm,
        "head_tilt_deg": head_tilt_deg,
        "nose_rel_x": nose_rel_x,
        "nose_rel_y": nose_rel_y,
        "ear_level_diff": ear_level_diff,
        "foot_ankle_y_left": foot_ankle_y_left,
        "foot_ankle_y_right": foot_ankle_y_right,
        "left_elbow_deg": left_elbow_deg,
        "right_elbow_deg": right_elbow_deg,
        "elbow_deg_diff": elbow_deg_diff,
        "body_line_deg": body_line_deg,
        "wrist_shoulder_x_diff": wrist_shoulder_x_diff,
        "wrist_shoulder_y_diff": wrist_shoulder_y_diff,
        "hip_knee_y_diff_lr": hip_knee_y_diff_lr,
    }


def extract_squat_features(
    keypoints: List[Keypoint],
    min_score: float = 0.3,
    aspect_ratio: float = 1.0,
) -> Optional[Dict[str, float]]:
    """Extract normalized 29 geometric & angle features from Keypoint list."""
    raw_pts: Dict[str, Tuple[float, float]] = {
        kp.name: (kp.x, kp.y) for kp in keypoints if kp.score >= min_score
    }
    return extract_squat_features_from_dict(raw_pts, aspect_ratio=aspect_ratio)


def features_to_vector(features: Dict[str, float], feature_names: Optional[List[str]] = None) -> np.ndarray:
    """Convert feature dict to fixed-order float32 array for ONNX inference."""
    names = feature_names or SQUAT_FEATURE_NAMES
    return np.array([[features[name] for name in names]], dtype=np.float32)


def extract_normalized_joint_map_17(
    keypoints: List[Keypoint],
    min_score: float = 0.3,
    aspect_ratio: float = 1.0,
    joint_order: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    """
    Build (17, 2) pelvis-centered, torso-scaled isotropic 2D joint array for Skeleton2DCNN.
    Matches ml/src/train_2d_cnn.py::_normalize_frame_joints identically.
    """
    ar = aspect_ratio if (aspect_ratio and 0.25 <= aspect_ratio <= 4.0) else 1.0
    iso_pts: Dict[str, Tuple[float, float]] = {
        kp.name: (kp.x * ar, kp.y) for kp in keypoints if kp.score >= min_score
    }
    hip_mid = _mid(iso_pts.get("left_hip"), iso_pts.get("right_hip"))
    if hip_mid is None:
        return None

    sh_mid = _mid(iso_pts.get("left_shoulder"), iso_pts.get("right_shoulder"))
    scale = 1.0
    if sh_mid is not None:
        torso = math.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1])
        if torso > 1e-4:
            scale = torso

    order = joint_order or STANDARD_JOINTS_17
    arr = np.zeros((len(order), 2), dtype=np.float32)
    for j_idx, name in enumerate(order):
        p = iso_pts.get(name)
        if p is not None:
            arr[j_idx, 0] = (p[0] - hip_mid[0]) / scale
            arr[j_idx, 1] = (p[1] - hip_mid[1]) / scale
    return arr
