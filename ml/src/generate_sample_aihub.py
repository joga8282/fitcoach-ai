"""
AI-Hub 피트니스 자세 이미지(dataSetSn=231) 스키마 기반 합성 샘플 JSON 생성기.
실제 AI-Hub 데이터 다운로드 전, 전체 파이프라인(파싱 → 학습 → ONNX 변환 → FastAPI 추론)
동작을 검증하기 위해 멀티뷰(view1~view5) 스쿼트 정/오류 자세 JSON을 생성합니다.

사용 예시:
    python ml/src/generate_sample_aihub.py --output-dir ml/data/raw/sample_aihub --num-clips 40
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

VIEWS = ["view1", "view2", "view3", "view4", "view5"]


def _make_pose(
    rng: np.random.Generator,
    knee_bend: float,
    back_tilt_rad: float,
    knee_valgus_factor: float,
    shoulder_tilt: float,
    view_idx: int,
) -> Dict[str, Dict[str, float]]:
    """
    Generate realistic 2D pixel keypoints (1920x1080 canvas) for a squat frame.
    knee_bend: 0.0 (standing) -> 1.0 (deep squat)
    back_tilt_rad: forward lean angle in radians
    knee_valgus_factor: 1.0 (normal) -> <0.75 (knees caving inward)
    """
    cx = 960.0 + rng.normal(0, 25.0)
    ankle_y = 920.0 + rng.normal(0, 10.0)
    scale = rng.uniform(0.88, 1.15)  # simulate height / camera distance variation

    hip_half_w = 85.0 * scale
    sh_half_w = 110.0 * scale

    # Perspective adjustment across 5 camera views (front -> oblique -> side)
    view_x_scale = [1.0, 0.85, 0.65, 0.45, 0.92][view_idx % 5]
    depth_shift_x = [0.0, 35.0, 75.0, 110.0, -35.0][view_idx % 5] * scale

    shin_len = 230.0 * scale
    thigh_len = 240.0 * scale
    torso_len = 290.0 * scale

    # Squat vertical drop & horizontal knee/hip displacement
    knee_y = ankle_y - shin_len * math.cos(0.45 * knee_bend)
    knee_x_off = depth_shift_x * (0.3 + 0.7 * knee_bend)

    hip_y = knee_y - thigh_len * math.cos(1.35 * knee_bend)
    hip_x_off = -depth_shift_x * (0.2 + 0.8 * knee_bend)

    sh_y = hip_y - torso_len * math.cos(back_tilt_rad)
    sh_x_off = hip_x_off + torso_len * math.sin(back_tilt_rad) * (1.0 if depth_shift_x >= 0 else -1.0)

    def jitter(val: float) -> float:
        return round(float(val + rng.normal(0, 3.5)), 2)

    eff_hip_w = hip_half_w * view_x_scale
    eff_sh_w = sh_half_w * view_x_scale
    eff_knee_w = eff_hip_w * knee_valgus_factor

    return {
        "Left Shoulder": {"x": jitter(cx + sh_x_off - eff_sh_w), "y": jitter(sh_y - shoulder_tilt * torso_len)},
        "Right Shoulder": {"x": jitter(cx + sh_x_off + eff_sh_w), "y": jitter(sh_y + shoulder_tilt * torso_len)},
        "Left Hip": {"x": jitter(cx + hip_x_off - eff_hip_w), "y": jitter(hip_y)},
        "Right Hip": {"x": jitter(cx + hip_x_off + eff_hip_w), "y": jitter(hip_y)},
        "Left Knee": {"x": jitter(cx + knee_x_off - eff_knee_w), "y": jitter(knee_y)},
        "Right Knee": {"x": jitter(cx + knee_x_off + eff_knee_w), "y": jitter(knee_y)},
        "Left Ankle": {"x": jitter(cx - eff_hip_w), "y": jitter(ankle_y)},
        "Right Ankle": {"x": jitter(cx + eff_hip_w), "y": jitter(ankle_y)},
    }


def generate_clip(rng: np.random.Generator, clip_idx: int, is_correct: bool, frames_per_clip: int) -> Dict:
    error_mode = "none" if is_correct else str(rng.choice(["back_tilt", "knee_valgus", "shoulder_imbalance"]))

    conditions: List[Dict] = [
        {"condition": "척추의 중립", "value": error_mode != "back_tilt"},
        {"condition": "무릎 위치 정렬", "value": error_mode != "knee_valgus"},
        {"condition": "상체 좌우 균형", "value": error_mode != "shoulder_imbalance"},
    ]

    frames: List[Dict] = []
    for f_idx in range(frames_per_clip):
        # Simulate squat descent -> bottom -> ascent wave
        phase_t = math.sin(math.pi * (f_idx + 1) / (frames_per_clip + 1))
        knee_bend = float(np.clip(phase_t * rng.uniform(0.75, 1.0), 0.15, 1.0))

        if error_mode == "back_tilt":
            back_tilt_rad = math.radians(rng.uniform(48.0, 68.0))
        else:
            back_tilt_rad = math.radians(rng.uniform(8.0, 32.0))

        if error_mode == "knee_valgus":
            knee_valgus_factor = float(rng.uniform(0.45, 0.72))
        else:
            knee_valgus_factor = float(rng.uniform(0.92, 1.15))

        if error_mode == "shoulder_imbalance":
            shoulder_tilt = float(rng.uniform(0.11, 0.20) * rng.choice([-1.0, 1.0]))
        else:
            shoulder_tilt = float(rng.uniform(-0.04, 0.04))

        frame_obj: Dict = {"frame_no": f_idx * 2 + 1}
        for v_idx, view_name in enumerate(VIEWS):
            frame_obj[view_name] = {
                "img_key": f"sample_squat/clip_{clip_idx:03d}/{view_name}/{f_idx:04d}.jpg",
                "pts": _make_pose(
                    rng=rng,
                    knee_bend=knee_bend,
                    back_tilt_rad=back_tilt_rad,
                    knee_valgus_factor=knee_valgus_factor,
                    shoulder_tilt=shoulder_tilt,
                    view_idx=v_idx,
                ),
            }
        frames.append(frame_obj)

    return {
        "type_info": {
            "key": f"sample_squat_{clip_idx:03d}",
            "exercise": "스쿼트 (squat)",
            "conditions": conditions,
        },
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic AI-Hub #231 squat JSON files.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/data/raw/sample_aihub"))
    parser.add_argument("--num-clips", type=int, default=40, help="Total number of clips (50%% correct, 50%% error)")
    parser.add_argument("--frames-per-clip", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(args.num_clips):
        is_correct = idx % 2 == 0
        clip = generate_clip(rng, idx, is_correct=is_correct, frames_per_clip=args.frames_per_clip)
        label_tag = "correct" if is_correct else "error"
        out_path = args.output_dir / f"squat_{idx:03d}_{label_tag}.json"
        out_path.write_text(json.dumps(clip, ensure_ascii=False, indent=2), encoding="utf-8")

    total_samples = args.num_clips * args.frames_per_clip * len(VIEWS)
    print(f"Generated {args.num_clips} AI-Hub sample JSON clips ({total_samples} multi-view frames) in {args.output_dir}")


if __name__ == "__main__":
    main()
