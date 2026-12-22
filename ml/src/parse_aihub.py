"""
AI-Hub 피트니스 자세 이미지(dataSetSn=231) 공식 train/val 라벨링 데이터 파서.
- 압축 해제된 .json 및 하위 .zip 내부 .json을 직접 읽으며 중복 클립(key+파일명)을 자동 제거합니다.
- active == "Yes" 실제 운동 프레임만 필터링하고, 각 세부 조건(conditions)을 Multi-Label 컬럼으로 저장합니다.
- 백엔드(backend/app/services/pose_features.py)와 100% 동일한 22개 생체역학 피처를 계산합니다.

사용 예시:
    python ml/src/parse_aihub.py --root ml/data/raw/aibub --exercise "바벨 스쿼트" --out-dir ml/data/processed
"""

import argparse
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Reuse exact backend feature extractor so train/serve feature definitions never drift
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))
from app.services.pose_features import extract_squat_features_from_dict  # noqa: E402

AIHUB_TO_STANDARD = {
    "Nose": "nose",
    "Left Ear": "left_ear",
    "Right Ear": "right_ear",
    "Left Shoulder": "left_shoulder",
    "Right Shoulder": "right_shoulder",
    "Left Elbow": "left_elbow",
    "Right Elbow": "right_elbow",
    "Left Wrist": "left_wrist",
    "Right Wrist": "right_wrist",
    "Left Hip": "left_hip",
    "Right Hip": "right_hip",
    "Left Knee": "left_knee",
    "Right Knee": "right_knee",
    "Left Ankle": "left_ankle",
    "Right Ankle": "right_ankle",
    "Left Foot": "left_foot",
    "Right Foot": "right_foot",
}


def _extract_rows_from_doc(
    d: Dict,
    split: str,
    clip_id: str,
    exercise_filter: str,
    active_only: bool,
) -> List[Dict]:
    ti = d.get("type_info", {})
    ex_name = str(ti.get("exercise", "")).strip()
    if exercise_filter and exercise_filter != ex_name and exercise_filter not in ex_name:
        return []

    conds = ti.get("conditions", [])
    if not conds:
        return []

    cond_map = {str(c.get("condition", "")).strip(): int(bool(c.get("value", False))) for c in conds}
    all_correct = int(all(v == 1 for v in cond_map.values()))

    rows: List[Dict] = []
    for frame_idx, frame in enumerate(d.get("frames", [])):
        if not isinstance(frame, dict):
            continue
        for view_key, view_data in frame.items():
            if not isinstance(view_data, dict) or "pts" not in view_data:
                continue
            if active_only and str(view_data.get("active", "Yes")).lower() != "yes":
                continue

            raw_pts: Dict[str, Tuple[float, float]] = {}
            for k, v in view_data["pts"].items():
                std_name = AIHUB_TO_STANDARD.get(k)
                if std_name and isinstance(v, dict) and "x" in v and "y" in v:
                    raw_pts[std_name] = (float(v["x"]), float(v["y"]))

            feats = extract_squat_features_from_dict(raw_pts)
            if feats is None:
                continue

            row = dict(feats)
            row["split"] = split
            row["clip_id"] = clip_id
            row["frame_idx"] = frame_idx
            row["view"] = view_key
            row["label"] = all_correct
            for cname, cval in cond_map.items():
                row[f"cond::{cname}"] = cval
            rows.append(row)
    return rows


def _process_zip(args: Tuple[str, Path, str, bool]) -> List[Tuple[str, List[Dict]]]:
    split, zip_path, exercise_filter, active_only = args
    out: List[Tuple[str, List[Dict]]] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                low = member.lower()
                if not low.endswith(".json") or low.endswith("-3d.json"):
                    continue
                clip_id = Path(member).stem
                try:
                    doc = json.loads(zf.read(member))
                except Exception:
                    continue
                rows = _extract_rows_from_doc(doc, split, clip_id, exercise_filter, active_only)
                if rows:
                    out.append((f"{split}:{clip_id}", rows))
    except Exception:
        pass
    return out


def _process_json(args: Tuple[str, Path, str, bool]) -> Tuple[str, List[Dict]]:
    split, json_path, exercise_filter, active_only = args
    clip_id = json_path.stem
    try:
        doc = json.loads(json_path.read_bytes())
    except Exception:
        return (f"{split}:{clip_id}", [])
    rows = _extract_rows_from_doc(doc, split, clip_id, exercise_filter, active_only)
    return (f"{split}:{clip_id}", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse AI-Hub #231 train/val JSON+ZIP into multi-label features.")
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    parser.add_argument("--exercise", type=str, default="바벨 스쿼트")
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/processed"))
    parser.add_argument("--slug", type=str, default="squat")
    parser.add_argument("--include-inactive", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    active_only = not args.include_inactive
    json_jobs: List[Tuple[str, Path, str, bool]] = []
    zip_jobs: List[Tuple[str, Path, str, bool]] = []

    for split in ("train", "val"):
        sdir = args.root / split
        if not sdir.exists():
            continue
        for f in sdir.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if low.endswith(".zip"):
                zip_jobs.append((split, f, args.exercise, active_only))
            elif low.endswith(".json") and not low.endswith("-3d.json"):
                json_jobs.append((split, f, args.exercise, active_only))

    seen_clips = set()
    all_rows: List[Dict] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dedup_key, rows in pool.map(_process_json, json_jobs):
            if rows and dedup_key not in seen_clips:
                seen_clips.add(dedup_key)
                all_rows.extend(rows)
        for batch in pool.map(_process_zip, zip_jobs):
            for dedup_key, rows in batch:
                if rows and dedup_key not in seen_clips:
                    seen_clips.add(dedup_key)
                    all_rows.extend(rows)

    if not all_rows:
        raise SystemExit(f"No matching frames found for exercise='{args.exercise}' under {args.root}")

    df = pd.DataFrame(all_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.slug}_aihub_features.parquet"
    df.to_parquet(out_path, index=False)

    cond_cols = [c for c in df.columns if c.startswith("cond::")]
    print(f"Saved {len(df)} active frames ({len(seen_clips)} unique clips) -> {out_path}")
    for split in ("train", "val"):
        sub = df[df["split"] == split]
        print(f"  [{split}] frames={len(sub)}, clips={sub['clip_id'].nunique()}, all_correct_ratio={sub['label'].mean():.3f}")
        for cc in cond_cols:
            print(f"    - {cc.replace('cond::', '')}: positive_ratio={sub[cc].mean():.3f}")


if __name__ == "__main__":
    main()
