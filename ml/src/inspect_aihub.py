"""
AI-Hub 피트니스 자세 이미지(dataSetSn=231) 전체 라벨링 데이터셋 고속 EDA 분석 스크립트.
- 이미 압축 해제된 .json 파일과 하위 .zip 파일 내부의 .json을 모두 자동 스캔합니다.
"""

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple


def _parse_json_bytes(split: str, raw: bytes) -> Dict:
    d = json.loads(raw)
    ti = d.get("type_info", {})
    ex = str(ti.get("exercise", "UNKNOWN")).strip()
    cat = str(ti.get("type", "")).strip()
    conds = ti.get("conditions", [])
    is_ok = bool(conds) and all(bool(c.get("value", False)) for c in conds)
    active_samples = []
    for fr in d.get("frames", [])[:2]:
        if isinstance(fr, dict):
            for vd in fr.values():
                if isinstance(vd, dict) and "active" in vd:
                    active_samples.append(str(vd["active"]))
    return {
        "error": False,
        "split": split,
        "exercise": ex,
        "type": cat,
        "is_ok": is_ok,
        "conditions": [(str(c.get("condition", "")).strip(), bool(c.get("value", False))) for c in conds],
        "active": active_samples,
        "num_frames": len(d.get("frames", [])),
    }


def _read_json_file(args: Tuple[str, Path]) -> Dict:
    split, path = args
    try:
        return _parse_json_bytes(split, path.read_bytes())
    except Exception:
        return {"error": True}


def _read_zip_archive(args: Tuple[str, Path]) -> List[Dict]:
    split, zip_path = args
    results: List[Dict] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in zf.namelist():
                lower = name.lower()
                if not lower.endswith(".json") or lower.endswith("-3d.json"):
                    continue
                try:
                    results.append(_parse_json_bytes(split, zf.read(name)))
                except Exception:
                    results.append({"error": True})
    except Exception:
        results.append({"error": True})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect AI-Hub #231 dataset statistics (JSON + ZIP).")
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    json_jobs: List[Tuple[str, Path]] = []
    zip_jobs: List[Tuple[str, Path]] = []
    for split in ("train", "val"):
        split_dir = args.root / split
        if not split_dir.exists():
            continue
        for f in split_dir.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if low.endswith(".zip"):
                zip_jobs.append((split, f))
            elif low.endswith(".json") and not low.endswith("-3d.json"):
                json_jobs.append((split, f))

    stats = defaultdict(
        lambda: {
            "type": "",
            "train_ok": 0,
            "train_err": 0,
            "val_ok": 0,
            "val_err": 0,
            "conditions": set(),
            "condition_false_counts": Counter(),
        }
    )
    active_vals = Counter()
    frame_counts = Counter()
    parse_errors = 0
    total_clips = 0

    def ingest(res: Dict) -> None:
        nonlocal parse_errors, total_clips
        if not res or res.get("error"):
            parse_errors += 1
            return
        total_clips += 1
        ex = res["exercise"]
        s = stats[ex]
        s["type"] = res["type"]
        key = f"{res['split']}_ok" if res["is_ok"] else f"{res['split']}_err"
        s[key] += 1
        for cname, val in res["conditions"]:
            s["conditions"].add(cname)
            if not val:
                s["condition_false_counts"][cname] += 1
        for a in res["active"]:
            active_vals[a] += 1
        frame_counts[res["num_frames"]] += 1

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_read_json_file, json_jobs):
            ingest(res)
        for batch in pool.map(_read_zip_archive, zip_jobs):
            for res in batch:
                ingest(res)

    print(f"Loose 2D JSON files    : {len(json_jobs)}")
    print(f"ZIP archives scanned   : {len(zip_jobs)}")
    print(f"Total 2D JSON clips    : {total_clips}")
    print(f"Total unique exercises : {len(stats)}")
    print(f"Parse errors           : {parse_errors}")
    print(f"Active field values    : {dict(active_vals)}")
    print(f"Frames per clip (top5) : {dict(frame_counts.most_common(5))}")
    print()
    print(f"{'Category':<10} | {'Exercise':<28} | {'Tr_OK':>5} | {'Tr_ERR':>6} | {'Va_OK':>5} | {'Va_ERR':>6}")
    print("-" * 78)
    for ex, s in sorted(stats.items(), key=lambda x: (x[1]["type"], -(x[1]["train_ok"] + x[1]["train_err"]))):
        print(
            f"{s['type']:<10} | {ex:<28} | {s['train_ok']:>5} | {s['train_err']:>6} | {s['val_ok']:>5} | {s['val_err']:>6}"
        )

    print("\n=== 주요 운동별 세부 오류 조건 (conditions) ===")
    keywords = ("스쿼트", "푸시업", "푸쉬업", "런지", "플랭크", "데드리프트")
    for ex, s in sorted(stats.items()):
        if any(k in ex for k in keywords):
            print(
                f"\n[{ex}] ({s['type']}) - train={s['train_ok']}ok/{s['train_err']}err, "
                f"val={s['val_ok']}ok/{s['val_err']}err"
            )
            for cname in sorted(s["conditions"]):
                print(f"  - {cname} (오류 클립 수: {s['condition_false_counts'][cname]})")


if __name__ == "__main__":
    main()
