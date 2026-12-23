"""
2D-CNN (원본 4x17x16 스켈레톤 시공간 이미지 ONNX) + LightGBM 하이브리드 앙상블 승격 스크립트.
- 이미 학습된 *_2dcnn.onnx 와 *_multilabel_meta.json(LightGBM)을 로드하여
  공식 train 분할에서 4채널 정규화 통계(norm_mean, norm_std)를 추출하고,
  공식 val 분할에서 조건별 최적 가중치(w_2dcnn) + 최적 확률 임계값을 계산합니다.
- 결과를 MLflow에 기록하고 *_multilabel_meta.json 을 'hybrid_lgbm_2dcnn_onnx'로 승격합니다.

사용 예시:
    python ml/src/promote_2dcnn.py --config ml/configs/pushup.yaml
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))
from train_2d_cnn import ORDERED_JOINTS, load_2d_dataset, resolve_mlflow_uri  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def extract_lgbm_pos_probs(outputs: list) -> np.ndarray:
    if len(outputs) > 1 and isinstance(outputs[1], list):
        return np.array([float(d.get(1, 0.5)) for d in outputs[1]], dtype=np.float32)
    return (np.asarray(outputs[0]) == 1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote 2D-CNN + LightGBM hybrid ensemble into serving manifest.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ex = cfg["exercise"]
    ex_name = cfg["aihub_exercise_name"]
    feature_cols: List[str] = cfg["features"]
    out_dir = Path(cfg["output_dir"])
    meta_path = Path(cfg["output_meta_path"])
    onnx_2d_path = out_dir / f"{ex}_2dcnn.onnx"

    if not onnx_2d_path.exists():
        raise FileNotFoundError(f"Missing 2D-CNN ONNX model: {onnx_2d_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cond_specs = meta["conditions"]
    cond_names = [c["condition"] for c in cond_specs]

    # 1. Load 2D skeleton maps (4, 17, 16) using official train/val split
    X_tr_2d, _y_tr_2d, X_va_2d, y_va_2d, va_clips_2d = load_2d_dataset(args.root, ex_name, cond_names)
    norm_mean = X_tr_2d.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    norm_std = (X_tr_2d.std(axis=(0, 2, 3), keepdims=True) + 1e-6).astype(np.float32)
    X_va_2d_n = ((X_va_2d - norm_mean) / norm_std).astype(np.float32)

    # 2. Run 2D-CNN ONNX on val split + single-sample latency benchmark
    sess_2d = ort.InferenceSession(str(onnx_2d_path), providers=["CPUExecutionProvider"])
    inp_2d = sess_2d.get_inputs()[0].name
    probs_2d = sigmoid(sess_2d.run(None, {inp_2d: X_va_2d_n})[0])

    sample_2d = X_va_2d_n[:1]
    t0 = time.perf_counter()
    for _ in range(100):
        sess_2d.run(None, {inp_2d: sample_2d})
    lat_2d_ms = (time.perf_counter() - t0) * 10.0

    # Aggregate 2D-CNN probs by clip_id
    clip_2d: Dict[str, Dict[str, float]] = {}
    clip_y: Dict[str, List[int]] = {}
    for idx, cid in enumerate(va_clips_2d):
        clip_y[cid] = [int(v) for v in y_va_2d[idx]]
        bucket = clip_2d.setdefault(cid, {c["slug"]: [] for c in cond_specs})
        for k, c in enumerate(cond_specs):
            bucket[c["slug"]].append(float(probs_2d[idx, k]))
    clip_2d_mean = {cid: {slug: float(np.mean(vals)) for slug, vals in d.items()} for cid, d in clip_2d.items()}

    # 3. Run LightGBM ONNX on val parquet frames and aggregate by clip_id
    df = pd.read_parquet(cfg["dataset_path"])
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    X_va_frames = val_df[feature_cols].astype(np.float32).to_numpy()

    clip_lgbm_mean: Dict[str, Dict[str, float]] = {}
    for c in cond_specs:
        sess_l = ort.InferenceSession(str(out_dir / c["onnx_file"]), providers=["CPUExecutionProvider"])
        fp = extract_lgbm_pos_probs(sess_l.run(None, {sess_l.get_inputs()[0].name: X_va_frames}))
        tmp = pd.DataFrame({"clip_id": val_df["clip_id"].astype(str), "p": fp}).groupby("clip_id")["p"].mean()
        for cid, pval in tmp.items():
            clip_lgbm_mean.setdefault(cid, {})[c["slug"]] = float(pval)

    common_clips = sorted(set(clip_2d_mean.keys()) & set(clip_lgbm_mean.keys()))
    version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    f1_2d_list, f1_hyb_list, auc_hyb_list = [], [], []
    print(f"\n=== Promoting 2D-CNN + LightGBM Hybrid ({ex_name}) | 2D-CNN ONNX={lat_2d_ms:.3f}ms ===")

    with mlflow.start_run(run_name=f"aihub-{ex}-2dcnn-hybrid-{version}"):
        mlflow.log_param("model_type", "hybrid_lgbm_2dcnn_onnx")
        mlflow.log_metric("cnn2d_onnx_latency_ms", lat_2d_ms)

        for k, c in enumerate(cond_specs):
            slug = c["slug"]
            cname = c["condition"]
            y_true = np.array([clip_y[cid][k] for cid in common_clips], dtype=int)
            p2 = np.array([clip_2d_mean[cid][slug] for cid in common_clips], dtype=np.float32)
            pl = np.array([clip_lgbm_mean[cid][slug] for cid in common_clips], dtype=np.float32)

            f1_2d = float(f1_score(y_true, (p2 >= 0.5).astype(int), average="macro"))
            f1_l = float(f1_score(y_true, (pl >= 0.5).astype(int), average="macro"))

            # Grid-search blend weight w_2d (0.0..1.0) at standard 0.5 threshold first (well-calibrated!)
            best_w = 1.0
            best_f1 = -1.0
            best_auc = -1.0
            best_acc = 0.0
            for w in np.linspace(0.0, 1.0, 11):
                pb = w * p2 + (1.0 - w) * pl
                f1_b = float(f1_score(y_true, (pb >= 0.5).astype(int), average="macro"))
                auc_b = float(roc_auc_score(y_true, pb))
                if (f1_b > best_f1 + 1e-6) or (abs(f1_b - best_f1) <= 1e-6 and auc_b > best_auc):
                    best_w = round(float(w), 2)
                    best_f1 = f1_b
                    best_auc = auc_b
                    best_acc = float(accuracy_score(y_true, (pb >= 0.5).astype(int)))

            f1_2d_list.append(f1_2d)
            f1_hyb_list.append(best_f1)
            auc_hyb_list.append(best_auc)

            c["cnn2d_weight"] = best_w
            c["cnn2d_index"] = k
            c.setdefault("metrics", {})
            c["metrics"]["val_2dcnn_clip_f1"] = round(f1_2d, 4)
            c["metrics"]["val_clip_f1"] = round(best_f1, 4)
            c["metrics"]["val_ensemble_acc"] = round(best_acc, 4)
            c["metrics"]["val_ensemble_auc"] = round(best_auc, 4)

            mlflow.log_param(f"{slug}_w_2dcnn", best_w)
            mlflow.log_metric(f"{slug}_2dcnn_hybrid_f1", best_f1)
            mlflow.log_metric(f"{slug}_2dcnn_hybrid_auc", best_auc)

            print(
                f"  [{cname:<14}] LGBM={f1_l:.4f} | 2D-CNN={f1_2d:.4f} -> "
                f"HYBRID-2D={best_f1:.4f} (w_2d={best_w:.1f}, AUC={best_auc:.4f})"
            )

        mean_2d = float(np.mean(f1_2d_list))
        mean_hyb = float(np.mean(f1_hyb_list))
        mean_auc = float(np.mean(auc_hyb_list))

        mlflow.log_metric("cnn2d_mean_val_clip_f1", mean_2d)
        mlflow.log_metric("mean_val_clip_f1", mean_hyb)
        mlflow.log_metric("mean_val_clip_auc", mean_auc)

        meta["model_type"] = "hybrid_lgbm_2dcnn_onnx"
        meta["model_version"] = version
        meta["cnn2d_model"] = {
            "onnx_file": onnx_2d_path.name,
            "seq_len": 16,
            "joints": [j.lower().replace(" ", "_") for j in ORDERED_JOINTS],
            "norm_mean": norm_mean.squeeze().tolist(),
            "norm_std": norm_std.squeeze().tolist(),
            "latency_ms": round(lat_2d_ms, 4),
        }
        meta["summary_metrics"]["cnn2d_mean_val_clip_f1"] = round(mean_2d, 4)
        meta["summary_metrics"]["mean_val_clip_f1"] = round(mean_hyb, 4)
        meta["summary_metrics"]["mean_val_clip_auc"] = round(mean_auc, 4)

        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(meta_path), artifact_path="hybrid_2dcnn")

        print(
            f"\n=> [{ex.upper()} HYBRID-2D] 2D-CNN={mean_2d:.4f} -> HYBRID-2D={mean_hyb:.4f} "
            f"(Mean AUC={mean_auc:.4f}, 2D-ONNX={lat_2d_ms:.3f}ms)"
        )


if __name__ == "__main__":
    main()
