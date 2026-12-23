"""
LightGBM (단일 프레임) + PyTorch 1D-CNN (16프레임 시퀀스) 확률 가중 평균(Soft-Voting) 앙상블 최적화기.
- 공식 val 데이터셋에서 각 조건별로 최적의 1D-CNN 가중치(w_cnn)를 탐색하고,
  LightGBM vs 1D-CNN vs Hybrid Ensemble의 Clip Macro F1 & AUC를 정량 비교합니다.
- 최적 가중치와 1D-CNN ONNX 메타정보를 *_multilabel_meta.json에 통합하여
  FastAPI 서버가 실시간으로 하이브리드 앙상블 추론을 바로 수행하도록 업데이트합니다.

사용 예시:
    python ml/src/build_ensemble.py --config ml/configs/pushup.yaml
"""

import argparse
import json
import os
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


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def extract_lgbm_pos_probs(outputs: list) -> np.ndarray:
    if len(outputs) > 1 and isinstance(outputs[1], list):
        return np.array([float(d.get(1, 0.5)) for d in outputs[1]], dtype=np.float32)
    return (np.asarray(outputs[0]) == 1).astype(np.float32)


def resolve_mlflow_uri() -> str:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    local_db = Path("ml/mlflow.db").resolve().as_posix()
    local_uri = f"sqlite:///{local_db}"
    if tracking_uri.startswith("http"):
        import urllib.request

        try:
            urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=1.5)
            return tracking_uri
        except Exception:
            return local_uri
    return tracking_uri or local_uri


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Soft-Voting LightGBM + 1D-CNN ONNX hybrid ensemble.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ex = cfg["exercise"]
    feature_cols: List[str] = cfg["features"]
    out_dir = Path(cfg["output_dir"])
    lgbm_meta_path = Path(cfg["output_meta_path"])
    seq_meta_path = out_dir / f"{ex}_seq_1dcnn_meta.json"

    lgbm_meta = json.loads(lgbm_meta_path.read_text(encoding="utf-8"))
    seq_meta = json.loads(seq_meta_path.read_text(encoding="utf-8"))
    seq_len = int(seq_meta["seq_len"])
    norm_mean = np.array(seq_meta["norm_mean"], dtype=np.float32).reshape(1, -1, 1)
    norm_std = np.array(seq_meta["norm_std"], dtype=np.float32).reshape(1, -1, 1)

    df = pd.read_parquet(cfg["dataset_path"])
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)

    # 1. Run LightGBM ONNX on all val frames
    X_val_frames = val_df[feature_cols].astype(np.float32).to_numpy()
    cond_specs = lgbm_meta["conditions"]
    lgbm_frame_probs: Dict[str, np.ndarray] = {}

    for c_meta in cond_specs:
        sess = ort.InferenceSession(str(out_dir / c_meta["onnx_file"]), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        lgbm_frame_probs[c_meta["slug"]] = extract_lgbm_pos_probs(sess.run(None, {inp: X_val_frames}))

    # 2. Build (clip_id, view) sequences aligned with LightGBM view-level mean probs
    seq_inputs = []
    seq_clip_ids = []
    seq_y_true = []
    seq_lgbm_probs = []
    cond_cols = [f"cond::{c['condition']}" for c in cond_specs]

    for (clip_id, _view), grp in val_df.sort_values("frame_idx").groupby(["clip_id", "view"], sort=False):
        idxs = grp.index.to_numpy()
        arr = grp[feature_cols].to_numpy(dtype=np.float32)
        if len(arr) < 4:
            continue
        if len(arr) != seq_len:
            sample_idx = np.linspace(0, len(arr) - 1, seq_len).round().astype(int)
            arr = arr[sample_idx]
        delta = np.diff(arr, axis=0, prepend=arr[:1])
        combined = np.concatenate([arr, delta], axis=1).T  # (2*F, T)
        seq_inputs.append(combined)
        seq_clip_ids.append(str(clip_id))
        seq_y_true.append(grp[cond_cols].iloc[0].to_numpy(dtype=int))
        seq_lgbm_probs.append([float(lgbm_frame_probs[c["slug"]][idxs].mean()) for c in cond_specs])

    X_seq = (np.stack(seq_inputs, axis=0) - norm_mean) / norm_std
    Y_true = np.stack(seq_y_true, axis=0)
    P_lgbm_seq = np.array(seq_lgbm_probs, dtype=np.float32)

    # 3. Run 1D-CNN ONNX on all val sequences + benchmark single-sequence latency
    cnn_sess = ort.InferenceSession(str(out_dir / seq_meta["onnx_file"]), providers=["CPUExecutionProvider"])
    cnn_inp = cnn_sess.get_inputs()[0].name
    cnn_logits = cnn_sess.run(None, {cnn_inp: X_seq.astype(np.float32)})[0]
    P_cnn_seq = sigmoid(cnn_logits)

    sample_seq = X_seq[:1].astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(100):
        cnn_sess.run(None, {cnn_inp: sample_seq})
    cnn_lat_ms = (time.perf_counter() - t0) * 10.0

    # 4. Optimize per-condition blending weight w_cnn on clip-level predictions
    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    lgbm_f1s, cnn_f1s, ens_f1s = [], [], []
    print(f"\n=== Hybrid Soft-Voting Ensemble ({cfg['aihub_exercise_name']}) | 1D-CNN ONNX={cnn_lat_ms:.3f}ms ===")

    with mlflow.start_run(run_name=f"aihub-{ex}-hybrid-ensemble-{version}"):
        mlflow.log_param("ensemble_type", "soft_voting_lgbm_1dcnn")
        mlflow.log_metric("cnn_onnx_latency_ms", cnn_lat_ms)

        for idx, c_meta in enumerate(cond_specs):
            cname = c_meta["condition"]
            slug = c_meta["slug"]

            cdf = (
                pd.DataFrame(
                    {
                        "clip_id": seq_clip_ids,
                        "y": Y_true[:, idx],
                        "p_lgbm": P_lgbm_seq[:, idx],
                        "p_cnn": P_cnn_seq[:, idx],
                    }
                )
                .groupby("clip_id", as_index=False)
                .agg({"y": "first", "p_lgbm": "mean", "p_cnn": "mean"})
            )
            y_clip = cdf["y"].to_numpy()
            pl = cdf["p_lgbm"].to_numpy()
            pc = cdf["p_cnn"].to_numpy()

            f1_lgbm = float(f1_score(y_clip, (pl >= 0.5).astype(int), average="macro"))
            f1_cnn = float(f1_score(y_clip, (pc >= 0.5).astype(int), average="macro"))

            best_w = 0.0
            best_f1 = -1.0
            best_auc = -1.0
            best_acc = 0.0
            for w in np.linspace(0.0, 1.0, 11):
                pb = w * pc + (1.0 - w) * pl
                f1_b = float(f1_score(y_clip, (pb >= 0.5).astype(int), average="macro"))
                auc_b = float(roc_auc_score(y_clip, pb))
                if (f1_b > best_f1 + 1e-6) or (abs(f1_b - best_f1) <= 1e-6 and auc_b > best_auc):
                    best_w = round(float(w), 2)
                    best_f1 = f1_b
                    best_auc = auc_b
                    best_acc = float(accuracy_score(y_clip, (pb >= 0.5).astype(int)))

            lgbm_f1s.append(f1_lgbm)
            cnn_f1s.append(f1_cnn)
            ens_f1s.append(best_f1)

            c_meta["cnn_weight"] = best_w
            c_meta["cnn_index"] = idx
            c_meta.setdefault("metrics", {})
            c_meta["metrics"]["val_lgbm_clip_f1"] = round(f1_lgbm, 4)
            c_meta["metrics"]["val_cnn_clip_f1"] = round(f1_cnn, 4)
            c_meta["metrics"]["val_clip_f1"] = round(best_f1, 4)
            c_meta["metrics"]["val_ensemble_acc"] = round(best_acc, 4)
            c_meta["metrics"]["val_ensemble_auc"] = round(best_auc, 4)

            mlflow.log_param(f"{slug}_cnn_weight", best_w)
            mlflow.log_metric(f"{slug}_ensemble_clip_f1", best_f1)
            mlflow.log_metric(f"{slug}_ensemble_clip_auc", best_auc)

            print(
                f"  [{cname:<14}] LGBM={f1_lgbm:.4f} | CNN={f1_cnn:.4f} -> "
                f"HYBRID={best_f1:.4f} (w_cnn={best_w:.1f}, gain={best_f1 - f1_lgbm:+.4f}, AUC={best_auc:.4f})"
            )

        mean_lgbm = float(np.mean(lgbm_f1s))
        mean_cnn = float(np.mean(cnn_f1s))
        mean_ens = float(np.mean(ens_f1s))

        mlflow.log_metric("lgbm_mean_val_clip_f1", mean_lgbm)
        mlflow.log_metric("cnn_mean_val_clip_f1", mean_cnn)
        mlflow.log_metric("mean_val_clip_f1", mean_ens)
        mlflow.log_metric("ensemble_gain_vs_lgbm", mean_ens - mean_lgbm)

        lgbm_meta["model_type"] = "hybrid_lgbm_1dcnn_onnx"
        lgbm_meta["model_version"] = version
        lgbm_meta["sequence_model"] = {
            "onnx_file": seq_meta["onnx_file"],
            "seq_len": seq_len,
            "norm_mean": seq_meta["norm_mean"],
            "norm_std": seq_meta["norm_std"],
            "latency_ms": round(cnn_lat_ms, 4),
        }
        lgbm_meta["summary_metrics"]["lgbm_mean_val_clip_f1"] = round(mean_lgbm, 4)
        lgbm_meta["summary_metrics"]["cnn_mean_val_clip_f1"] = round(mean_cnn, 4)
        lgbm_meta["summary_metrics"]["mean_val_clip_f1"] = round(mean_ens, 4)
        lgbm_meta["summary_metrics"]["ensemble_gain_vs_lgbm"] = round(mean_ens - mean_lgbm, 4)

        lgbm_meta_path.write_text(json.dumps(lgbm_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(lgbm_meta_path), artifact_path="hybrid_ensemble")

        print(
            f"\n=> [{ex.upper()}] Mean Val Clip F1: LightGBM={mean_lgbm:.4f} | "
            f"1D-CNN={mean_cnn:.4f} -> HYBRID={mean_ens:.4f} ({mean_ens - mean_lgbm:+.4f})"
        )


if __name__ == "__main__":
    main()
