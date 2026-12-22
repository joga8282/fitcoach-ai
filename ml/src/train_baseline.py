"""
실제 AI-Hub(#231) 바벨 스쿼트 Multi-Label(4개 세부 조건) LightGBM 학습 + MLflow 기록 + ONNX 내보내기.
- 공식 train/val 분할을 그대로 사용하여 데이터 누수(clip leakage) 없이 검증합니다.
- 프레임 단위 + 클립 단위(다수결/평균 확률) 정확도와 Macro F1을 함께 기록합니다.

사용 예시:
    python ml/src/train_baseline.py --config ml/configs/squat.yaml
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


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
            print(f"[MLflow] Remote {tracking_uri} unreachable; falling back to local SQLite: {local_uri}")
            return local_uri
    return tracking_uri or local_uri


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-label LightGBM models on real AI-Hub #231 data.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/squat.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    feature_cols: List[str] = cfg["features"]
    df = pd.read_parquet(cfg["dataset_path"])

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise SystemExit(f"Both train and val splits are required (got train={len(train_df)}, val={len(val_df)}).")

    X_train = train_df[feature_cols].astype(np.float32)
    X_val = val_df[feature_cols].astype(np.float32)

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    condition_models_meta: List[Dict] = []
    frame_f1s: List[float] = []
    clip_f1s: List[float] = []

    with mlflow.start_run(run_name=f"aihub-{cfg['exercise']}-multilabel-{model_version}"):
        params = cfg["lightgbm"]
        mlflow.log_params(params)
        mlflow.log_param("exercise", cfg["exercise"])
        mlflow.log_param("aihub_exercise_name", cfg["aihub_exercise_name"])
        mlflow.log_param("train_frames", len(train_df))
        mlflow.log_param("val_frames", len(val_df))
        mlflow.log_param("train_clips", int(train_df["clip_id"].nunique()))
        mlflow.log_param("val_clips", int(val_df["clip_id"].nunique()))
        mlflow.log_param("num_features", len(feature_cols))

        print(f"=== Training AI-Hub '{cfg['aihub_exercise_name']}' Multi-Label LightGBM ===")
        print(f"Train: {len(train_df)} frames ({train_df['clip_id'].nunique()} clips) | Val: {len(val_df)} frames ({val_df['clip_id'].nunique()} clips)")
        print()

        for spec in cfg["condition_specs"]:
            cname = spec["condition"]
            slug = spec["slug"]
            col = f"cond::{cname}"
            if col not in df.columns:
                raise KeyError(f"Expected condition column '{col}' not found in dataset.")

            y_train = train_df[col].astype(int)
            y_val = val_df[col].astype(int)

            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_train, y_train)

            val_probs = clf.predict_proba(X_val)[:, 1]
            val_preds = (val_probs >= 0.5).astype(int)

            frame_acc = float(accuracy_score(y_val, val_preds))
            frame_f1 = float(f1_score(y_val, val_preds, average="macro"))
            frame_auc = float(roc_auc_score(y_val, val_probs))

            # Clip-level aggregation (averages predictions across active frames & views of each clip)
            clip_eval = pd.DataFrame(
                {"clip_id": val_df["clip_id"], "y_true": y_val.to_numpy(), "prob": val_probs}
            ).groupby("clip_id", as_index=False).agg({"y_true": "first", "prob": "mean"})
            clip_preds = (clip_eval["prob"] >= 0.5).astype(int)
            clip_acc = float(accuracy_score(clip_eval["y_true"], clip_preds))
            clip_f1 = float(f1_score(clip_eval["y_true"], clip_preds, average="macro"))

            frame_f1s.append(frame_f1)
            clip_f1s.append(clip_f1)

            mlflow.log_metric(f"{slug}_frame_acc", frame_acc)
            mlflow.log_metric(f"{slug}_frame_f1", frame_f1)
            mlflow.log_metric(f"{slug}_frame_auc", frame_auc)
            mlflow.log_metric(f"{slug}_clip_acc", clip_acc)
            mlflow.log_metric(f"{slug}_clip_f1", clip_f1)

            # Export ONNX model for this condition
            initial_type = [("float_input", FloatTensorType([None, len(feature_cols)]))]
            onnx_model = convert_lightgbm(clf, initial_types=initial_type)
            onnx_filename = f"{cfg['exercise']}_{slug}.onnx"
            onnx_path = out_dir / onnx_filename
            onnx_path.write_bytes(onnx_model.SerializeToString())

            # Quick ONNX runtime latency check
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            sample_x = X_val.iloc[:1].to_numpy(dtype=np.float32)
            t0 = time.perf_counter()
            for _ in range(100):
                sess.run(None, {inp_name: sample_x})
            lat_ms = (time.perf_counter() - t0) * 10.0  # per-inference ms

            # Top 3 most important features for explainability
            importances = sorted(
                zip(feature_cols, clf.feature_importances_.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )[:3]

            print(
                f"  [{cname:<14}] Frame F1={frame_f1:.4f} (AUC={frame_auc:.4f}) | "
                f"Clip F1={clip_f1:.4f} (Acc={clip_acc:.4f}) | ONNX={lat_ms:.3f}ms | "
                f"TopFeats={[f[0] for f in importances]}"
            )

            mlflow.log_artifact(str(onnx_path), artifact_path="onnx_models")

            condition_models_meta.append(
                {
                    "condition": cname,
                    "slug": slug,
                    "code": spec["code"],
                    "severity": spec["severity"],
                    "message": spec["message"],
                    "onnx_file": onnx_filename,
                    "threshold": 0.5,
                    "metrics": {
                        "val_frame_acc": round(frame_acc, 4),
                        "val_frame_f1": round(frame_f1, 4),
                        "val_frame_auc": round(frame_auc, 4),
                        "val_clip_acc": round(clip_acc, 4),
                        "val_clip_f1": round(clip_f1, 4),
                        "latency_ms": round(lat_ms, 4),
                    },
                    "top_features": [f[0] for f in importances],
                }
            )

        mean_frame_f1 = float(np.mean(frame_f1s))
        mean_clip_f1 = float(np.mean(clip_f1s))
        mlflow.log_metric("mean_val_frame_f1", mean_frame_f1)
        mlflow.log_metric("mean_val_clip_f1", mean_clip_f1)

        meta = {
            "dataset": "AI-Hub #231 (피트니스 자세 이미지)",
            "exercise": cfg["exercise"],
            "aihub_exercise_name": cfg["aihub_exercise_name"],
            "model_type": "multilabel_lightgbm_onnx",
            "model_version": model_version,
            "features": feature_cols,
            "summary_metrics": {
                "mean_val_frame_f1": round(mean_frame_f1, 4),
                "mean_val_clip_f1": round(mean_clip_f1, 4),
                "train_frames": len(train_df),
                "val_frames": len(val_df),
                "train_clips": int(train_df["clip_id"].nunique()),
                "val_clips": int(val_df["clip_id"].nunique()),
            },
            "conditions": condition_models_meta,
        }
        out_meta = Path(cfg["output_meta_path"])
        out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(out_meta), artifact_path="onnx_models")

        print(f"\nMean Val Frame F1: {mean_frame_f1:.4f} | Mean Val Clip F1: {mean_clip_f1:.4f}")
        print(f"Saved multi-label ONNX manifest -> {out_meta}")


if __name__ == "__main__":
    main()
