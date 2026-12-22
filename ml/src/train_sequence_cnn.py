"""
Phase 4: PyTorch 1D-CNN 시계열 자세 분석 모델 학습 + MLflow 기록 + ONNX 내보내기.
- 단일 프레임 LightGBM Baseline에서 한계가 드러난 '푸시업 깊이/이완 각도'를 해결하기 위해
  (clip_id, view) 단위로 16프레임 연속 시퀀스 + 1차 차분(속도)을 입력으로 Multi-Label 1D-CNN을 학습합니다.
- 학습 완료 후 기존 LightGBM Baseline(pushup_multilabel_meta.json)과 공식 Val Clip F1을 정량 비교합니다.

사용 예시:
    python ml/src/train_sequence_cnn.py --config ml/configs/pushup.yaml --epochs 35
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


class TemporalPostureCNN(nn.Module):
    """
    Lightweight Multi-Label Temporal 1D-CNN.
    Input : (B, C, T=16) where C = 2 * num_features (normalized features + temporal delta)
    Output: (B, num_conditions) logits
    Uses both AvgPool + MaxPool over time so peak flexion/depth cues are preserved.
    """

    def __init__(self, in_channels: int, num_conditions: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_conditions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)  # (B, 128, T)
        avg_p = h.mean(dim=-1)
        max_p = h.max(dim=-1).values
        feat = torch.cat([avg_p, max_p], dim=-1)  # (B, 256)
        return self.head(feat)


def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    cond_cols: List[str],
    seq_len: int = 16,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Group frames by (clip_id, view) into fixed-length (N, 2*F, seq_len) tensors."""
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    clip_ids: List[str] = []

    for (clip_id, _view), grp in df.sort_values("frame_idx").groupby(["clip_id", "view"], sort=False):
        arr = grp[feature_cols].to_numpy(dtype=np.float32)  # (L, F)
        L, F = arr.shape
        if L < 4:
            continue
        if L != seq_len:
            idx = np.linspace(0, L - 1, seq_len).round().astype(int)
            arr = arr[idx]

        # Append temporal velocity (first difference across frames) -> captures motion depth & speed
        delta = np.diff(arr, axis=0, prepend=arr[:1])
        combined = np.concatenate([arr, delta], axis=1)  # (seq_len, 2*F)
        X_list.append(combined.T)  # (2*F, seq_len)
        y_list.append(grp[cond_cols].iloc[0].to_numpy(dtype=np.float32))
        clip_ids.append(str(clip_id))

    return np.stack(X_list, axis=0), np.stack(y_list, axis=0), clip_ids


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
    parser = argparse.ArgumentParser(description="Train PyTorch 1D-CNN temporal posture classifier.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/pushup.yaml"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seq-len", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    feature_cols: List[str] = cfg["features"]
    cond_specs = cfg["condition_specs"]
    cond_cols = [f"cond::{s['condition']}" for s in cond_specs]

    df = pd.read_parquet(cfg["dataset_path"])
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    X_train, y_train, _ = build_sequences(train_df, feature_cols, cond_cols, seq_len=args.seq_len)
    X_val, y_val, val_clips = build_sequences(val_df, feature_cols, cond_cols, seq_len=args.seq_len)

    # Channel-wise standardization using training split only (zero leakage)
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    X_train_n = ((X_train - mean) / std).astype(np.float32)
    X_val_n = ((X_val - mean) / std).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PyTorch 1D-CNN Temporal Training ({cfg['aihub_exercise_name']}) on {device} ===")
    print(f"Train seqs: {X_train_n.shape} | Val seqs: {X_val_n.shape}")

    model = TemporalPostureCNN(in_channels=X_train_n.shape[1], num_conditions=len(cond_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_clip_f1 = -1.0
    best_state = None
    best_val_probs = None

    X_val_t = torch.from_numpy(X_val_n).to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()

        # Evaluate clip-level Macro F1 across all 5 views of each validation clip
        clip_f1s = []
        for c_idx in range(len(cond_cols)):
            cdf = pd.DataFrame(
                {"clip_id": val_clips, "y": y_val[:, c_idx], "p": val_probs[:, c_idx]}
            ).groupby("clip_id", as_index=False).agg({"y": "first", "p": "mean"})
            clip_f1s.append(f1_score(cdf["y"], (cdf["p"] >= 0.5).astype(int), average="macro"))
        mean_cf1 = float(np.mean(clip_f1s))

        if mean_cf1 > best_clip_f1:
            best_clip_f1 = mean_cf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_probs.copy()

        if epoch in (1, 10, 20, 30, args.epochs):
            print(f"  Epoch {epoch:02d}/{args.epochs} | Train Loss={total_loss/len(X_train_n):.4f} | Val Clip F1={mean_cf1:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    # Load LightGBM baseline metrics for side-by-side comparison
    baseline_map: Dict[str, float] = {}
    baseline_meta_path = Path(cfg["output_meta_path"])
    if baseline_meta_path.exists():
        bmeta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
        for c in bmeta.get("conditions", []):
            baseline_map[c["condition"]] = float(c.get("metrics", {}).get("val_clip_f1", 0.0))

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{cfg['exercise']}_seq_1dcnn.onnx"
    meta_path = out_dir / f"{cfg['exercise']}_seq_1dcnn_meta.json"

    per_cond_results = []
    print("\n=== LightGBM (Single-Frame) vs PyTorch 1D-CNN (16-Frame Sequence) ===")
    with mlflow.start_run(run_name=f"aihub-{cfg['exercise']}-1dcnn-{model_version}"):
        mlflow.log_params(
            {
                "model_arch": "TemporalPostureCNN_1D",
                "seq_len": args.seq_len,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "device": str(device),
                "in_channels": int(X_train_n.shape[1]),
            }
        )

        for c_idx, spec in enumerate(cond_specs):
            cname = spec["condition"]
            slug = spec["slug"]
            cdf = pd.DataFrame(
                {"clip_id": val_clips, "y": y_val[:, c_idx], "p": best_val_probs[:, c_idx]}
            ).groupby("clip_id", as_index=False).agg({"y": "first", "p": "mean"})
            preds = (cdf["p"] >= 0.5).astype(int)
            cf1 = float(f1_score(cdf["y"], preds, average="macro"))
            cacc = float(accuracy_score(cdf["y"], preds))
            cauc = float(roc_auc_score(cdf["y"], cdf["p"]))

            lgbm_f1 = baseline_map.get(cname, 0.0)
            diff = cf1 - lgbm_f1
            sign = "+" if diff >= 0 else ""
            print(
                f"  [{cname:<14}] LightGBM={lgbm_f1:.4f} -> 1D-CNN={cf1:.4f} ({sign}{diff:.4f}) | "
                f"Acc={cacc:.4f} | AUC={cauc:.4f}"
            )
            mlflow.log_metric(f"{slug}_clip_f1", cf1)
            mlflow.log_metric(f"{slug}_clip_acc", cacc)
            mlflow.log_metric(f"{slug}_clip_auc", cauc)
            per_cond_results.append(
                {
                    "condition": cname,
                    "slug": slug,
                    "code": spec["code"],
                    "lgbm_clip_f1": round(lgbm_f1, 4),
                    "cnn_clip_f1": round(cf1, 4),
                    "delta_f1": round(diff, 4),
                    "cnn_clip_acc": round(cacc, 4),
                    "cnn_clip_auc": round(cauc, 4),
                }
            )

        lgbm_mean = float(np.mean(list(baseline_map.values()))) if baseline_map else 0.0
        mlflow.log_metric("mean_val_clip_f1", best_clip_f1)
        mlflow.log_metric("gain_vs_lgbm_clip_f1", best_clip_f1 - lgbm_mean)

        # Export PyTorch 1D-CNN to ONNX (CPU)
        model_cpu = model.to("cpu").eval()
        dummy = torch.randn(1, X_train_n.shape[1], args.seq_len, dtype=torch.float32)
        try:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(onnx_path),
                input_names=["sequence_input"],
                output_names=["condition_logits"],
                dynamic_axes={"sequence_input": {0: "batch"}, "condition_logits": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(onnx_path),
                input_names=["sequence_input"],
                output_names=["condition_logits"],
                dynamic_axes={"sequence_input": {0: "batch"}, "condition_logits": {0: "batch"}},
                opset_version=17,
            )

        seq_meta = {
            "exercise": cfg["exercise"],
            "aihub_exercise_name": cfg["aihub_exercise_name"],
            "model_type": "temporal_1dcnn_onnx",
            "model_version": model_version,
            "seq_len": args.seq_len,
            "features": feature_cols,
            "norm_mean": mean.squeeze().tolist(),
            "norm_std": std.squeeze().tolist(),
            "summary_metrics": {
                "lgbm_mean_val_clip_f1": round(lgbm_mean, 4),
                "cnn_mean_val_clip_f1": round(best_clip_f1, 4),
                "gain_vs_lgbm": round(best_clip_f1 - lgbm_mean, 4),
            },
            "conditions": per_cond_results,
            "onnx_file": onnx_path.name,
        }
        meta_path.write_text(json.dumps(seq_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx_1dcnn")
        mlflow.log_artifact(str(meta_path), artifact_path="onnx_1dcnn")

        print(
            f"\nOverall Mean Val Clip F1: LightGBM={lgbm_mean:.4f} -> 1D-CNN={best_clip_f1:.4f} "
            f"({best_clip_f1 - lgbm_mean:+.4f})"
        )
        print(f"Exported temporal ONNX model -> {onnx_path}")


if __name__ == "__main__":
    main()
