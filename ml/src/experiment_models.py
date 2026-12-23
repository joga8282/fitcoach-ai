"""
다중 AI 모델 & 피처 조건 비교 실험 스크립트 (MLflow 자동 기록).
비교 대상 (동일한 AI-Hub 공식 train / val 분할, 데이터 누수 0%):
  1. LightGBM (기존 단일 프레임 ONNX Baseline)
  2. XGBoost (단일 프레임 정규화 튜닝)
  3. XGBoost + 16프레임 시계열 통계 피처 (min / max / mean / std / range)
  4. PyTorch 1D-CNN (기존 16프레임 시퀀스 ONNX)
  5. PyTorch BiGRU + Temporal Attention (위치 + 속도 + 가속도 3배 채널)
  6. Super-Ensemble (위 모델 확률 Soft-Voting 비교)

사용 예시:
    python ml/src/experiment_models.py --config ml/configs/pushup.yaml --epochs 40
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def extract_lgbm_pos_probs(outputs: list) -> np.ndarray:
    if len(outputs) > 1 and isinstance(outputs[1], list):
        return np.array([float(d.get(1, 0.5)) for d in outputs[1]], dtype=np.float32)
    return (np.asarray(outputs[0]) == 1).astype(np.float32)


class BiGRUAttentionNet(nn.Module):
    """
    Bidirectional GRU + Per-Condition Attention Pooling over 16-frame trajectories.
    Input : (B, T=16, C=3*F) [position, velocity(1st diff), acceleration(2nd diff)]
    Output: (B, num_conditions) logits
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_conditions: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        feat_dim = hidden_dim * 2
        # Separate attention weights per condition so each condition attends to its key frames (e.g. bottom)
        self.attn_scores = nn.Linear(feat_dim, num_conditions)
        self.classifiers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(feat_dim * 2, 64),
                    nn.GELU(),
                    nn.Dropout(0.25),
                    nn.Linear(64, 1),
                )
                for _ in range(num_conditions)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        seq_out, _ = self.gru(h)  # (B, T, 2H)
        attn_w = torch.softmax(self.attn_scores(seq_out), dim=1)  # (B, T, K)
        max_pool = seq_out.max(dim=1).values  # (B, 2H)

        logits = []
        for k, head in enumerate(self.classifiers):
            wk = attn_w[:, :, k].unsqueeze(-1)  # (B, T, 1)
            ctx = (seq_out * wk).sum(dim=1)  # (B, 2H)
            logits.append(head(torch.cat([ctx, max_pool], dim=-1)))
        return torch.cat(logits, dim=-1)  # (B, K)


def build_sequence_bundle(
    df: pd.DataFrame,
    feature_cols: List[str],
    cond_cols: List[str],
    seq_len: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[np.ndarray]]:
    """
    Returns:
      X_seq_3ch : (N, T, 3*F) -> pos + vel + acc for BiGRU-Attention
      X_stats   : (N, 5*F)    -> mean, std, min, max, range(max-min) for XGBoost-SeqStats
      Y         : (N, K)
      clip_ids  : length N
      row_idxs  : list of original DataFrame indices per sequence
    """
    seq_list, stat_list, y_list, clip_ids, row_idxs = [], [], [], [], []
    df_reset = df.reset_index(drop=True)

    for (clip_id, _view), grp in df_reset.sort_values("frame_idx").groupby(["clip_id", "view"], sort=False):
        arr = grp[feature_cols].to_numpy(dtype=np.float32)  # (L, F)
        if len(arr) < 4:
            continue
        if len(arr) != seq_len:
            idx = np.linspace(0, len(arr) - 1, seq_len).round().astype(int)
            arr_s = arr[idx]
        else:
            arr_s = arr

        vel = np.diff(arr_s, axis=0, prepend=arr_s[:1])
        acc = np.diff(vel, axis=0, prepend=vel[:1])
        seq_3ch = np.concatenate([arr_s, vel, acc], axis=1)  # (T, 3*F)

        f_mean = arr.mean(axis=0)
        f_std = arr.std(axis=0)
        f_min = arr.min(axis=0)
        f_max = arr.max(axis=0)
        f_range = f_max - f_min
        stats_vec = np.concatenate([f_mean, f_std, f_min, f_max, f_range], axis=0)

        seq_list.append(seq_3ch)
        stat_list.append(stats_vec)
        y_list.append(grp[cond_cols].iloc[0].to_numpy(dtype=np.float32))
        clip_ids.append(str(clip_id))
        row_idxs.append(grp.index.to_numpy())

    return (
        np.stack(seq_list, axis=0),
        np.stack(stat_list, axis=0),
        np.stack(y_list, axis=0),
        clip_ids,
        row_idxs,
    )


def eval_clip_f1(clip_ids: List[str], y_true: np.ndarray, probs: np.ndarray) -> Tuple[List[float], List[float]]:
    f1s, aucs = [], []
    for k in range(y_true.shape[1]):
        cdf = (
            pd.DataFrame({"clip_id": clip_ids, "y": y_true[:, k], "p": probs[:, k]})
            .groupby("clip_id", as_index=False)
            .agg({"y": "first", "p": "mean"})
        )
        f1s.append(float(f1_score(cdf["y"], (cdf["p"] >= 0.5).astype(int), average="macro")))
        aucs.append(float(roc_auc_score(cdf["y"], cdf["p"])))
    return f1s, aucs


def resolve_mlflow_uri() -> str:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    local_db = Path("ml/mlflow.db").resolve().as_posix()
    return tracking_uri if tracking_uri.startswith("sqlite") else f"sqlite:///{local_db}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model architecture & feature benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ex = cfg["exercise"]
    feature_cols: List[str] = cfg["features"]
    cond_specs = cfg["condition_specs"]
    cond_cols = [f"cond::{s['condition']}" for s in cond_specs]
    out_dir = Path(cfg["output_dir"])

    df = pd.read_parquet(cfg["dataset_path"])
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    X_tr_seq, X_tr_stats, y_tr, _, _ = build_sequence_bundle(train_df, feature_cols, cond_cols)
    X_va_seq, X_va_stats, y_va, va_clips, va_row_idxs = build_sequence_bundle(val_df, feature_cols, cond_cols)

    print(f"\n================ BENCHMARK: {cfg['aihub_exercise_name']} ({ex}) ================")
    print(f"Train seqs={len(X_tr_seq)} | Val seqs={len(X_va_seq)} ({len(set(va_clips))} unique val clips)")

    model_probs: Dict[str, np.ndarray] = {}

    # 1) Load existing LightGBM ONNX probs
    lgbm_meta = json.loads(Path(cfg["output_meta_path"]).read_text(encoding="utf-8"))
    X_va_frames = val_df[feature_cols].astype(np.float32).to_numpy()
    lgbm_seq_p = np.zeros_like(y_va, dtype=np.float32)
    for k, c_meta in enumerate(lgbm_meta["conditions"]):
        sess = ort.InferenceSession(str(out_dir / c_meta["onnx_file"]), providers=["CPUExecutionProvider"])
        fp = extract_lgbm_pos_probs(sess.run(None, {sess.get_inputs()[0].name: X_va_frames}))
        for i, ridx in enumerate(va_row_idxs):
            lgbm_seq_p[i, k] = float(fp[ridx].mean())
    model_probs["1_LightGBM_Frame"] = lgbm_seq_p

    # 2) Load existing 1D-CNN ONNX probs
    seq_meta = json.loads((out_dir / f"{ex}_seq_1dcnn_meta.json").read_text(encoding="utf-8"))
    cnn_mean = np.array(seq_meta["norm_mean"], dtype=np.float32).reshape(1, -1, 1)
    cnn_std = np.array(seq_meta["norm_std"], dtype=np.float32).reshape(1, -1, 1)
    # First 2*F channels (pos + vel) transposed to (N, 2*F, T)
    n_f = len(feature_cols)
    X_va_2ch = np.transpose(X_va_seq[:, :, : 2 * n_f], (0, 2, 1))
    X_va_2ch_n = ((X_va_2ch - cnn_mean) / cnn_std).astype(np.float32)
    cnn_sess = ort.InferenceSession(str(out_dir / seq_meta["onnx_file"]), providers=["CPUExecutionProvider"])
    cnn_p = sigmoid(cnn_sess.run(None, {cnn_sess.get_inputs()[0].name: X_va_2ch_n})[0])
    model_probs["2_PyTorch_1DCNN"] = cnn_p.astype(np.float32)

    # 3) Train XGBoost (Frame-level)
    X_tr_frames = train_df[feature_cols].astype(np.float32).to_numpy()
    xgb_frame_p = np.zeros_like(y_va, dtype=np.float32)
    for k, col in enumerate(cond_cols):
        y_tr_f = train_df[col].astype(int).to_numpy()
        pos_w = float((y_tr_f == 0).sum() / max((y_tr_f == 1).sum(), 1))
        clf = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.5,
            scale_pos_weight=pos_w,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr_frames, y_tr_f)
        fp = clf.predict_proba(X_va_frames)[:, 1]
        for i, ridx in enumerate(va_row_idxs):
            xgb_frame_p[i, k] = float(fp[ridx].mean())
    model_probs["3_XGBoost_Frame"] = xgb_frame_p

    # 4) Train XGBoost (16-Frame Temporal Stats: mean/std/min/max/range -> 5*F features!)
    xgb_stats_p = np.zeros_like(y_va, dtype=np.float32)
    for k in range(len(cond_cols)):
        y_tr_s = y_tr[:, k].astype(int)
        pos_w = float((y_tr_s == 0).sum() / max((y_tr_s == 1).sum(), 1))
        clf = xgb.XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=pos_w,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr_stats, y_tr_s)
        xgb_stats_p[:, k] = clf.predict_proba(X_va_stats)[:, 1].astype(np.float32)
    model_probs["4_XGBoost_SeqStats"] = xgb_stats_p

    # 5) Train PyTorch BiGRU + Per-Condition Attention (pos + vel + acc = 3*F channels)
    mu = X_tr_seq.mean(axis=(0, 1), keepdims=True)
    sd = X_tr_seq.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_g = ((X_tr_seq - mu) / sd).astype(np.float32)
    X_va_g = ((X_va_seq - mu) / sd).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = BiGRUAttentionNet(in_dim=X_tr_g.shape[2], hidden_dim=96, num_conditions=len(cond_cols)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_g), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    X_va_t = torch.from_numpy(X_va_g).to(device)

    best_f1 = -1.0
    best_gru_p = None
    for ep in range(1, args.epochs + 1):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            # Light label smoothing (0.03) prevents overconfidence across unseen val subjects
            yb_smooth = yb * 0.94 + 0.03
            loss = loss_fn(net(xb), yb_smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            vp = torch.sigmoid(net(X_va_t)).cpu().numpy()
        f1s, _ = eval_clip_f1(va_clips, y_va, vp)
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_gru_p = vp.copy()
    model_probs["5_PyTorch_BiGRU_Attn"] = best_gru_p.astype(np.float32)

    # 6) Super-Ensemble: simple equal/weighted blend of the 4 diverse families
    super_p = (
        0.20 * model_probs["1_LightGBM_Frame"]
        + 0.30 * model_probs["4_XGBoost_SeqStats"]
        + 0.25 * model_probs["2_PyTorch_1DCNN"]
        + 0.25 * model_probs["5_PyTorch_BiGRU_Attn"]
    )
    model_probs["6_SuperEnsemble_4Model"] = super_p

    # Print comparison summary & log to MLflow
    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    ts = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    print(f"\n{'Model':<24} | {'Mean Clip F1':>12} | {'Mean AUC':>8} | Per-Condition Clip F1")
    print("-" * 105)
    summary_rows = []
    for mname, probs in model_probs.items():
        f1s, aucs = eval_clip_f1(va_clips, y_va, probs)
        mf1, mauc = float(np.mean(f1s)), float(np.mean(aucs))
        detail = "  ".join(f"{cond_specs[i]['slug']}={f1s[i]:.3f}" for i in range(len(cond_specs)))
        print(f"{mname:<24} | {mf1:12.4f} | {mauc:8.4f} | {detail}")
        summary_rows.append({"model": mname, "mean_clip_f1": round(mf1, 4), "mean_auc": round(mauc, 4), "per_condition_f1": {cond_specs[i]["condition"]: round(f1s[i], 4) for i in range(len(cond_specs))}})

        if mname.startswith(("3_", "4_", "5_", "6_")):
            with mlflow.start_run(run_name=f"exp-{ex}-{mname}-{ts}"):
                mlflow.log_param("experiment_model", mname)
                mlflow.log_metric("mean_val_clip_f1", mf1)
                mlflow.log_metric("mean_val_clip_auc", mauc)
                for i, spec in enumerate(cond_specs):
                    mlflow.log_metric(f"{spec['slug']}_clip_f1", f1s[i])

    out_report = Path(f"ml/reports/{ex}_model_benchmark.json")
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps({"exercise": ex, "results": summary_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_report}")


if __name__ == "__main__":
    main()
