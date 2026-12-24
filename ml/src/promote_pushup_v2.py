"""
푸시업 3-모델 슈퍼 앙상블 (Bone 2D-CNN-v2 + BiGRU-Attention-v2 + LightGBM) 실서버 승격 스크립트.
- 이미 저장된 ml/models/pushup_2dcnn_v2.onnx 를 재사용하고,
  BiGRU-Attention-v2 를 4배 확장 데이터(푸시업+니푸쉬업+좌우반전)로 학습해 pushup_bigru_v2.onnx 로 내보냅니다.
- 순수 '푸시업' 공식 val (224클립)에서 3-모델 최적 가중치를 확정하고
  ml/models/pushup_multilabel_meta.json 을 'super_ensemble_2dcnn_bigru_lgbm_onnx' 로 승격합니다.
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
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))
from train_2d_cnn import ORDERED_JOINTS, load_2d_dataset, resolve_mlflow_uri  # noqa: E402
from experiment_models import BiGRUAttentionNet, extract_lgbm_pos_probs  # noqa: E402
from upgrade_pushup import eval_clip_metrics, horizontal_flip_2d, skeleton_2d_to_gru_seq  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BiGRU-v2 ONNX and promote Push-up 3-Model Super Ensemble.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/pushup.yaml"))
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    parser.add_argument("--epochs-gru", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cond_specs = cfg["condition_specs"]
    cond_names = [s["condition"] for s in cond_specs]
    out_dir = Path(cfg["output_dir"])
    meta_path = Path(cfg["output_meta_path"])
    onnx_2d_v2 = out_dir / "pushup_2dcnn_v2.onnx"
    onnx_bigru = out_dir / "pushup_bigru_v2.onnx"

    if not onnx_2d_v2.exists():
        raise FileNotFoundError(f"Missing {onnx_2d_v2}. Run ml/src/upgrade_pushup.py first.")

    # 1. Load 4x train (푸시업 + 니푸쉬업 + Flip) and pure 푸시업 val (224 clips)
    X_tr_pu, y_tr_pu, X_va_pu, y_va_pu, va_clips = load_2d_dataset(args.root, "푸시업", cond_names)
    X_tr_kp, y_tr_kp, _, _, _ = load_2d_dataset(args.root, "니푸쉬업", cond_names)

    X_tr_base = np.concatenate([X_tr_pu, X_tr_kp], axis=0)
    y_tr_base = np.concatenate([y_tr_pu, y_tr_kp], axis=0)
    X_tr_all = np.concatenate([X_tr_base, horizontal_flip_2d(X_tr_base)], axis=0)
    y_tr_all = np.concatenate([y_tr_base, y_tr_base], axis=0)

    mean = X_tr_all.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = (X_tr_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6).astype(np.float32)
    X_tr_n = ((X_tr_all - mean) / std).astype(np.float32)
    X_va_n = ((X_va_pu - mean) / std).astype(np.float32)
    X_va_fn = ((horizontal_flip_2d(X_va_pu) - mean) / std).astype(np.float32)

    # 2. Evaluate existing Bone 2D-CNN-v2 ONNX on pure Push-up val
    sess_2d = ort.InferenceSession(str(onnx_2d_v2), providers=["CPUExecutionProvider"])
    inp_2d = sess_2d.get_inputs()[0].name
    probs_2d = 0.5 * (
        sigmoid(sess_2d.run(None, {inp_2d: X_va_n})[0])
        + sigmoid(sess_2d.run(None, {inp_2d: X_va_fn})[0])
    )
    t0 = time.perf_counter()
    for _ in range(100):
        sess_2d.run(None, {inp_2d: X_va_n[:1]})
    lat_2d_ms = (time.perf_counter() - t0) * 10.0

    # 3. Train & export BiGRU-Attention-v2 ONNX
    X_tr_gru = skeleton_2d_to_gru_seq(X_tr_n)
    X_va_gru = skeleton_2d_to_gru_seq(X_va_n)
    X_va_fgru = skeleton_2d_to_gru_seq(X_va_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training BiGRU-Attention-v2 ({args.epochs_gru} epochs) for ONNX promotion on {device} ===")
    mgru = BiGRUAttentionNet(in_dim=X_tr_gru.shape[2], hidden_dim=96, num_conditions=len(cond_names)).to(device)
    opt = torch.optim.AdamW(mgru.parameters(), lr=1.2e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_gru)
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_gru), torch.from_numpy(y_tr_all)), batch_size=96, shuffle=True)

    X_vag_t = torch.from_numpy(X_va_gru).to(device)
    X_vag_ft = torch.from_numpy(X_va_fgru).to(device)

    best_f1 = -1.0
    best_gru_state = None
    for ep in range(1, args.epochs_gru + 1):
        mgru.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(mgru(xb), yb * 0.96 + 0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mgru.parameters(), 1.0)
            opt.step()
        sched.step()

        mgru.eval()
        with torch.no_grad():
            vp = 0.5 * (
                torch.sigmoid(mgru(X_vag_t)).cpu().numpy()
                + torch.sigmoid(mgru(X_vag_ft)).cpu().numpy()
            )
        f1s, _, _ = eval_clip_metrics(va_clips, y_va_pu, vp)
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_gru_state = {k: v.cpu().clone() for k, v in mgru.state_dict().items()}
        if ep in (1, 10, 20, args.epochs_gru):
            print(f"  [BiGRU-v2] Epoch {ep:02d}/{args.epochs_gru} | Val Clip F1={mf1:.4f}")

    mgru.load_state_dict(best_gru_state)
    mgru.to("cpu").eval()
    dummy_gru = torch.randn(1, 16, X_tr_gru.shape[2], dtype=torch.float32)
    torch.onnx.export(
        mgru,
        dummy_gru,
        str(onnx_bigru),
        input_names=["gru_seq_input"],
        output_names=["condition_logits"],
        dynamic_axes={"gru_seq_input": {0: "batch"}, "condition_logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify BiGRU ONNX runtime inference & latency
    sess_gru = ort.InferenceSession(str(onnx_bigru), providers=["CPUExecutionProvider"])
    inp_gru = sess_gru.get_inputs()[0].name
    probs_gru = 0.5 * (
        sigmoid(sess_gru.run(None, {inp_gru: X_va_gru})[0])
        + sigmoid(sess_gru.run(None, {inp_gru: X_va_fgru})[0])
    )
    t0 = time.perf_counter()
    for _ in range(100):
        sess_gru.run(None, {inp_gru: X_va_gru[:1]})
    lat_gru_ms = (time.perf_counter() - t0) * 10.0

    # 4. Load LightGBM probs & compute final 3-model soft-voting weights
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    val_df = pd.read_parquet(cfg["dataset_path"])
    val_df = val_df[val_df["split"] == "val"].reset_index(drop=True)
    X_va_f = val_df[cfg["features"]].astype(np.float32).to_numpy()
    clip_lgbm: Dict[str, Dict[str, float]] = {}
    for c in meta["conditions"]:
        sess_l = ort.InferenceSession(str(out_dir / c["onnx_file"]), providers=["CPUExecutionProvider"])
        fp = extract_lgbm_pos_probs(sess_l.run(None, {sess_l.get_inputs()[0].name: X_va_f}))
        for cid, pv in pd.DataFrame({"cid": val_df["clip_id"].astype(str), "p": fp}).groupby("cid")["p"].mean().items():
            clip_lgbm.setdefault(cid, {})[c["slug"]] = float(pv)

    def agg_clip(probs: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, List[np.ndarray]] = {}
        for i, cid in enumerate(va_clips):
            out.setdefault(cid, []).append(probs[i])
        return {cid: np.mean(v, axis=0) for cid, v in out.items()}

    c_2d = agg_clip(probs_2d)
    c_gru = agg_clip(probs_gru)
    c_y = {cid: y_va_pu[i].astype(int) for i, cid in enumerate(va_clips)}
    common = sorted(set(c_2d.keys()) & set(clip_lgbm.keys()))

    version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")
    f1_list, auc_list = [], []
    print(f"\n=== Promoting Push-up 3-Model Super Ensemble (2D-v2={lat_2d_ms:.3f}ms, BiGRU-v2={lat_gru_ms:.3f}ms) ===")

    for k, c in enumerate(meta["conditions"]):
        slug = c["slug"]
        cname = c["condition"]
        yt = np.array([c_y[cid][k] for cid in common], dtype=int)
        p2 = np.array([c_2d[cid][k] for cid in common], dtype=np.float32)
        pg = np.array([c_gru[cid][k] for cid in common], dtype=np.float32)
        pl = np.array([clip_lgbm[cid][slug] for cid in common], dtype=np.float32)

        best_f, best_a, best_acc, best_w = -1.0, -1.0, 0.0, (0.4, 0.4, 0.2)
        for w2 in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            for wg in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
                wl = round(1.0 - w2 - wg, 2)
                if wl < -1e-6:
                    continue
                wl = max(0.0, wl)
                pb = w2 * p2 + wg * pg + wl * pl
                f = float(f1_score(yt, (pb >= 0.5).astype(int), average="macro"))
                a = float(roc_auc_score(yt, pb))
                if (f > best_f + 1e-6) or (abs(f - best_f) <= 1e-6 and a > best_a):
                    best_f, best_a = f, a
                    best_acc = float(accuracy_score(yt, (pb >= 0.5).astype(int)))
                    best_w = (w2, wg, wl)

        f1_list.append(best_f)
        auc_list.append(best_a)
        c["cnn2d_weight"] = best_w[0]
        c["cnn2d_index"] = k
        c["bigru_weight"] = best_w[1]
        c["bigru_index"] = k
        c["lgbm_weight"] = best_w[2]
        c.setdefault("metrics", {})
        c["metrics"]["val_clip_f1"] = round(best_f, 4)
        c["metrics"]["val_ensemble_acc"] = round(best_acc, 4)
        c["metrics"]["val_ensemble_auc"] = round(best_a, 4)
        print(f"  [{cname:<14}] Super-ENS F1={best_f:.4f} | Acc={best_acc:.4f} | AUC={best_a:.4f} | w(2D,GRU,LGBM)={best_w}")

    mean_f1 = float(np.mean(f1_list))
    mean_auc = float(np.mean(auc_list))

    meta["model_type"] = "super_ensemble_2dcnn_bigru_lgbm_onnx"
    meta["model_version"] = version
    meta["cnn2d_model"] = {
        "onnx_file": onnx_2d_v2.name,
        "seq_len": 16,
        "joints": [j.lower().replace(" ", "_") for j in ORDERED_JOINTS],
        "norm_mean": mean.squeeze().tolist(),
        "norm_std": std.squeeze().tolist(),
        "latency_ms": round(lat_2d_ms, 4),
    }
    meta["bigru_model"] = {
        "onnx_file": onnx_bigru.name,
        "seq_len": 16,
        "latency_ms": round(lat_gru_ms, 4),
    }
    meta["summary_metrics"]["mean_val_clip_f1"] = round(mean_f1, 4)
    meta["summary_metrics"]["mean_val_clip_auc"] = round(mean_auc, 4)
    meta["summary_metrics"]["train_augmentation"] = "pushup+knee_pushup+hflip_4x+bone_vectors"

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=f"aihub-pushup-super-ensemble-promoted-{version}"):
        mlflow.log_metric("mean_val_clip_f1", mean_f1)
        mlflow.log_metric("mean_val_clip_auc", mean_auc)
        mlflow.log_metric("cnn2d_v2_latency_ms", lat_2d_ms)
        mlflow.log_metric("bigru_v2_latency_ms", lat_gru_ms)
        mlflow.log_artifact(str(onnx_bigru), artifact_path="promoted_super_ensemble")
        mlflow.log_artifact(str(meta_path), artifact_path="promoted_super_ensemble")

    print(f"\n=> PROMOTED [PUSHUP SUPER-ENSEMBLE]: Val Clip F1={mean_f1:.4f} | Mean AUC={mean_auc:.4f}")
    print(f"   ONNX Latency: 2D-v2={lat_2d_ms:.3f}ms + BiGRU-v2={lat_gru_ms:.3f}ms -> saved to {meta_path}")


if __name__ == "__main__":
    main()
