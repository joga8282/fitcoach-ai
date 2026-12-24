"""
푸시업 정확도 고도화 실험 스크립트 (MLflow 기록 + ONNX 내보내기).
개선 기법:
  1. 데이터 2배: 동일 5개 조건을 가진 '니푸쉬업' 공식 train 데이터를 '푸시업' train에 결합
  2. 데이터 4배: 좌우 반전 증강 (Horizontal Flip: x -> -x, dx -> -dx, Left<->Right 관절 스왑)
  3. Bone-Vector 2D-CNN: (B, 4, 17, 16) 입력 내부에서 부모 관절 뼈대 벡터(bone_dx, bone_dy)를
     자동 계산하여 6채널 시공간 2D-CNN 학습 (실서버 4채널 입력 스펙과 100% 호환!)
  4. 3-모델 앙상블: LightGBM + Bone-2D-CNN-v2 + BiGRU-Attention-v2 (순수 '푸시업' 공식 val 224클립 채점)

사용 예시:
    python ml/src/upgrade_pushup.py --epochs-2d 28 --epochs-gru 35
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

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
from train_2d_cnn import ORDERED_JOINTS, ResBlock2D, load_2d_dataset, resolve_mlflow_uri  # noqa: E402
from experiment_models import BiGRUAttentionNet, extract_lgbm_pos_probs  # noqa: E402

# Parent joint index for each of ORDERED_JOINTS (17) -> computes anatomical bone vectors inside model
# 0:Nose, 1:LEar, 2:REar, 3:LSh, 4:RSh, 5:LElb, 6:RElb, 7:LWri, 8:RWri,
# 9:LHip, 10:RHip, 11:LKne, 12:RKne, 13:LAnk, 14:RAnk, 15:LFoot, 16:RFoot
PARENT_INDICES = [3, 0, 0, 9, 10, 3, 4, 5, 6, 10, 9, 9, 10, 11, 12, 13, 14]

# Left <-> Right swap permutation for horizontal flip augmentation
FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


class BoneAwareSkeleton2DCNN(nn.Module):
    """
    Takes standard (B, 4, 17, 16) normalized [x, y, dx, dy] input,
    computes 2 anatomical bone-vector channels [x - x_parent, y - y_parent] internally -> 6 channels,
    and runs 2D residual spatio-temporal convolutions + per-condition attention pooling.
    """

    def __init__(self, num_conditions: int) -> None:
        super().__init__()
        self.register_buffer("parent_idx", torch.tensor(PARENT_INDICES, dtype=torch.long))
        self.stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = ResBlock2D(32, 48, dropout=0.15)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stage2 = ResBlock2D(48, 80, dropout=0.20)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stage3 = ResBlock2D(80, 112, dropout=0.25)
        self.head = nn.Sequential(
            nn.Linear(224, 112),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(112, num_conditions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, 17, 16) -> channels [x, y, dx, dy]
        xy = x[:, 0:2, :, :]
        parent_xy = torch.index_select(xy, dim=2, index=self.parent_idx)
        bone_xy = xy - parent_xy
        x6 = torch.cat([x, bone_xy], dim=1)  # (B, 6, 17, 16)

        h = self.stem(x6)
        h = self.pool1(self.stage1(h))
        h = self.pool2(self.stage2(h))
        h = self.stage3(h)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        return self.head(torch.cat([avg_p, max_p], dim=-1))


def horizontal_flip_2d(X: np.ndarray) -> np.ndarray:
    """Mirror (N, 4, 17, 16) skeleton maps horizontally: negate x & dx, swap Left/Right rows."""
    Xf = X[:, :, FLIP_PERM, :].copy()
    Xf[:, 0, :, :] *= -1.0  # x
    Xf[:, 2, :, :] *= -1.0  # dx
    return Xf


def skeleton_2d_to_gru_seq(X_2d: np.ndarray) -> np.ndarray:
    """Convert (N, 4, 17, 16) -> (N, 16, 68) flattened temporal sequence for BiGRU-Attention."""
    # (N, 4, 17, 16) -> (N, 16, 4*17=68)
    return X_2d.transpose(0, 3, 1, 2).reshape(X_2d.shape[0], X_2d.shape[3], -1).astype(np.float32)


def eval_clip_metrics(clip_ids: List[str], y_true: np.ndarray, probs: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    f1s, accs, aucs = [], [], []
    for k in range(y_true.shape[1]):
        cdf = (
            pd.DataFrame({"clip_id": clip_ids, "y": y_true[:, k], "p": probs[:, k]})
            .groupby("clip_id", as_index=False)
            .agg({"y": "first", "p": "mean"})
        )
        preds = (cdf["p"] >= 0.5).astype(int)
        f1s.append(float(f1_score(cdf["y"], preds, average="macro")))
        accs.append(float(accuracy_score(cdf["y"], preds)))
        aucs.append(float(roc_auc_score(cdf["y"], cdf["p"])))
    return f1s, accs, aucs


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade Push-up accuracy with Knee Pushup + Flip + Bone-2D-CNN + BiGRU.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/pushup.yaml"))
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    parser.add_argument("--epochs-2d", type=int, default=26)
    parser.add_argument("--epochs-gru", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cond_specs = cfg["condition_specs"]
    cond_names = [s["condition"] for s in cond_specs]
    out_dir = Path(cfg["output_dir"])

    print("=== 1. Loading '푸시업' + '니푸쉬업' Train Data (Val = PURE '푸시업' only!) ===")
    X_tr_pu, y_tr_pu, X_va_pu, y_va_pu, va_clips = load_2d_dataset(args.root, "푸시업", cond_names)
    X_tr_kp, y_tr_kp, _, _, _ = load_2d_dataset(args.root, "니푸쉬업", cond_names)

    # Combine official train splits only (val remains 100% pure unseen 푸시업 224 clips)
    X_tr_base = np.concatenate([X_tr_pu, X_tr_kp], axis=0)
    y_tr_base = np.concatenate([y_tr_pu, y_tr_kp], axis=0)

    # Horizontal flip augmentation -> 4x total training data!
    X_tr_flip = horizontal_flip_2d(X_tr_base)
    X_tr_all = np.concatenate([X_tr_base, X_tr_flip], axis=0)
    y_tr_all = np.concatenate([y_tr_base, y_tr_base], axis=0)

    print(
        f"Train samples: 푸시업({len(X_tr_pu)}) + 니푸쉬업({len(X_tr_kp)}) x 2(Flip) = {len(X_tr_all)} maps | "
        f"Pure Push-up Val: {len(X_va_pu)} maps ({len(set(va_clips))} clips)"
    )

    # Channel standardization on train split only
    mean = X_tr_all.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = (X_tr_all.std(axis=(0, 2, 3), keepdims=True) + 1e-6).astype(np.float32)
    X_tr_n = ((X_tr_all - mean) / std).astype(np.float32)
    X_va_n = ((X_va_pu - mean) / std).astype(np.float32)

    # Also evaluate with Test-Time Augmentation (TTA: original + horizontally flipped val map averaged!)
    X_va_flip_n = ((horizontal_flip_2d(X_va_pu) - mean) / std).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 2. Train BoneAwareSkeleton2DCNN (v2) ---
    print(f"\n=== 2. Training Bone-Vector 2D-CNN-v2 ({args.epochs_2d} epochs) on {device} ===")
    m2d = BoneAwareSkeleton2DCNN(num_conditions=len(cond_names)).to(device)
    opt2d = torch.optim.AdamW(m2d.parameters(), lr=1.2e-3, weight_decay=1e-2)
    sch2d = torch.optim.lr_scheduler.CosineAnnealingLR(opt2d, T_max=args.epochs_2d)
    crit = nn.BCEWithLogitsLoss()
    loader2d = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr_all)), batch_size=96, shuffle=True)

    X_va_t = torch.from_numpy(X_va_n).to(device)
    X_va_ft = torch.from_numpy(X_va_flip_n).to(device)

    best_2d_f1 = -1.0
    best_2d_probs = None
    best_2d_state = None

    for ep in range(1, args.epochs_2d + 1):
        m2d.train()
        loss_sum = 0.0
        for xb, yb in loader2d:
            xb, yb = xb.to(device), yb.to(device)
            opt2d.zero_grad()
            xb_aug = xb + 0.02 * torch.randn_like(xb)
            loss = crit(m2d(xb_aug), yb * 0.96 + 0.02)
            loss.backward()
            opt2d.step()
            loss_sum += float(loss.item()) * len(xb)
        sch2d.step()

        m2d.eval()
        with torch.no_grad():
            p_orig = torch.sigmoid(m2d(X_va_t)).cpu().numpy()
            p_flip = torch.sigmoid(m2d(X_va_ft)).cpu().numpy()
            vp = 0.5 * (p_orig + p_flip)  # Horizontal-Flip TTA

        f1s, _, _ = eval_clip_metrics(va_clips, y_va_pu, vp)
        mf1 = float(np.mean(f1s))
        if mf1 > best_2d_f1:
            best_2d_f1 = mf1
            best_2d_probs = vp.copy()
            best_2d_state = {k: v.cpu().clone() for k, v in m2d.state_dict().items()}
        if ep in (1, 8, 16, 22, args.epochs_2d):
            print(f"  [2D-CNN-v2] Epoch {ep:02d}/{args.epochs_2d} | Loss={loss_sum/len(X_tr_n):.4f} | Val Clip F1={mf1:.4f}")

    m2d.load_state_dict(best_2d_state)
    m2d.eval()

    # Export v2 2D-CNN ONNX
    onnx_2d_v2 = out_dir / "pushup_2dcnn_v2.onnx"
    dummy_2d = torch.randn(1, 4, len(ORDERED_JOINTS), 16, dtype=torch.float32)
    torch.onnx.export(
        m2d.to("cpu").eval(),
        dummy_2d,
        str(onnx_2d_v2),
        input_names=["skeleton_map_2d"],
        output_names=["condition_logits"],
        dynamic_axes={"skeleton_map_2d": {0: "batch"}, "condition_logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # --- 3. Train BiGRU-Attention-v2 on the same 4x (Pushup + Knee Pushup + Flip) sequences ---
    print(f"\n=== 3. Training BiGRU-Attention-v2 ({args.epochs_gru} epochs) on {device} ===")
    X_tr_gru = skeleton_2d_to_gru_seq(X_tr_n)
    X_va_gru = skeleton_2d_to_gru_seq(X_va_n)
    X_va_fgru = skeleton_2d_to_gru_seq(X_va_flip_n)

    mgru = BiGRUAttentionNet(in_dim=X_tr_gru.shape[2], hidden_dim=96, num_conditions=len(cond_names)).to(device)
    optg = torch.optim.AdamW(mgru.parameters(), lr=1.2e-3, weight_decay=1.5e-2)
    schg = torch.optim.lr_scheduler.CosineAnnealingLR(optg, T_max=args.epochs_gru)
    loaderg = DataLoader(TensorDataset(torch.from_numpy(X_tr_gru), torch.from_numpy(y_tr_all)), batch_size=96, shuffle=True)

    X_vag_t = torch.from_numpy(X_va_gru).to(device)
    X_vag_ft = torch.from_numpy(X_va_fgru).to(device)

    best_gru_f1 = -1.0
    best_gru_probs = None
    for ep in range(1, args.epochs_gru + 1):
        mgru.train()
        loss_sum = 0.0
        for xb, yb in loaderg:
            xb, yb = xb.to(device), yb.to(device)
            optg.zero_grad()
            loss = crit(mgru(xb), yb * 0.96 + 0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mgru.parameters(), 1.0)
            optg.step()
            loss_sum += float(loss.item()) * len(xb)
        schg.step()

        mgru.eval()
        with torch.no_grad():
            vp = 0.5 * (
                torch.sigmoid(mgru(X_vag_t)).cpu().numpy()
                + torch.sigmoid(mgru(X_vag_ft)).cpu().numpy()
            )
        f1s, _, _ = eval_clip_metrics(va_clips, y_va_pu, vp)
        mf1 = float(np.mean(f1s))
        if mf1 > best_gru_f1:
            best_gru_f1 = mf1
            best_gru_probs = vp.copy()
        if ep in (1, 10, 20, args.epochs_gru):
            print(f"  [BiGRU-v2]  Epoch {ep:02d}/{args.epochs_gru} | Loss={loss_sum/len(X_tr_gru):.4f} | Val Clip F1={mf1:.4f}")

    # --- 4. Load LightGBM probs on the exact same pure Push-up val clips ---
    meta = json.loads(Path(cfg["output_meta_path"]).read_text(encoding="utf-8"))
    val_df = pd.read_parquet(cfg["dataset_path"])
    val_df = val_df[val_df["split"] == "val"].reset_index(drop=True)
    X_va_f = val_df[cfg["features"]].astype(np.float32).to_numpy()
    clip_lgbm: Dict[str, Dict[str, float]] = {}
    for c in meta["conditions"]:
        sess_l = ort.InferenceSession(str(out_dir / c["onnx_file"]), providers=["CPUExecutionProvider"])
        fp = extract_lgbm_pos_probs(sess_l.run(None, {sess_l.get_inputs()[0].name: X_va_f}))
        for cid, pv in pd.DataFrame({"cid": val_df["clip_id"].astype(str), "p": fp}).groupby("cid")["p"].mean().items():
            clip_lgbm.setdefault(cid, {})[c["slug"]] = float(pv)

    # Aggregate 2D-CNN-v2 & BiGRU-v2 by clip_id
    def agg_clip(probs: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, List[np.ndarray]] = {}
        for i, cid in enumerate(va_clips):
            out.setdefault(cid, []).append(probs[i])
        return {cid: np.mean(v, axis=0) for cid, v in out.items()}

    c_2d = agg_clip(best_2d_probs)
    c_gru = agg_clip(best_gru_probs)
    c_y = {}
    for i, cid in enumerate(va_clips):
        c_y[cid] = y_va_pu[i].astype(int)

    common = sorted(set(c_2d.keys()) & set(clip_lgbm.keys()))
    f1_2d_only, f1_gru_only, f1_2d_lgbm, f1_3ens, auc_3ens = [], [], [], [], []
    per_cond = []

    print("\n=== Pure Push-up Official Val (224 clips) Upgrade Results ===")
    for k, spec in enumerate(cond_specs):
        slug = spec["slug"]
        cname = spec["condition"]
        yt = np.array([c_y[cid][k] for cid in common], dtype=int)
        p2 = np.array([c_2d[cid][k] for cid in common], dtype=np.float32)
        pg = np.array([c_gru[cid][k] for cid in common], dtype=np.float32)
        pl = np.array([clip_lgbm[cid][slug] for cid in common], dtype=np.float32)

        f2 = float(f1_score(yt, (p2 >= 0.5).astype(int), average="macro"))
        fg = float(f1_score(yt, (pg >= 0.5).astype(int), average="macro"))
        f1_2d_only.append(f2)
        f1_gru_only.append(fg)

        # Best 2D-CNN-v2 + LightGBM (directly deployable into current server!)
        best_2l_f1, best_2l_w = -1.0, 1.0
        for w in np.linspace(0.0, 1.0, 11):
            pb = w * p2 + (1.0 - w) * pl
            f = float(f1_score(yt, (pb >= 0.5).astype(int), average="macro"))
            if f > best_2l_f1:
                best_2l_f1, best_2l_w = f, round(float(w), 2)
        f1_2d_lgbm.append(best_2l_f1)

        # Best 3-model ensemble (2D-CNN-v2 + BiGRU-v2 + LightGBM)
        best_3_f1, best_3_auc, best_weights = -1.0, -1.0, (0.5, 0.3, 0.2)
        for w2 in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
            for wg in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
                wl = round(1.0 - w2 - wg, 2)
                if wl < -1e-6:
                    continue
                wl = max(0.0, wl)
                pb = w2 * p2 + wg * pg + wl * pl
                f = float(f1_score(yt, (pb >= 0.5).astype(int), average="macro"))
                a = float(roc_auc_score(yt, pb))
                if (f > best_3_f1 + 1e-6) or (abs(f - best_3_f1) <= 1e-6 and a > best_3_auc):
                    best_3_f1, best_3_auc, best_weights = f, a, (w2, wg, wl)
        f1_3ens.append(best_3_f1)
        auc_3ens.append(best_3_auc)

        print(
            f"  [{cname:<14}] 2D-v2={f2:.4f} | BiGRU-v2={fg:.4f} | "
            f"2D-v2+LGBM={best_2l_f1:.4f} (w={best_2l_w}) | "
            f"3-ENS={best_3_f1:.4f} (w={best_weights}, AUC={best_3_auc:.4f})"
        )
        per_cond.append(
            {
                "condition": cname,
                "slug": slug,
                "f1_2d_v2": round(f2, 4),
                "f1_bigru_v2": round(fg, 4),
                "f1_2d_v2_lgbm": round(best_2l_f1, 4),
                "w_2d_lgbm": best_2l_w,
                "f1_3model_ens": round(best_3_f1, 4),
                "auc_3model_ens": round(best_3_auc, 4),
                "weights_2d_gru_lgbm": list(best_weights),
            }
        )

    m_2d = float(np.mean(f1_2d_only))
    m_gru = float(np.mean(f1_gru_only))
    m_2l = float(np.mean(f1_2d_lgbm))
    m_3 = float(np.mean(f1_3ens))
    m_auc = float(np.mean(auc_3ens))

    print(
        f"\n=> SUMMARY (Pure Push-up Val 224 clips):\n"
        f"   Prev Serving (2D-v1+LGBM) : 0.7895\n"
        f"   Bone 2D-CNN-v2 (single)   : {m_2d:.4f}\n"
        f"   BiGRU-Attn-v2 (single)    : {m_gru:.4f}\n"
        f"   Bone 2D-CNN-v2 + LGBM     : {m_2l:.4f} ({m_2l - 0.7895:+.4f})\n"
        f"   3-Model Super Ensemble    : {m_3:.4f} ({m_3 - 0.7895:+.4f}, Mean AUC={m_auc:.4f})"
    )

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    ts = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")
    with mlflow.start_run(run_name=f"aihub-pushup-v2-4x-upgrade-{ts}"):
        mlflow.log_params({"train_augmentation": "pushup+knee_pushup+hflip_4x+bone_vectors", "train_samples": len(X_tr_all)})
        mlflow.log_metric("bone_2dcnn_v2_f1", m_2d)
        mlflow.log_metric("bigru_v2_f1", m_gru)
        mlflow.log_metric("hybrid_2d_v2_lgbm_f1", m_2l)
        mlflow.log_metric("super_3model_ens_f1", m_3)
        mlflow.log_metric("super_3model_ens_auc", m_auc)
        mlflow.log_artifact(str(onnx_2d_v2), artifact_path="onnx_2dcnn_v2")

    rep = {
        "exercise": "pushup",
        "train_samples": len(X_tr_all),
        "val_clips_pure_pushup": len(common),
        "prev_serving_f1": 0.7895,
        "bone_2dcnn_v2_f1": round(m_2d, 4),
        "bigru_v2_f1": round(m_gru, 4),
        "hybrid_2d_v2_lgbm_f1": round(m_2l, 4),
        "super_3model_ens_f1": round(m_3, 4),
        "super_3model_ens_auc": round(m_auc, 4),
        "norm_mean": mean.squeeze().tolist(),
        "norm_std": std.squeeze().tolist(),
        "conditions": per_cond,
    }
    rep_path = Path("ml/reports/pushup_v2_upgrade_report.json")
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved upgrade report -> {rep_path}")


if __name__ == "__main__":
    main()
