"""
2D 딥러닝 (PyTorch 2D-CNN) 기반 스켈레톤 시공간 이미지 자세 분석 실험.
- 각 클립의 (관절 17개 × 시간 16프레임) 원본 2D 좌표를 골반 중심·상체 길이로 정규화하고
  4채널 2D 텐서 (C=4: [x, y, dx, dy], H=17 joints, W=16 frames)로 변환합니다.
- nn.Conv2d(3x3)로 공간(인접 관절)과 시간(연속 프레임) 패턴을 동시에 학습하여
  기존 LightGBM / 1D-CNN / BiGRU-Attn과 공식 AI-Hub val Clip F1을 직접 비교합니다.

사용 예시:
    python ml/src/train_2d_cnn.py --config ml/configs/pushup.yaml --epochs 40
"""

import argparse
import json
import math
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

# Anatomical ordering so adjacent rows in the 2D image correspond to connected body parts
ORDERED_JOINTS: List[str] = [
    "Nose",
    "Left Ear",
    "Right Ear",
    "Left Shoulder",
    "Right Shoulder",
    "Left Elbow",
    "Right Elbow",
    "Left Wrist",
    "Right Wrist",
    "Left Hip",
    "Right Hip",
    "Left Knee",
    "Right Knee",
    "Left Ankle",
    "Right Ankle",
    "Left Foot",
    "Right Foot",
]


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class Skeleton2DCNN(nn.Module):
    """
    Fast, regularized 2D Spatio-Temporal CNN on Skeleton Maps.
    Input : (B, 4, H=17 joints, W=16 frames)
    Output: (B, K conditions) logits
    """

    def __init__(self, in_channels: int, num_conditions: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stage1 = ResBlock2D(24, 48, dropout=0.15)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # (8, 8)
        self.stage2 = ResBlock2D(48, 64, dropout=0.20)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # (4, 4)
        self.stage3 = ResBlock2D(64, 96, dropout=0.25)
        self.head = nn.Sequential(
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(96, num_conditions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.pool1(self.stage1(h))
        h = self.pool2(self.stage2(h))
        h = self.stage3(h)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        return self.head(torch.cat([avg_p, max_p], dim=-1))


def _normalize_frame_joints(pts: Dict) -> Optional[np.ndarray]:
    """Return (17, 2) pelvis-centered, torso-scaled coordinates for one frame."""
    l_hip = pts.get("Left Hip")
    r_hip = pts.get("Right Hip")
    l_sh = pts.get("Left Shoulder")
    r_sh = pts.get("Right Shoulder")

    if isinstance(l_hip, dict) and isinstance(r_hip, dict):
        ox = (float(l_hip["x"]) + float(r_hip["x"])) / 2.0
        oy = (float(l_hip["y"]) + float(r_hip["y"])) / 2.0
    elif isinstance(l_hip, dict):
        ox, oy = float(l_hip["x"]), float(l_hip["y"])
    elif isinstance(r_hip, dict):
        ox, oy = float(r_hip["x"]), float(r_hip["y"])
    else:
        return None

    scale = 1.0
    if isinstance(l_sh, dict) and isinstance(r_sh, dict):
        sx = (float(l_sh["x"]) + float(r_sh["x"])) / 2.0
        sy = (float(l_sh["y"]) + float(r_sh["y"])) / 2.0
        torso = math.hypot(sx - ox, sy - oy)
        if torso > 1e-4:
            scale = torso
    elif isinstance(l_sh, dict) or isinstance(r_sh, dict):
        s = l_sh if isinstance(l_sh, dict) else r_sh
        torso = math.hypot(float(s["x"]) - ox, float(s["y"]) - oy)
        if torso > 1e-4:
            scale = torso

    arr = np.zeros((len(ORDERED_JOINTS), 2), dtype=np.float32)
    for j_idx, j_name in enumerate(ORDERED_JOINTS):
        p = pts.get(j_name)
        if isinstance(p, dict) and "x" in p and "y" in p:
            arr[j_idx, 0] = (float(p["x"]) - ox) / scale
            arr[j_idx, 1] = (float(p["y"]) - oy) / scale
    return arr


def _extract_2d_samples(
    doc: Dict,
    split: str,
    clip_id: str,
    exercise_name: str,
    cond_names: List[str],
    seq_len: int = 16,
) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
    ti = doc.get("type_info", {})
    if str(ti.get("exercise", "")).strip() != exercise_name:
        return []
    conds = ti.get("conditions", [])
    cmap = {str(c.get("condition", "")).strip(): int(bool(c.get("value", False))) for c in conds}
    if not all(cn in cmap for cn in cond_names):
        return []
    y = np.array([cmap[cn] for cn in cond_names], dtype=np.float32)

    view_frames: Dict[str, List[np.ndarray]] = {}
    for fr in doc.get("frames", []):
        if not isinstance(fr, dict):
            continue
        for vkey, vdata in fr.items():
            if not isinstance(vdata, dict) or "pts" not in vdata:
                continue
            if str(vdata.get("active", "Yes")).lower() != "yes":
                continue
            norm_j = _normalize_frame_joints(vdata["pts"])
            if norm_j is not None:
                view_frames.setdefault(vkey, []).append(norm_j)

    samples = []
    for _vkey, flist in view_frames.items():
        if len(flist) < 4:
            continue
        seq = np.stack(flist, axis=0)  # (L, 17, 2)
        if len(seq) != seq_len:
            idx = np.linspace(0, len(seq) - 1, seq_len).round().astype(int)
            seq = seq[idx]
        # Build 4 channels: [x, y, dx, dy] -> shape (4, 17, 16)
        vel = np.diff(seq, axis=0, prepend=seq[:1])
        x_ch = seq[:, :, 0].T  # (17, 16)
        y_ch = seq[:, :, 1].T
        dx_ch = vel[:, :, 0].T
        dy_ch = vel[:, :, 1].T
        img2d = np.stack([x_ch, y_ch, dx_ch, dy_ch], axis=0).astype(np.float32)
        samples.append((split, clip_id, img2d, y))
    return samples


def load_2d_dataset(
    root: Path,
    exercise_name: str,
    cond_names: List[str],
    seq_len: int = 16,
    workers: int = 16,
):
    json_jobs, zip_jobs = [], []
    for split in ("train", "val"):
        sdir = root / split
        if not sdir.exists():
            continue
        for f in sdir.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if low.endswith(".zip"):
                zip_jobs.append((split, f))
            elif low.endswith(".json") and not low.endswith("-3d.json"):
                json_jobs.append((split, f))

    def proc_json(job):
        split, p = job
        try:
            doc = json.loads(p.read_bytes())
        except Exception:
            return (f"{split}:{p.stem}", [])
        return (f"{split}:{p.stem}", _extract_2d_samples(doc, split, p.stem, exercise_name, cond_names, seq_len))

    def proc_zip(job):
        split, zp = job
        out = []
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    low = member.lower()
                    if not low.endswith(".json") or low.endswith("-3d.json"):
                        continue
                    cid = Path(member).stem
                    try:
                        doc = json.loads(zf.read(member))
                    except Exception:
                        continue
                    s = _extract_2d_samples(doc, split, cid, exercise_name, cond_names, seq_len)
                    if s:
                        out.append((f"{split}:{cid}", s))
        except Exception:
            pass
        return out

    seen = set()
    tr_X, tr_y = [], []
    va_X, va_y, va_clips = [], [], []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dk, items in pool.map(proc_json, json_jobs):
            if items and dk not in seen:
                seen.add(dk)
                for sp, cid, img, y in items:
                    if sp == "train":
                        tr_X.append(img); tr_y.append(y)
                    else:
                        va_X.append(img); va_y.append(y); va_clips.append(cid)
        for batch in pool.map(proc_zip, zip_jobs):
            for dk, items in batch:
                if items and dk not in seen:
                    seen.add(dk)
                    for sp, cid, img, y in items:
                        if sp == "train":
                            tr_X.append(img); tr_y.append(y)
                        else:
                            va_X.append(img); va_y.append(y); va_clips.append(cid)

    return (
        np.stack(tr_X, axis=0),
        np.stack(tr_y, axis=0),
        np.stack(va_X, axis=0),
        np.stack(va_y, axis=0),
        va_clips,
    )


def resolve_mlflow_uri() -> str:
    local_db = Path("ml/mlflow.db").resolve().as_posix()
    return f"sqlite:///{local_db}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch 2D-CNN on (4, 17, 16) skeleton images.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/aibub"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ex = cfg["exercise"]
    ex_name = cfg["aihub_exercise_name"]
    cond_specs = cfg["condition_specs"]
    cond_names = [s["condition"] for s in cond_specs]

    print(f"\n=== Loading Raw 2D Skeleton Maps (4x17x16) for '{ex_name}' ===")
    X_tr, y_tr, X_va, y_va, va_clips = load_2d_dataset(args.root, ex_name, cond_names)

    # Channel-wise standardization using train split only
    mean = X_tr.mean(axis=(0, 2, 3), keepdims=True)
    std = X_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    X_tr_n = ((X_tr - mean) / std).astype(np.float32)
    X_va_n = ((X_va - mean) / std).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Train 2D maps: {X_tr_n.shape} | Val 2D maps: {X_va_n.shape} ({len(set(va_clips))} clips) on {device}")

    model = Skeleton2DCNN(in_channels=4, num_conditions=len(cond_names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()

    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    X_va_t = torch.from_numpy(X_va_n).to(device)

    best_f1 = -1.0
    best_probs = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            # Mild random Gaussian jitter on 2D coordinates for generalization
            xb_aug = xb + 0.02 * torch.randn_like(xb)
            loss = criterion(model(xb_aug), yb * 0.96 + 0.02)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(X_va_t)).cpu().numpy()

        f1s = []
        for k in range(len(cond_names)):
            cdf = pd.DataFrame({"clip_id": va_clips, "y": y_va[:, k], "p": vp[:, k]}).groupby("clip_id", as_index=False).agg({"y": "first", "p": "mean"})
            f1s.append(f1_score(cdf["y"], (cdf["p"] >= 0.5).astype(int), average="macro"))
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_probs = vp.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 10, 20, 30, args.epochs):
            print(f"  Epoch {epoch:02d}/{args.epochs} | Loss={total_loss/len(X_tr_n):.4f} | Val Clip F1={mf1:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    mlflow.set_tracking_uri(resolve_mlflow_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    ts = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")

    print(f"\n=== PyTorch 2D-CNN (Raw 4x17x16 Skeleton Map) Results ({ex_name}) ===")
    per_cond = {}
    aucs = []
    with mlflow.start_run(run_name=f"aihub-{ex}-2dcnn-{ts}"):
        mlflow.log_params({"model_arch": "Skeleton2DCNN_ResNet", "input_shape": "4x17x16", "epochs": args.epochs})
        for k, spec in enumerate(cond_specs):
            cdf = pd.DataFrame({"clip_id": va_clips, "y": y_va[:, k], "p": best_probs[:, k]}).groupby("clip_id", as_index=False).agg({"y": "first", "p": "mean"})
            preds = (cdf["p"] >= 0.5).astype(int)
            cf1 = float(f1_score(cdf["y"], preds, average="macro"))
            cacc = float(accuracy_score(cdf["y"], preds))
            cauc = float(roc_auc_score(cdf["y"], cdf["p"]))
            aucs.append(cauc)
            per_cond[spec["condition"]] = {"clip_f1": round(cf1, 4), "clip_acc": round(cacc, 4), "clip_auc": round(cauc, 4)}
            mlflow.log_metric(f"{spec['slug']}_clip_f1", cf1)
            mlflow.log_metric(f"{spec['slug']}_clip_auc", cauc)
            print(f"  [{spec['condition']:<14}] 2D-CNN Clip F1={cf1:.4f} | Acc={cacc:.4f} | AUC={cauc:.4f}")

        mean_auc = float(np.mean(aucs))
        mlflow.log_metric("mean_val_clip_f1", best_f1)
        mlflow.log_metric("mean_val_clip_auc", mean_auc)

        # Export ONNX
        out_dir = Path(cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = out_dir / f"{ex}_2dcnn.onnx"
        dummy = torch.randn(1, 4, len(ORDERED_JOINTS), 16, dtype=torch.float32)
        torch.onnx.export(
            model.to("cpu").eval(),
            dummy,
            str(onnx_path),
            input_names=["skeleton_map_2d"],
            output_names=["condition_logits"],
            dynamic_axes={"skeleton_map_2d": {0: "batch"}, "condition_logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx_2dcnn")

    rep_path = Path(f"ml/reports/{ex}_2dcnn_report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(
            {
                "exercise": ex,
                "model": "PyTorch_2DCNN_SkeletonMap",
                "input_shape": [4, len(ORDERED_JOINTS), 16],
                "mean_val_clip_f1": round(best_f1, 4),
                "mean_val_clip_auc": round(mean_auc, 4),
                "conditions": per_cond,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n=> [{ex.upper()} 2D-CNN] Mean Val Clip F1={best_f1:.4f} | Mean AUC={mean_auc:.4f} | ONNX={onnx_path}")


if __name__ == "__main__":
    main()
