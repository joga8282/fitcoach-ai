"""
MLOps 데이터 드리프트 감지 스크립트 (Population Stability Index + KS-Test).
- 학습 기준 분포(train)와 검증 또는 신규 운영 데이터(val / current) 간 피처 분포 변화를 정량 진단합니다.
- PSI 해석 기준:
    < 0.10 : 안정 (No significant drift)
    0.10 ~ 0.25 : 주의 (Moderate drift)
    >= 0.25 : 경고 (Significant drift -> 재학습 파이프라인 트리거 권고)

사용 예시:
    python ml/src/check_drift.py --config ml/configs/squat.yaml
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    breakpoints = np.unique(np.percentile(expected, quantiles))
    if len(breakpoints) < 3:
        return 0.0
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute feature data drift (PSI + KS-test).")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/squat.yaml"))
    parser.add_argument("--current-data", type=Path, default=None, help="Optional external current parquet/csv")
    parser.add_argument("--psi-warn", type=float, default=0.10)
    parser.add_argument("--psi-alert", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    features: List[str] = cfg["features"]
    df = pd.read_parquet(cfg["dataset_path"])

    ref_df = df[df["split"] == "train"]
    if args.current_data is not None:
        cur_df = (
            pd.read_parquet(args.current_data)
            if args.current_data.suffix == ".parquet"
            else pd.read_csv(args.current_data)
        )
        cur_label = str(args.current_data)
    else:
        cur_df = df[df["split"] == "val"]
        cur_label = "official_val_split"

    feature_reports: List[Dict] = []
    alert_features: List[str] = []
    warn_features: List[str] = []

    for col in features:
        ref_vals = ref_df[col].dropna().to_numpy(dtype=np.float64)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=np.float64)
        psi = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)

        if psi >= args.psi_alert:
            status = "ALERT"
            alert_features.append(col)
        elif psi >= args.psi_warn:
            status = "WARN"
            warn_features.append(col)
        else:
            status = "OK"

        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
                "ref_mean": round(float(np.mean(ref_vals)), 3),
                "cur_mean": round(float(np.mean(cur_vals)), 3),
                "status": status,
            }
        )

    mean_psi = float(np.mean([r["psi"] for r in feature_reports]))
    overall_status = "RETRAIN_RECOMMENDED" if alert_features else ("MONITOR" if warn_features else "HEALTHY")

    report = {
        "exercise": cfg["exercise"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_samples": len(ref_df),
        "current_samples": len(cur_df),
        "current_source": cur_label,
        "mean_psi": round(mean_psi, 4),
        "overall_status": overall_status,
        "alert_features": alert_features,
        "warn_features": warn_features,
        "features": sorted(feature_reports, key=lambda x: -x["psi"]),
    }

    out_path = args.out or Path(f"ml/reports/{cfg['exercise']}_drift_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== Data Drift Report ({cfg['exercise']}) : {overall_status} ===")
    print(f"Reference={len(ref_df)} vs Current={len(cur_df)} | Mean PSI={mean_psi:.4f}")
    print(f"Alerts (PSI>={args.psi_alert}): {len(alert_features)} | Warnings (PSI>={args.psi_warn}): {len(warn_features)}")
    print("Top 5 shifted features:")
    for item in report["features"][:5]:
        print(
            f"  [{item['status']:<5}] {item['feature']:<24} PSI={item['psi']:.4f} "
            f"(ref={item['ref_mean']:.2f} -> cur={item['cur_mean']:.2f})"
        )
    print(f"Saved drift report -> {out_path}")


if __name__ == "__main__":
    main()
