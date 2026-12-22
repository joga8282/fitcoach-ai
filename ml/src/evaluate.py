"""
학습된 ONNX 자세 분류 모델 성능 평가 및 추론 지연시간 벤치마크 스크립트.

사용 예시:
    python ml/src/evaluate.py --config ml/configs/squat.yaml
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exported ONNX posture model.")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/squat.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    feature_cols = cfg["features"]
    data_path = Path(cfg["dataset_path"])
    model_path = Path(cfg["output_model_path"])

    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)
    X = df[feature_cols].astype(np.float32).to_numpy()
    y = df["label"].astype(int).to_numpy()

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Batch evaluation
    preds = session.run(None, {input_name: X})[0].astype(int)
    acc = accuracy_score(y, preds)
    macro_f1 = f1_score(y, preds, average="macro")

    # Single-frame latency benchmark (simulating real-time WebSocket inference)
    sample = X[:1]
    latencies_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    print(f"=== ONNX Model Evaluation ({model_path.name}) ===")
    print(f"Samples      : {len(y)}")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Macro F1     : {macro_f1:.4f}")
    print(f"Latency Mean : {np.mean(latencies_ms):.3f} ms")
    print(f"Latency P95  : {np.percentile(latencies_ms, 95):.3f} ms")
    print("Confusion Matrix:")
    print(confusion_matrix(y, preds))
    print(classification_report(y, preds, target_names=["error(0)", "correct(1)"]))


if __name__ == "__main__":
    main()
