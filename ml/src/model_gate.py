"""
MLOps ONNX 모델 품질 게이트 (CI/CD 배포 전 자동 검증 스크립트).
- 모든 *_multilabel_meta.json 매니페스트와 개별 .onnx 파일 무결성 검증
- 공식 Val Clip F1 기준치(--min-clip-f1) 통과 여부 확인
- CPU 단일 프레임 P95 추론 지연시간(--max-p95-ms) 기준치 통과 여부 확인

사용 예시:
    python ml/src/model_gate.py --models-dir ml/models --min-clip-f1 0.65 --max-p95-ms 30.0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate exported ONNX posture models before deployment.")
    parser.add_argument("--models-dir", type=Path, default=Path("ml/models"))
    parser.add_argument("--min-clip-f1", type=float, default=0.65)
    parser.add_argument("--max-p95-ms", type=float, default=30.0)
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Do not fail if models are gitignored and absent in a fresh CI checkout.",
    )
    args = parser.parse_args()

    manifests = sorted(args.models_dir.glob("*_multilabel_meta.json"))
    if not manifests:
        msg = f"No *_multilabel_meta.json found in {args.models_dir}"
        if args.allow_empty:
            print(f"[ModelGate] SKIP: {msg} (--allow-empty enabled)")
            return
        raise SystemExit(f"[ModelGate] FAIL: {msg}")

    failures = []
    print(f"=== MLOps ONNX Model Quality Gate ({len(manifests)} exercise bundles) ===")

    for mpath in manifests:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        ex = meta.get("exercise", mpath.stem)
        features = meta.get("features", [])
        mean_f1 = float(meta.get("summary_metrics", {}).get("mean_val_clip_f1", 0.0))

        if mean_f1 < args.min_clip_f1:
            failures.append(f"[{ex}] mean_val_clip_f1={mean_f1:.4f} < threshold {args.min_clip_f1}")

        cond_latencies = []
        dummy = np.zeros((1, len(features)), dtype=np.float32)

        for cond in meta.get("conditions", []):
            onnx_path = args.models_dir / cond["onnx_file"]
            if not onnx_path.exists():
                failures.append(f"[{ex}] missing ONNX file: {onnx_path.name}")
                continue

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            lat_samples = []
            for _ in range(50):
                t0 = time.perf_counter()
                sess.run(None, {inp_name: dummy})
                lat_samples.append((time.perf_counter() - t0) * 1000.0)
            p95 = float(np.percentile(lat_samples, 95))
            cond_latencies.append(p95)

        total_p95 = float(np.sum(cond_latencies))
        if total_p95 > args.max_p95_ms:
            failures.append(f"[{ex}] total P95 latency={total_p95:.3f}ms > {args.max_p95_ms}ms")

        status = "PASS" if not any(f"[{ex}]" in f for f in failures) else "FAIL"
        print(
            f"  [{status}] {ex:<8} | conditions={len(meta.get('conditions', []))} | "
            f"Val Clip F1={mean_f1:.4f} (>= {args.min_clip_f1}) | "
            f"Total P95={total_p95:.3f}ms (<= {args.max_p95_ms}ms)"
        )

    if failures:
        print("\nGate failures:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)

    print("\n[ModelGate] ALL MODELS PASSED QUALITY & LATENCY GATES!")


if __name__ == "__main__":
    main()
