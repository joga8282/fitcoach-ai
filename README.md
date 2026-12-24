# FitCoach AI — MLOps 기반 실시간 AI 피트니스 자세 교정 시스템

AI-Hub **피트니스 자세 이미지(`dataSetSn=231`, 41종 운동 · 41,869클립)** 공식 라벨링 데이터셋을 기반으로, 스마트폰/웹캠에서 관절 키포인트만 추출해 **실시간 자세 교정 · 녹화 영상 타임라인 분석 · 운동 기록 대시보드 · MLOps 자동화**를 제공하는 풀스택 AI 시스템입니다.

기획 및 상세 명세: [prd.md](./prd.md) | [prd.pdf](./prd.pdf)

---

## 1. 실제 AI-Hub(`#231`) 공식 Validation 성능 진화 (LightGBM → 1D-CNN → 2D-CNN / 슈퍼 앙상블)

| 종목 | LightGBM (1D 단일) | 1D-CNN 앙상블 | 2D-CNN 앙상블 | **🔥 최종 배포 모델 (Val Clip F1)** | 총 상승폭 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **스쿼트 (`바벨 스쿼트`, 4조건)** | `82.50%` | `90.13%` | `91.95%` | **2D-CNN + LGBM `91.95%`** *(AUC `0.966`)* | **`+9.45%p`** |
| **런지 (`바벨 런지`, 5조건)** | `89.02%` | `91.38%` | `91.95%` | **2D-CNN + LGBM `91.95%`** *(AUC `0.957`)* | **`+2.93%p`** |
| **푸시업 (`푸시업`, 5조건)** | `68.56%` | `75.45%` | `78.95%` | **3-모델 슈퍼 앙상블 `82.83%`** *(AUC `0.897`)* | **`+14.27%p`** |

- 2D-CNN 입력: `(4채널 [x, y, dx, dy], 17 관절, 16 프레임)` 시공간 스켈레톤 맵 (+ 푸시업은 `푸시업+니푸쉬업+좌우반전` 4배 데이터 증강 · 해부학 뼈대 벡터 · `BiGRU-Attention-v2` 결합)
- 실시간 ONNX 추론 속도: 다중 모델 앙상블 합산 **P95 `< 0.7 ms` (CPU)**

---

## 2. 프로젝트 구조

```text
finnal_project/
├── .github/workflows/ci.yml      # GitHub Actions CI/CD + ONNX 모델 품질 게이트 + Docker 빌드 검증
├── docker-compose.yml            # PostgreSQL, Redis, MinIO, MLflow, FastAPI, Prometheus, Grafana
├── backend/                      # FastAPI 실시간 WebSocket + REST + DB 영구 저장 + 영상 분석
│   ├── app/
│   │   ├── main.py               # 앱 진입점, 정적 UI 서빙, Prometheus /metrics
│   │   ├── api/routes.py         # REST(세션/히스토리/대시보드/영상 업로드/배치) + WebSocket
│   │   ├── db/                   # SQLAlchemy (PostgreSQL 우선 → 로컬 SQLite 자동 폴백)
│   │   └── services/             # 29개 생체역학 피처 추출 + 다종목 ONNX 추론 + Rep 카운터
│   └── tests/test_api.py         # REST/WebSocket/DB/영상 배치 통합 테스트
├── frontend/                     # 3-탭 웹 클라이언트 (실시간 코치 / 녹화 영상 분석 / 기록 대시보드)
├── ml/                           # AI-Hub 파싱, 학습, MLflow 추적, 드리프트, 품질 게이트
│   ├── configs/                  # squat.yaml, pushup.yaml, lunge.yaml
│   ├── src/
│   │   ├── inspect_aihub.py      # AI-Hub 전체 41종 고속 EDA (JSON + ZIP 직접 스캔)
│   │   ├── parse_aihub.py        # 공식 train/val Multi-Label 피처 파서
│   │   ├── train_baseline.py     # Multi-Label LightGBM 학습 + MLflow + ONNX 내보내기
│   │   ├── train_sequence_cnn.py # PyTorch 1D-CNN 16프레임 시계열 학습 + LightGBM 비교
│   │   ├── model_gate.py         # CI/CD ONNX 정확도·지연시간 자동 품질 게이트
│   │   └── check_drift.py        # PSI + KS-Test 데이터 드리프트 감지 및 리포트 생성
│   └── models/                   # 배포용 ONNX 모델 및 매니페스트 (14개 조건 + 1D-CNN)
├── infra/                        # Prometheus & Grafana 자동 프로비저닝 대시보드
└── scripts/dev.ps1               # Windows PowerShell 개발·검증 원클릭 스크립트
```

---

## 3. 빠른 실행 명령어 (Windows PowerShell)

```powershell
# 1) 실시간 웹앱 + API 서버 실행 (http://localhost:8000 / Swagger: /docs)
.\scripts\dev.ps1 api

# 2) 백엔드 전체 통합 테스트 (REST + WebSocket + DB + 영상 배치)
.\scripts\dev.ps1 test

# 3) MLOps ONNX 모델 품질·지연시간 게이트 검증
.\scripts\dev.ps1 gate

# 4) PSI + KS-Test 데이터 드리프트 진단
.\scripts\dev.ps1 drift

# 5) 로컬 MLflow 실험 비교 UI 실행 (http://localhost:5000)
.\scripts\dev.ps1 mlflow

# 6) Docker Desktop 전체 MLOps 스택 기동 (PostgreSQL, MinIO, MLflow, Prometheus, Grafana)
.\scripts\dev.ps1 up
```

| 서비스 (Docker 스택 기준) | 접속 주소 | 기본 계정 |
| :--- | :--- | :--- |
| **FitCoach 실시간 웹앱** | http://localhost:8000 | - |
| **FastAPI Swagger 문서** | http://localhost:8000/docs | - |
| **MLflow UI** | http://localhost:5000 | - |
| **MinIO (S3) Console** | http://localhost:9001 | `minioadmin` / `minioadmin123` |
| **Prometheus** | http://localhost:9090 | - |
| **Grafana (자동 프로비저닝 대시보드)** | http://localhost:3000 | `admin` / `admin` |
