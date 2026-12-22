# PRD: MLOps 기반 실시간 AI 피트니스 자세 교정 시스템

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | v1.0 |
| **작성일** | 2026-12-22 |
| **프로젝트 유형** | 모바일 앱(Android/iOS) + 실시간 AI 추론 백엔드 + MLOps 자동화 플랫폼 |
| **기준 데이터셋** | [AI-Hub 피트니스 자세 이미지 (dataSetSn=231)](https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%ED%94%BC%ED%8A%B8%EB%8B%88%EC%8A%A4&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=231) |

---

## 1. 제품 개요 및 배경

### 1.1 문제 정의 (Problem Statement)
- 홈트레이닝 및 개인 헬스 인구가 증가하고 있으나, 전문 트레이너(PT) 없이 혼자 운동할 경우 잘못된 자세로 인해 **관절·허리 부상 위험**이 높고 **운동 효율이 저하**된다.
- 기존 영상 녹화 후 수동 확인 방식은 운동 중 **즉각적인 교정**이 어렵고, 상용 웨어러블 센서는 별도 장비 구매 비용이 발생한다.

### 1.2 제품 비전 (Vision)
사용자가 별도의 장비 없이 **Android 또는 iOS 스마트폰 카메라**로 자신의 운동 모습을 촬영하기만 하면, 화면에서 관절 키포인트를 자동 추출하고 머신러닝 모델이 자세를 분석하여 **실시간 교정 피드백**과 **사후 정밀 리포트**를 제공하는 AI 피트니스 코칭 시스템을 구축한다.  
또한 누적되는 사용자 운동 데이터를 기반으로 모델 학습·평가·배포·모니터링이 자동화되는 **MLOps 파이프라인**을 구축하여 지속적으로 자세 판별 정확도를 고도화한다.

> **용어 참고 (MLOps vs AIOps)**  
> 본 프로젝트의 핵심인 *"데이터 수집 → 라벨링/전처리 → 모델 학습 → 배포 → 실시간 추론 및 자동 재학습"* 자동화 체계는 **MLOps (Machine Learning Operations)**에 해당한다. *(AIOps는 IT 인프라·서버 로그·장애 운영 자동화 영역)*

---

## 2. 타겟 사용자 및 핵심 시나리오

| 사용자 유형 | 주요 니즈 | 핵심 시나리오 |
| :--- | :--- | :--- |
| **운동 입문자 / 홈트 유저** | 부상 없이 올바른 기본 자세 습득 | 스마트폰을 거치하고 스쿼트 수행 → 실시간 스켈레톤 오버레이 및 음성/텍스트 교정 피드백 수신 |
| **헬스 중급자** | 세트별 자세 흐트러짐·오류 패턴 점검 | 운동 종료 후 녹화 영상/좌표 기반 정밀 분석 리포트 및 반복 오류 부위 통계 확인 |
| **시스템 운영자 / ML 엔지니어** | 모델 정확도 유지 및 신규 종목 확장 | 신규 수집 데이터 검증 → MLflow 실험 비교 → 성능 우수 모델 자동 배포 및 추론 성능 모니터링 |

---

## 3. 시스템 아키텍처

### 3.1 핵심 설계 원칙: Hybrid (Edge Pose Extraction + Server Inference)
스마트폰에서 원본 영상 프레임을 실시간으로 서버에 전송할 경우 네트워크 지연(Latency)과 GPU 서버 비용이 급증한다. 이를 해결하기 위해 **온디바이스에서 관절 좌표(Keypoints)만 추출하여 가벼운 JSON 형태로 스트리밍**하는 하이브리드 구조를 채택한다.

```mermaid
flowchart TD
    subgraph Mobile["모바일 클라이언트 (Android / iOS - Flutter)"]
        CAM["카메라 실시간 촬영"] --> POSE["온디바이스 Pose Estimation\n(MediaPipe / MoveNet)"]
        POSE --> SKEL["관절 좌표(JSON) 추출\n& 스켈레톤 오버레이"]
        SKEL --> UI["실시간 교정 UI / 음성 TTS\n& 운동 리포트"]
    end

    subgraph Backend["백엔드 & 실시간 추론 서버 (FastAPI)"]
        WS["WebSocket Gateway\n(실시간 좌표 스트리밍)"]
        REST["REST API\n(회원 / 기록 / 영상 업로드)"]
        FEAT["전처리 & 피처 엔지니어링\n(좌표 정규화 + 관절 각도 계산)"]
        INF["AI 추론 엔진\n(ONNX Runtime / LightGBM → LSTM)"]
        QUEUE["비동기 작업 큐\n(Redis + Celery)"]
    end

    subgraph Storage["데이터 저장소"]
        PG[("PostgreSQL\n회원 / 운동기록 / 분석결과")]
        S3[("AWS S3 / MinIO\n영상 / 데이터셋 / 모델 아티팩트")]
    end

    subgraph MLOps["MLOps 자동화 파이프라인"]
        DVC["데이터 버전 관리 (DVC)"]
        TRAIN["자동 학습 파이프라인\n(Prefect / Airflow)"]
        MLF["실험·모델 레지스트리\n(MLflow)"]
        CICD["CI/CD 배포\n(GitHub Actions + Docker)"]
        MON["모니터링 & 드리프트 감지\n(Prometheus + Grafana + Evidently)"]
    end

    SKEL -- "WebSocket (좌표 JSON)" --> WS
    WS --> FEAT --> INF
    INF -- "교정 피드백 JSON" --> WS
    WS --> UI

    UI -- "HTTPS (영상/기록 조회)" --> REST
    REST --> PG
    REST --> QUEUE --> S3
    INF --> PG

    S3 --> DVC --> TRAIN --> MLF --> CICD --> INF
    INF --> MON
```

---

## 4. 기능 요구사항 (Functional Requirements)

### 4.1 우선순위 구분
- **P0 (MVP 필수)**: 핵심 실시간 자세 분석 및 기본 MLOps 파이프라인 동작에 필수
- **P1 (v1.5 고도화)**: 사용자 경험(UX) 강화, 사후 정밀 리포트, 음성 피드백
- **P2 (v2.0 확장)**: 시계열 딥러닝 모델 고도화, 자동 재학습 루프, 다종목 확장

### 4.2 모바일 클라이언트 (Android / iOS)
| ID | 기능명 | 상세 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-M01** | 운동 종목 선택 | 분석할 운동 종목 선택 (MVP: 스쿼트, 푸시업, 런지 3종) | P0 |
| **FR-M02** | 실시간 카메라 & 관절 추출 | 온디바이스 Pose Estimation으로 실시간 관절 좌표 추출 및 화면 위 스켈레톤 시각화 | P0 |
| **FR-M03** | 실시간 좌표 전송 & 피드백 표시 | 추출된 관절 좌표를 WebSocket으로 전송하고, 정/오류 판정 및 교정 문구를 화면에 즉시 표시 | P0 |
| **FR-M04** | 운동 횟수(Rep) 카운팅 | 관절 각도 변화(수축/이완 사이클)를 추적하여 세트당 반복 횟수 및 정자세 성공률 집계 | P0 |
| **FR-M05** | 음성 교정 피드백 (TTS) | 운동 중 화면을 보기 어려운 상황을 고려해 핵심 오류 발생 시 음성 안내 제공 | P1 |
| **FR-M06** | 녹화 영상 업로드 정밀 분석 | 촬영 완료된 영상을 서버에 업로드하여 프레임별 상세 타임라인 및 교정 리포트 제공 | P1 |
| **FR-M07** | 운동 기록 대시보드 | 일/주/월별 운동 횟수, 자세 정확도 추이, 자주 발생하는 오류 부위 통계 시각화 | P1 |

### 4.3 AI / 머신러닝 엔진
| ID | 기능명 | 상세 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-A01** | 키포인트 매핑 & 정규화 | AI-Hub 관절 체계와 모바일 추출 모델(MediaPipe/COCO) 간 관절 인덱스 매핑 및 골반·어깨 기준 크기/위치 정규화 | P0 |
| **FR-A02** | 관절 각도 피처 추출 | 무릎·고관절·팔꿈치 각도, 척추 기울기, 좌우 대칭 비율 등 설명 가능한 수치 피처 자동 계산 | P0 |
| **FR-A03** | 정/오류 자세 분류 (Baseline) | **LightGBM / XGBoost** 기반 초고속 실시간 정자세 여부 및 세부 오류 유형 다중 분류 | P0 |
| **FR-A04** | 오류 원인 설명 생성 | 모델 예측 결과 및 주요 피처 기여도(Feature Importance / 임계값 비교)를 바탕으로 구체적 교정 메시지 매핑 | P0 |
| **FR-A05** | 시계열 연속 동작 분석 | **LSTM / 1D-CNN / ST-GCN** 모델을 통해 동작 속도, 반동 여부, 전체 궤적의 자연스러움 평가 | P2 |

### 4.4 백엔드 & 데이터 파이프라인
| ID | 기능명 | 상세 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-B01** | 실시간 WebSocket 추론 API | 클라이언트로부터 프레임별 관절 좌표 스트림 수신 → 추론 → 교정 피드백 반환 | P0 |
| **FR-B02** | 회원 및 운동 세션 관리 | JWT 기반 사용자 인증, 운동 세션 시작/종료 기록 및 결과 저장 (PostgreSQL) | P0 |
| **FR-B03** | 비동기 영상 분석 파이프라인 | 업로드된 영상을 S3/MinIO에 저장하고 Redis+Celery 워커에서 비동기 포즈 추출 및 리포트 생성 | P1 |
| **FR-B04** | 재학습용 데이터 수집 | 사용자 동의 하에 익명화된 관절 좌표·예측 결과·오류 피드백을 데이터 레이크(S3)에 적재 | P1 |

### 4.5 MLOps 자동화
| ID | 기능명 | 상세 설명 | 우선순위 |
| :--- | :--- | :--- | :---: |
| **FR-O01** | 데이터·실험·모델 버전 관리 | DVC로 전처리 데이터셋 버전 관리, MLflow로 학습 파라미터·평가지표(F1, Accuracy)·모델 아티팩트 관리 | P0 |
| **FR-O02** | 컨테이너 기반 CI/CD 배포 | GitHub Actions를 통해 테스트, Docker 이미지 빌드, 검증 통과 모델(Staging → Production) 자동 배포 | P0 |
| **FR-O03** | 추론 성능 & 드리프트 모니터링 | Prometheus/Grafana로 API 지연시간·처리량 모니터링, Evidently AI로 입력 좌표 분포 변화(Data Drift) 감지 | P1 |
| **FR-O04** | 자동 재학습(Continuous Training) | 신규 라벨링 데이터 누적 또는 성능 저하 감지 시 Prefect/Airflow 파이프라인으로 자동 재학습 및 챔피언/챌린저 모델 비교 | P2 |

---

## 5. 데이터셋 활용 전략 (AI-Hub 피트니스 자세 이미지 #231)

### 5.1 데이터셋 특성
- **구성**: 바벨/덤벨·맨몸·기구 등 30여 종의 운동 동작, 5개 카메라 각도(Multi-view: `view1`~`view5`), 정자세 및 세부 오류 조건(`conditions`), 프레임별 관절 좌표(`pts`) JSON 라벨 제공.

### 5.2 전처리 및 학습 전략
1. **경량 학습 접근 (JSON 우선 활용)**
   - 대용량 원본 이미지 전체를 직접 학습하지 않고, **JSON 어노테이션의 관절 좌표(`pts`)와 오류 상태(`conditions`)**를 파싱하여 테이블/시퀀스 데이터셋으로 변환한다.
2. **좌표 정규화 및 불변성 확보**
   - 사용자 신장, 카메라 거리, 촬영 위치에 따른 편차를 제거하기 위해 **골반 중심점 기준 평행이동 + 상체 길이(어깨~골반 거리) 기준 스케일 정규화**를 수행한다.
   - 5개 멀티뷰(`view1`~`view5`) 데이터를 모두 활용하여 정면·측면·대각선 촬영 환경에 강건한 모델을 학습한다.
3. **2단계 모델 진화 전략 (Baseline → Deep Learning)**
   - **1단계 (Baseline — LightGBM / XGBoost)**: 추출된 관절 좌표·각도 표 데이터(Tabular Data)에 대해 CPU만으로 1ms 이하 초고속 추론, 높은 정확도, 오류 원인 해석(Feature Importance/SHAP)을 확보하여 MVP를 신속히 완성한다.
   - **2단계 (고도화 — LSTM / 1D-CNN / ST-GCN)**: 연속 프레임 시퀀스 입력을 통해 동작 속도·반동·연결 동작까지 분석하고, MLflow에서 기존 Baseline 모델과 정량 비교 후 승격 배포한다.

---

## 6. 기술 스택 (Tech Stack)

| 영역 | 추천 기술 | 선정 사유 |
| :--- | :--- | :--- |
| **모바일 앱** | **Flutter** (`camera`, `google_mlkit_pose_detection`) | 단일 코드베이스로 Android/iOS 동시 지원, 온디바이스 ML 연동 생태계 우수 *(웹 프로토타입 대안: Next.js + MediaPipe Web)* |
| **1단계 포즈 추출** | **MediaPipe Pose** 또는 **MoveNet / YOLO11-Pose** | 모바일 실시간(30 FPS) 추론에 최적화된 사전학습 모델 |
| **2단계 자세 분석** | **LightGBM / XGBoost** (MVP) → **PyTorch (LSTM / ST-GCN)** (고도화) | 정형 각도 피처에서 초고속·고성능·설명력 확보 후 시계열 딥러닝으로 확장 |
| **추론 가속** | **ONNX Runtime** (서버) / **TFLite · CoreML** (모바일 선택) | 프레임워크 종속성 제거 및 추론 지연시간 최소화 |
| **백엔드 서버** | **FastAPI (Python)** | Python AI 생태계와 네이티브 통합, 비동기 WebSocket 성능 우수 *(확장 시 Spring Boot 비즈니스 서버 분리 가능)* |
| **실시간 / 비동기** | **WebSocket**, **Redis + Celery** | 실시간 좌표 양방향 통신 및 영상 업로드 비동기 처리 분리 |
| **DB / 스토리지** | **PostgreSQL**, **AWS S3 (또는 MinIO)** | 관계형 운동 기록 저장 + 대용량 영상/모델 아티팩트 오브젝트 스토리지 |
| **MLOps** | **MLflow**, **DVC**, **GitHub Actions**, **Prefect/Airflow** | 실험 추적, 모델 레지스트리, 데이터 버전 관리, 재학습·배포 자동화 |
| **인프라 / 관측성** | **Docker / Docker Compose** (→ K8s), **Prometheus + Grafana**, **Evidently AI** | 재현 가능한 배포 환경 및 추론 지연·데이터 드리프트 모니터링 |

---

## 7. 인터페이스 설계 초안

### 7.1 실시간 WebSocket 메시지 스키마

**Client → Server (프레임 관절 좌표 전송)**
```json
{
  "session_id": "sess_20261222_001",
  "exercise": "squat",
  "timestamp_ms": 1766367600120,
  "frame_index": 42,
  "keypoints": [
    { "name": "left_shoulder", "x": 0.412, "y": 0.285, "z": -0.05, "score": 0.98 },
    { "name": "left_hip", "x": 0.430, "y": 0.540, "z": 0.01, "score": 0.97 },
    { "name": "left_knee", "x": 0.465, "y": 0.720, "z": -0.12, "score": 0.96 }
  ]
}
```

**Server → Client (실시간 교정 피드백 반환)**
```json
{
  "frame_index": 42,
  "is_correct": false,
  "confidence": 0.91,
  "rep_count": 7,
  "phase": "bottom",
  "errors": [
    {
      "code": "KNEE_VALGUS",
      "severity": "high",
      "message": "무릎이 안쪽으로 모였습니다. 발끝 방향으로 벌려주세요.",
      "joint_angles": { "left_knee_deg": 84.2, "back_tilt_deg": 38.5 }
    }
  ]
}
```

### 7.2 주요 REST API 목록
| Method | Endpoint | 설명 |
| :---: | :--- | :--- |
| `POST` | `/api/v1/auth/login` | 사용자 로그인 및 JWT 발급 |
| `POST` | `/api/v1/sessions` | 운동 세션 생성 및 종목 설정 |
| `WS` | `/ws/v1/analyze/{session_id}` | 실시간 관절 좌표 스트리밍 및 자세 피드백 |
| `POST` | `/api/v1/sessions/{session_id}/video` | 운동 녹화 영상 업로드 및 비동기 정밀 분석 요청 |
| `GET` | `/api/v1/sessions/{session_id}/report` | 운동 세션 결과·오류 구간 타임라인 리포트 조회 |
| `GET` | `/api/v1/mlops/models/active` | 현재 서빙 중인 모델 버전 및 메타데이터 조회 |

---

## 8. 비기능 요구사항 (Non-Functional Requirements)

| 항목 | 목표 기준 |
| :--- | :--- |
| **실시간 응답 지연 (Latency)** | 좌표 전송 → 서버 추론 → 클라이언트 피드백 표시까지 **200ms 이내** (서버 추론 30ms 이내) |
| **프레임 처리율** | 모바일 온디바이스 포즈 추출 **최소 15 FPS 이상** (권장 24~30 FPS) |
| **플랫폼 호환성** | Android 10+ / iOS 15+ 동시 지원 |
| **개인정보 및 보안** | 실시간 모드는 원본 영상을 서버로 전송하지 않고 익명화된 관절 좌표만 전송; 업로드 영상은 암호화 저장 및 보관 주기 설정 |
| **모델 배포 무중단** | 신규 모델 배포 시 기존 WebSocket 세션 영향 최소화 (Rolling Update / Canary 배포) |

---

## 9. 개발 로드맵 (Milestones)

### Phase 1: 데이터 파이프라인 & AI Baseline 구축 (1~3주)
- [ ] AI-Hub `dataSetSn=231` 데이터 신청/다운로드 및 JSON 구조 파싱 스크립트 작성
- [ ] MVP 3종(스쿼트, 푸시업, 런지) 관절 인덱스 매핑·정규화·각도 피처 추출 파이프라인 구현
- [ ] LightGBM / XGBoost 모델 학습 및 MLflow 실험 추적 연동 (목표 F1-Score ≥ 0.85)
- [ ] ONNX 포맷 변환 및 추론 속도 벤치마크

### Phase 2: 실시간 백엔드 & 모바일 MVP 연동 (4~6주)
- [ ] FastAPI WebSocket 추론 서버 및 PostgreSQL 기본 스키마 구축
- [ ] Flutter 모바일 앱(카메라 + MediaPipe/ML Kit 포즈 추출 + 스켈레톤 오버레이) 개발
- [ ] 앱 ↔ 서버 실시간 좌표 스트리밍 및 화면 교정 피드백·Rep 카운팅 연동

### Phase 3: 서비스 기능 완성 (7~9주)
- [ ] 음성 교정 피드백(TTS) 및 오류 쿨다운(연속 알림 방지) 로직 적용
- [ ] 녹화 영상 업로드 → Redis/Celery 비동기 분석 → 운동 리포트 대시보드 구현
- [ ] 사용자 인증 및 일/주간 운동 통계 화면 완성

### Phase 4: MLOps 자동화 & 모델 고도화 (10~12주)
- [ ] Docker / Docker Compose 패키징 및 GitHub Actions CI/CD 파이프라인 구축
- [ ] Prometheus + Grafana + Evidently AI 모니터링 대시보드 구성
- [ ] 시계열 딥러닝 모델(LSTM / 1D-CNN / ST-GCN) 학습 및 MLflow 기반 Baseline 모델과 성능 비교·교체
- [ ] 신규 데이터 적재 시 자동 재학습(Prefect/Airflow) 워크플로우 검증

---

## 10. 리스크 및 대응 방안

| 리스크 | 영향도 | 대응 방안 |
| :--- | :---: | :--- |
| **AI-Hub 데이터셋과 모바일 포즈 모델 간 관절 좌표 불일치** | 높음 | 공통 관절 15~17개 표준 매핑 테이블 정의 및 실제 스마트폰 촬영 테스트셋으로 별도 교차 검증 |
| **촬영 각도·조명·헐렁한 옷으로 인한 관절 인식 흔들림** | 높음 | Confidence Score 임계값 필터링 + 이동 평균(Moving Average) / 원 유로 필터(One Euro Filter)로 좌표 떨림 보정 |
| **지나치게 잦은 실시간 오류 피드백으로 인한 UX 저하** | 중간 | 연속 N프레임 이상 동일 오류 지속 시에만 알림 발생 + 알림 간 2~3초 쿨다운 적용 |
| **초기 과도한 운동 종목 범위로 인한 일정 지연** | 높음 | MVP는 스쿼트·푸시업·런지 3종으로 엄격히 제한하고, 파이프라인 검증 완료 후 종목 확장 |

---

## 11. 성공 지표 (KPIs)

- **모델 성능**: MVP 3종 운동 정/오류 분류 **Macro F1-Score 0.85 이상** (고도화 후 0.90 이상)
- **실시간성**: End-to-End 피드백 지연시간 **P95 200ms 이하**
- **카운팅 정확도**: 반복 횟수(Rep) 자동 카운팅 정확도 **95% 이상**
- **MLOps 자동화**: 신규 데이터 반영 후 학습 → 평가 → 모델 등록 → 배포까지 **수동 개입 없는 파이프라인 100% 자동화**
