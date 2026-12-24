// MediaPipe landmark index -> FitCoach backend standard keypoint name (shared with AI-Hub #231)
const MEDIAPIPE_TO_STANDARD = {
  0: "nose",
  7: "left_ear",
  8: "right_ear",
  11: "left_shoulder",
  12: "right_shoulder",
  13: "left_elbow",
  14: "right_elbow",
  15: "left_wrist",
  16: "right_wrist",
  23: "left_hip",
  24: "right_hip",
  25: "left_knee",
  26: "right_knee",
  27: "left_ankle",
  28: "right_ankle",
  31: "left_foot",
  32: "right_foot",
};

const SKELETON_EDGES = [
  ["left_shoulder", "right_shoulder"],
  ["left_shoulder", "left_elbow"],
  ["left_elbow", "left_wrist"],
  ["right_shoulder", "right_elbow"],
  ["right_elbow", "right_wrist"],
  ["left_shoulder", "left_hip"],
  ["right_shoulder", "right_hip"],
  ["left_hip", "right_hip"],
  ["left_hip", "left_knee"],
  ["left_knee", "left_ankle"],
  ["right_hip", "right_knee"],
  ["right_knee", "right_ankle"],
];

const PHASE_LABELS = {
  standing: "준비 / 시작 자세",
  descending: "내려가는 중",
  bottom: "최저점",
  ascending: "올라오는 중",
  unknown: "인식 대기",
};

const EXERCISE_LABELS = {
  squat: "스쿼트",
  pushup: "푸시업",
  lunge: "런지",
};

const ERROR_LABELS = {
  KNEE_VALGUS: "발과 무릎의 방향 불일치",
  SPINE_NOT_NEUTRAL: "척추 중립 유지 오류",
  HEAD_NOT_FRONT: "고개 정면 시선 이탈",
  HEAD_NOT_NEUTRAL: "고개 젖힘/숙임 오류",
  HEEL_LIFT: "발바닥(뒤꿈치) 지면 고정 오류",
  CHEST_DEPTH_LOW: "가슴 이동(깊이) 부족",
  HAND_POSITION_OFF: "손 위치(가슴 중앙) 이탈",
  ELBOW_ANGLE_OFF: "이완 시 팔꿈치 90도 미달",
  FRONT_KNEE_ANGLE_OFF: "앞다리 무릎 각도 90도 오류",
  BACK_KNEE_ANGLE_OFF: "뒤다리 무릎 각도 90도 오류",
  TORSO_EXCESSIVE_LEAN: "상체 과도한 숙임/젖힘",
  BACK_EXCESSIVE_TILT: "상체 과도한 숙임",
  SHOULDER_IMBALANCE: "좌우 어깨 불균형",
  KEYPOINTS_MISSING: "전신 인식 이탈",
};

const els = {
  enginePill: document.getElementById("enginePill"),
  exerciseSelect: document.getElementById("exerciseSelect"),
  ttsToggle: document.getElementById("ttsToggle"),
  ttsTestBtn: document.getElementById("ttsTestBtn"),
  startCamBtn: document.getElementById("startCamBtn"),
  startDemoBtn: document.getElementById("startDemoBtn"),
  heroCamBtn: document.getElementById("heroCamBtn"),
  heroDemoBtn: document.getElementById("heroDemoBtn"),
  stopBtn: document.getElementById("stopBtn"),
  webcam: document.getElementById("webcam"),
  canvas: document.getElementById("overlay"),
  emptyStage: document.getElementById("emptyStage"),
  wsStatus: document.getElementById("wsStatus"),
  latencyHud: document.getElementById("latencyHud"),
  cueBar: document.getElementById("cueBar"),
  cueMessage: document.getElementById("cueMessage"),
  cueSub: document.getElementById("cueSub"),
  repCount: document.getElementById("repCount"),
  phaseBadge: document.getElementById("phaseBadge"),
  confidenceText: document.getElementById("confidenceText"),
  lblGauge1: document.getElementById("lblGauge1"),
  lblGauge2: document.getElementById("lblGauge2"),
  lblGauge3: document.getElementById("lblGauge3"),
  lblGauge4: document.getElementById("lblGauge4"),
  valLeftKnee: document.getElementById("valLeftKnee"),
  barLeftKnee: document.getElementById("barLeftKnee"),
  valRightKnee: document.getElementById("valRightKnee"),
  barRightKnee: document.getElementById("barRightKnee"),
  valBackTilt: document.getElementById("valBackTilt"),
  barBackTilt: document.getElementById("barBackTilt"),
  valKneeRatio: document.getElementById("valKneeRatio"),
  barKneeRatio: document.getElementById("barKneeRatio"),
  reportPanel: document.getElementById("reportPanel"),
  repTotal: document.getElementById("repTotal"),
  repAccuracy: document.getElementById("repAccuracy"),
  repFrames: document.getElementById("repFrames"),
  repEngine: document.getElementById("repEngine"),
  reportErrors: document.getElementById("reportErrors"),
  // Video tab
  videoFileInput: document.getElementById("videoFileInput"),
  analyzeVideoBtn: document.getElementById("analyzeVideoBtn"),
  videoProgress: document.getElementById("videoProgress"),
  uploadedVideo: document.getElementById("uploadedVideo"),
  timelineSection: document.getElementById("timelineSection"),
  timelineStrip: document.getElementById("timelineStrip"),
  timelineSelectedCue: document.getElementById("timelineSelectedCue"),
  videoReportEmpty: document.getElementById("videoReportEmpty"),
  videoReportBody: document.getElementById("videoReportBody"),
  vRepTotal: document.getElementById("vRepTotal"),
  vRepAccuracy: document.getElementById("vRepAccuracy"),
  vRepFrames: document.getElementById("vRepFrames"),
  vFileName: document.getElementById("vFileName"),
  vReportErrors: document.getElementById("vReportErrors"),
  // History tab
  kpiSessions: document.getElementById("kpiSessions"),
  kpiReps: document.getElementById("kpiReps"),
  kpiAcc: document.getElementById("kpiAcc"),
  kpiDb: document.getElementById("kpiDb"),
  historyTableBody: document.getElementById("historyTableBody"),
  topErrorsList: document.getElementById("topErrorsList"),
  refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
};

const ctx = els.canvas.getContext("2d");

let ws = null;
let sessionId = null;
let frameIndex = 0;
let ttsEnabled = true;
let lastSpokenAt = 0;
let lastRepSpoken = 0;
let lastSendTime = 0;
let runningMode = null;
let demoTimer = null;
let rafId = null;
let mediaStream = null;
let poseLandmarker = null;
let latestFeedback = null;
let selectedVideoFile = null;

// Dedicated HTML5 Audio element — works 100% reliably across Windows Chrome, Android & iOS
// without relying on broken OS speechSynthesis voices.
const coachAudio = new Audio();
coachAudio.preload = "auto";
let isAudioPlaying = false;
coachAudio.addEventListener("ended", () => { isAudioPlaying = false; });
coachAudio.addEventListener("error", () => { isAudioPlaying = false; });

function playClip(clipKey, fallbackText = "", { force = false, minGapMs = 3000 } = {}) {
  if (!ttsEnabled) return Promise.resolve(false);
  const now = Date.now();
  if (!force && now - lastSpokenAt < minGapMs) return Promise.resolve(false);
  if (!force && isAudioPlaying) return Promise.resolve(false);

  lastSpokenAt = now;
  const src = `/static/audio/${clipKey}.mp3`;
  try {
    coachAudio.pause();
    coachAudio.currentTime = 0;
    coachAudio.src = src;
    coachAudio.volume = 1.0;
    isAudioPlaying = true;
    const playPromise = coachAudio.play();
    if (playPromise && typeof playPromise.then === "function") {
      return playPromise
        .then(() => true)
        .catch((err) => {
          isAudioPlaying = false;
          console.warn("HTML5 audio playback failed:", err);
          if (fallbackText && "speechSynthesis" in window) {
            const u = new SpeechSynthesisUtterance(fallbackText);
            u.lang = "ko-KR";
            window.speechSynthesis.speak(u);
          }
          return false;
        });
    }
    return Promise.resolve(true);
  } catch (err) {
    isAudioPlaying = false;
    console.warn("Audio clip error:", err);
    return Promise.resolve(false);
  }
}

function unlockAudioOnGesture(clipKey = "start") {
  return playClip(clipKey, "", { force: true, minGapMs: 0 });
}

// --- Navigation Tabs ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("tab-live").classList.toggle("hidden", target !== "live");
    document.getElementById("tab-video").classList.toggle("hidden", target !== "video");
    document.getElementById("tab-history").classList.toggle("hidden", target !== "history");
    if (target === "history") {
      loadHistoryDashboard();
    }
  });
});

async function fetchActiveModel() {
  const ex = els.exerciseSelect.value;
  updateGaugeLabelsForExercise(ex);
  try {
    const res = await fetch(`/api/v1/mlops/models/active?exercise=${encodeURIComponent(ex)}`);
    const data = await res.json();
    const isSuper = data.model_type === "super_ensemble_2dcnn_bigru_lgbm_onnx";
    const is2D = isSuper || data.model_type === "hybrid_lgbm_2dcnn_onnx";
    const isHybrid = is2D || data.model_type === "hybrid_lgbm_1dcnn_onnx";
    const isMulti = isHybrid || data.model_type === "multilabel_lightgbm_onnx";
    const f1Pct = ((data.summary_metrics?.mean_val_clip_f1 || 0) * 100).toFixed(1);
    const engineTag = isSuper ? "슈퍼 앙상블" : is2D ? "2D-CNN 앙상블" : isHybrid ? "1D-CNN 앙상블" : "AI-Hub #231 ONNX";
    const label = isMulti
      ? `${engineTag} · ${data.aihub_exercise_name || ex} (${data.conditions?.length || 4}조건 · F1 ${f1Pct}%)`
      : data.engine === "onnx"
        ? `ONNX v${data.model_version}`
        : "규칙 엔진 (Fallback)";
    els.enginePill.textContent = label;
    els.cueSub.textContent = data.loaded
      ? `활성 모델: ${data.aihub_exercise_name || ex} · 버전 ${data.model_version}`
      : "ONNX 모델 미로드 — 기본 규칙 엔진 동작";
  } catch {
    els.enginePill.textContent = "서버 연결 필요";
  }
}

function updateGaugeLabelsForExercise(ex) {
  if (ex === "pushup") {
    els.lblGauge1.textContent = "왼쪽 팔꿈치 각도";
    els.lblGauge2.textContent = "오른쪽 팔꿈치 각도";
    els.lblGauge3.textContent = "몸통 일직선 각도 (160° 이상 권장)";
    els.lblGauge4.textContent = "손-어깨 수직 거리 (깊이)";
  } else if (ex === "lunge") {
    els.lblGauge1.textContent = "왼쪽(앞/뒤) 무릎 각도";
    els.lblGauge2.textContent = "오른쪽(앞/뒤) 무릎 각도";
    els.lblGauge3.textContent = "상체 기울기 (45° 이하 권장)";
    els.lblGauge4.textContent = "무릎 / 골반 정렬 비율";
  } else {
    els.lblGauge1.textContent = "왼쪽 무릎 각도";
    els.lblGauge2.textContent = "오른쪽 무릎 각도";
    els.lblGauge3.textContent = "상체 기울기 (45° 이하 권장)";
    els.lblGauge4.textContent = "무릎 / 골반 너비 비율 (0.78 이상 권장)";
  }
}

function speakFeedback(errorCode, message) {
  playClip(errorCode, message, { force: false, minGapMs: 3200 });
}

function setRunningUI(active) {
  els.emptyStage.classList.toggle("hidden", active);
  els.stopBtn.classList.toggle("hidden", !active);
  els.startCamBtn.disabled = active;
  els.startDemoBtn.disabled = active;
  els.exerciseSelect.disabled = active;
  if (active) {
    els.reportPanel.classList.add("hidden");
  }
}

async function openSessionWebSocket() {
  const exercise = els.exerciseSelect.value;
  const res = await fetch("/api/v1/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: "web_user", exercise, source: "realtime" }),
  });
  const session = await res.json();
  sessionId = session.session_id;
  frameIndex = 0;

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const wsUrl = `${proto}://${location.host}${session.ws_url}`;

  return new Promise((resolve, reject) => {
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      els.wsStatus.textContent = `연결됨 · ${sessionId}`;
      resolve();
    };
    ws.onerror = (err) => {
      els.wsStatus.textContent = "WebSocket 오류";
      reject(err);
    };
    ws.onclose = () => {
      els.wsStatus.textContent = "연결 종료";
    };
    ws.onmessage = (event) => {
      const rtt = Math.round(performance.now() - lastSendTime);
      els.latencyHud.textContent = `지연: ${rtt} ms`;
      const fb = JSON.parse(event.data);
      latestFeedback = fb;
      renderFeedback(fb);
    };
  });
}

function sendKeypoints(keypoints, aspectRatio = 1.0) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  frameIndex += 1;
  lastSendTime = performance.now();
  ws.send(
    JSON.stringify({
      session_id: sessionId,
      exercise: els.exerciseSelect.value,
      timestamp_ms: Date.now(),
      frame_index: frameIndex,
      aspect_ratio: aspectRatio,
      keypoints,
    })
  );
}

function updateGauge(valEl, barEl, value, suffix, percent, isWarn) {
  valEl.textContent = `${value}${suffix}`;
  barEl.style.width = `${Math.max(4, Math.min(100, percent))}%`;
  barEl.classList.toggle("warn", Boolean(isWarn));
  barEl.classList.toggle("good", !isWarn);
}

function renderFeedback(fb) {
  const reps = fb.rep_count ?? 0;
  els.repCount.textContent = String(reps);
  if (reps > lastRepSpoken) {
    lastRepSpoken = reps;
    const clipKey = reps <= 20 ? `rep_${reps}` : "rep_20";
    playClip(clipKey, `${reps}회`, { force: true, minGapMs: 600 });
  }
  els.phaseBadge.textContent = PHASE_LABELS[fb.phase] || fb.phase;
  els.confidenceText.textContent = `신뢰도 ${Math.round((fb.confidence || 0) * 100)}% · ${fb.engine.toUpperCase()}`;

  const a = fb.joint_angles || {};
  const ex = els.exerciseSelect.value;
  if (ex === "pushup") {
    if (typeof a.left_elbow_deg === "number") {
      updateGauge(els.valLeftKnee, els.barLeftKnee, a.left_elbow_deg.toFixed(1), "°", (a.left_elbow_deg / 180) * 100, false);
    }
    if (typeof a.right_elbow_deg === "number") {
      updateGauge(els.valRightKnee, els.barRightKnee, a.right_elbow_deg.toFixed(1), "°", (a.right_elbow_deg / 180) * 100, false);
    }
    if (typeof a.body_line_deg === "number") {
      updateGauge(els.valBackTilt, els.barBackTilt, a.body_line_deg.toFixed(1), "°", (a.body_line_deg / 180) * 100, a.body_line_deg < 155);
    }
    if (typeof a.wrist_shoulder_y_diff === "number") {
      updateGauge(els.valKneeRatio, els.barKneeRatio, a.wrist_shoulder_y_diff.toFixed(2), "", Math.min(100, Math.abs(a.wrist_shoulder_y_diff) * 120), false);
    }
  } else {
    if (typeof a.left_knee_deg === "number") {
      updateGauge(els.valLeftKnee, els.barLeftKnee, a.left_knee_deg.toFixed(1), "°", (a.left_knee_deg / 180) * 100, false);
    }
    if (typeof a.right_knee_deg === "number") {
      updateGauge(els.valRightKnee, els.barRightKnee, a.right_knee_deg.toFixed(1), "°", (a.right_knee_deg / 180) * 100, false);
    }
    if (typeof a.back_tilt_deg === "number") {
      updateGauge(els.valBackTilt, els.barBackTilt, a.back_tilt_deg.toFixed(1), "°", (a.back_tilt_deg / 90) * 100, a.back_tilt_deg > 45);
    }
    if (typeof a.knee_hip_width_ratio === "number") {
      updateGauge(els.valKneeRatio, els.barKneeRatio, a.knee_hip_width_ratio.toFixed(2), "", (a.knee_hip_width_ratio / 1.4) * 100, a.knee_hip_width_ratio < 0.78);
    }
  }

  els.cueBar.classList.remove("is-good", "is-error");
  if (fb.errors && fb.errors.length > 0) {
    const primary = fb.errors[0];
    els.cueBar.classList.add("is-error");
    els.cueMessage.textContent = primary.message;
    els.cueSub.textContent = `감지된 오류: ${ERROR_LABELS[primary.code] || primary.code}`;
    speakFeedback(primary.code, primary.message);
  } else if (fb.is_correct) {
    els.cueBar.classList.add("is-good");
    els.cueMessage.textContent = "좋은 자세입니다! 리듬을 유지하세요.";
    els.cueSub.textContent = `단계: ${PHASE_LABELS[fb.phase] || fb.phase} · 프레임 #${fb.frame_index}`;
  } else {
    els.cueBar.classList.add("is-error");
    els.cueMessage.textContent = "자세 정렬을 다시 확인해 주세요.";
    els.cueSub.textContent = `AI 판정: 자세 불균형 감지 (프레임 #${fb.frame_index})`;
  }
}

function drawSkeleton(keypoints, isMirrored, showGridBg) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (showGridBg) {
    ctx.fillStyle = "#161e2e";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 48) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y < h; y += 48) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
  }

  const map = {};
  for (const kp of keypoints) {
    if (kp.score < 0.3) continue;
    map[kp.name] = { x: (isMirrored ? 1 - kp.x : kp.x) * w, y: kp.y * h };
  }

  const isErr = latestFeedback && (!latestFeedback.is_correct || (latestFeedback.errors && latestFeedback.errors.length > 0));
  const strokeColor = isErr ? "#f87171" : "#2dd4bf";

  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";

  for (const [a, b] of SKELETON_EDGES) {
    if (map[a] && map[b]) {
      ctx.beginPath();
      ctx.moveTo(map[a].x, map[a].y);
      ctx.lineTo(map[b].x, map[b].y);
      ctx.stroke();
    }
  }

  for (const pt of Object.values(map)) {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = strokeColor;
    ctx.stroke();
  }
}

async function initMediaPipe() {
  if (poseLandmarker) return poseLandmarker;
  const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs");
  const filesetResolver = await vision.FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
  );
  poseLandmarker = await vision.PoseLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
  });
  return poseLandmarker;
}

function landmarksToKeypoints(lm) {
  return Object.entries(MEDIAPIPE_TO_STANDARD).map(([idx, name]) => {
    const p = lm[Number(idx)];
    return { name, x: p.x, y: p.y, z: p.z || 0, score: p.visibility ?? 0.9 };
  });
}

async function startCameraMode() {
  // Unlock HTML5 Audio synchronously inside user click gesture
  unlockAudioOnGesture("start");
  lastRepSpoken = 0;
  try {
    setRunningUI(true);
    runningMode = "camera";
    els.cueMessage.textContent = "MediaPipe 포즈 모델을 불러오는 중...";
    await openSessionWebSocket();
    await initMediaPipe();

    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    els.webcam.srcObject = mediaStream;
    els.webcam.classList.remove("hidden");
    await els.webcam.play();

    // Match canvas resolution 1:1 with real webcam video so skeleton aligns accurately
    if (els.webcam.videoWidth > 0 && els.webcam.videoHeight > 0) {
      els.canvas.width = els.webcam.videoWidth;
      els.canvas.height = els.webcam.videoHeight;
    }

    let lastSent = 0;
    const loop = (now) => {
      if (runningMode !== "camera") return;
      if (els.webcam.readyState >= 2) {
        if (els.webcam.videoWidth > 0 && els.canvas.width !== els.webcam.videoWidth) {
          els.canvas.width = els.webcam.videoWidth;
          els.canvas.height = els.webcam.videoHeight;
        }
        const result = poseLandmarker.detectForVideo(els.webcam, now);
        if (result.landmarks && result.landmarks.length > 0) {
          const keypoints = landmarksToKeypoints(result.landmarks[0]);
          drawSkeleton(keypoints, true, false);
          if (now - lastSent > 65) {
            lastSent = now;
            const ar =
              els.webcam.videoWidth && els.webcam.videoHeight
                ? els.webcam.videoWidth / els.webcam.videoHeight
                : 1.0;
            sendKeypoints(keypoints, ar);
          }
        }
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    els.cueBar.classList.add("is-error");
    els.cueMessage.textContent = "카메라 또는 MediaPipe 로드에 실패했습니다. '데모 시뮬레이션'으로 먼저 테스트해 보세요.";
    els.cueSub.textContent = String(err.message || err);
    await stopSession(false);
  }
}

function buildDemoKeypoints(tick, exercise) {
  const cycle = Math.floor(tick / 40);
  const progress = (tick % 40) / 40;
  const bend = Math.sin(progress * Math.PI);

  if (exercise === "pushup") {
    const hipSag = cycle % 3 === 2 && bend > 0.4 ? 0.09 : 0.0;
    const shY = 0.44 + 0.16 * bend;
    const hipY = 0.56 + 0.08 * bend + hipSag;
    const elY = 0.60 + 0.04 * bend;
    return [
      { name: "nose", x: 0.21, y: shY - 0.03, score: 0.99 },
      { name: "left_ear", x: 0.24, y: shY - 0.05, score: 0.99 },
      { name: "right_ear", x: 0.24, y: shY - 0.05, score: 0.99 },
      { name: "left_shoulder", x: 0.30, y: shY, score: 0.99 },
      { name: "right_shoulder", x: 0.31, y: shY + 0.01, score: 0.99 },
      { name: "left_elbow", x: 0.30 + 0.09 * bend, y: elY, score: 0.99 },
      { name: "right_elbow", x: 0.31 + 0.09 * bend, y: elY + 0.01, score: 0.99 },
      { name: "left_wrist", x: 0.30, y: 0.78, score: 0.99 },
      { name: "right_wrist", x: 0.31, y: 0.78, score: 0.99 },
      { name: "left_hip", x: 0.54, y: hipY, score: 0.99 },
      { name: "right_hip", x: 0.55, y: hipY + 0.01, score: 0.99 },
      { name: "left_knee", x: 0.70, y: 0.67 + 0.03 * bend, score: 0.99 },
      { name: "right_knee", x: 0.71, y: 0.67 + 0.03 * bend, score: 0.99 },
      { name: "left_ankle", x: 0.84, y: 0.76, score: 0.99 },
      { name: "right_ankle", x: 0.85, y: 0.76, score: 0.99 },
      { name: "left_foot", x: 0.84, y: 0.80, score: 0.99 },
      { name: "right_foot", x: 0.85, y: 0.80, score: 0.99 },
    ];
  }

  if (exercise === "lunge") {
    const hipY = 0.46 + 0.16 * bend;
    const shY = hipY - 0.27;
    const torsoLean = cycle % 3 === 2 && bend > 0.4 ? 0.12 : 0.01;
    return [
      { name: "nose", x: 0.50 + torsoLean, y: shY - 0.09, score: 0.99 },
      { name: "left_ear", x: 0.48 + torsoLean, y: shY - 0.09, score: 0.99 },
      { name: "right_ear", x: 0.52 + torsoLean, y: shY - 0.09, score: 0.99 },
      { name: "left_shoulder", x: 0.46 + torsoLean, y: shY, score: 0.99 },
      { name: "right_shoulder", x: 0.54 + torsoLean, y: shY, score: 0.99 },
      { name: "left_hip", x: 0.46, y: hipY, score: 0.99 },
      { name: "right_hip", x: 0.54, y: hipY, score: 0.99 },
      { name: "left_knee", x: 0.34 - 0.04 * bend, y: 0.66 - 0.02 * bend, score: 0.99 },
      { name: "right_knee", x: 0.63 + 0.02 * bend, y: 0.69 + 0.14 * bend, score: 0.99 },
      { name: "left_ankle", x: 0.31, y: 0.89, score: 0.99 },
      { name: "right_ankle", x: 0.74, y: 0.88, score: 0.99 },
      { name: "left_foot", x: 0.27, y: 0.91, score: 0.99 },
      { name: "right_foot", x: 0.77, y: 0.91, score: 0.99 },
    ];
  }

  const simulateValgus = cycle % 3 === 2 && bend > 0.45;
  const hipHalfW = 0.085;
  const kneeHalfW = simulateValgus ? hipHalfW * 0.58 : hipHalfW * 1.05;
  const hipY = 0.48 + 0.16 * bend;
  const kneeY = 0.69 - 0.03 * bend;
  const kneeXShift = 0.07 * bend;
  const hipXShift = -0.05 * bend;
  const shY = hipY - 0.28 + 0.04 * bend;

  return [
    { name: "nose", x: 0.50 + hipXShift + 0.03 * bend, y: shY - 0.09, score: 0.99 },
    { name: "left_ear", x: 0.50 + hipXShift + 0.03 * bend - 0.03, y: shY - 0.09, score: 0.99 },
    { name: "right_ear", x: 0.50 + hipXShift + 0.03 * bend + 0.03, y: shY - 0.09, score: 0.99 },
    { name: "left_shoulder", x: 0.50 + hipXShift + 0.03 * bend - 0.10, y: shY, score: 0.99 },
    { name: "right_shoulder", x: 0.50 + hipXShift + 0.03 * bend + 0.10, y: shY, score: 0.99 },
    { name: "left_hip", x: 0.50 + hipXShift - hipHalfW, y: hipY, score: 0.99 },
    { name: "right_hip", x: 0.50 + hipXShift + hipHalfW, y: hipY, score: 0.99 },
    { name: "left_knee", x: 0.50 + kneeXShift - kneeHalfW, y: kneeY, score: 0.99 },
    { name: "right_knee", x: 0.50 + kneeXShift + kneeHalfW, y: kneeY, score: 0.99 },
    { name: "left_ankle", x: 0.50 - hipHalfW, y: 0.89, score: 0.99 },
    { name: "right_ankle", x: 0.50 + hipHalfW, y: 0.89, score: 0.99 },
    { name: "left_foot", x: 0.50 - hipHalfW - 0.02, y: 0.92, score: 0.99 },
    { name: "right_foot", x: 0.50 + hipHalfW + 0.02, y: 0.92, score: 0.99 },
  ];
}

async function startDemoMode() {
  unlockAudioOnGesture("start");
  lastRepSpoken = 0;
  els.canvas.width = 960;
  els.canvas.height = 600;
  setRunningUI(true);
  runningMode = "demo";
  els.webcam.classList.add("hidden");
  await openSessionWebSocket();

  let tick = 0;
  demoTimer = setInterval(() => {
    if (runningMode !== "demo") return;
    const keypoints = buildDemoKeypoints(tick, els.exerciseSelect.value);
    drawSkeleton(keypoints, false, true);
    sendKeypoints(keypoints, 1.0);
    tick += 1;
  }, 85);
}

function renderErrorList(ulEl, errorCounts) {
  ulEl.innerHTML = "";
  const entries = Object.entries(errorCounts || {});
  if (entries.length === 0) {
    const li = document.createElement("li");
    li.style.background = "#ccfbf1";
    li.style.color = "#115e59";
    li.textContent = "감지된 주요 자세 오류가 없습니다.";
    ulEl.appendChild(li);
    return;
  }
  for (const [code, count] of entries) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${ERROR_LABELS[code] || code}</span><span>${count} 프레임</span>`;
    ulEl.appendChild(li);
  }
}

async function stopSession(fetchReport = true) {
  runningMode = null;
  if (demoTimer) { clearInterval(demoTimer); demoTimer = null; }
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  if (mediaStream) { mediaStream.getTracks().forEach((t) => t.stop()); mediaStream = null; }
  els.webcam.classList.add("hidden");
  if (ws) { ws.close(); ws = null; }
  setRunningUI(false);

  if (fetchReport && sessionId) {
    try {
      const res = await fetch(`/api/v1/sessions/${sessionId}/report`);
      if (res.ok) {
        const rep = await res.json();
        els.repTotal.textContent = `${rep.rep_count}회`;
        els.repAccuracy.textContent = `${Math.round(rep.correct_ratio * 100)}%`;
        els.repFrames.textContent = String(rep.total_frames);
        els.repEngine.textContent = rep.model_engine.toUpperCase();
        renderErrorList(els.reportErrors, rep.error_counts);
        els.reportPanel.classList.remove("hidden");
      }
    } catch (err) {
      console.error("Failed to fetch session report", err);
    }
  }
}

// --- TAB 2: Recorded Video Upload & Timeline Analysis ---
els.videoFileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  selectedVideoFile = file;
  els.uploadedVideo.src = URL.createObjectURL(file);
  els.uploadedVideo.classList.remove("hidden");
  els.analyzeVideoBtn.disabled = false;
  els.videoProgress.textContent = `선택됨: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
});

async function analyzeUploadedVideo() {
  if (!selectedVideoFile) return;
  els.analyzeVideoBtn.disabled = true;
  const exercise = els.exerciseSelect.value;

  try {
    els.videoProgress.textContent = "1/3. 세션 생성 및 영상 파일 업로드 중...";
    const sessRes = await fetch("/api/v1/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: "web_user", exercise, source: "video_upload" }),
    });
    const sess = await sessRes.json();

    const fd = new FormData();
    fd.append("file", selectedVideoFile);
    const upRes = await fetch(`/api/v1/sessions/${sess.session_id}/video`, { method: "POST", body: fd });
    const upData = await upRes.json();

    els.videoProgress.textContent = "2/3. MediaPipe로 영상 프레임 관절 좌표 추출 중...";
    await initMediaPipe();

    const vid = els.uploadedVideo;
    if (isNaN(vid.duration) || vid.duration === 0) {
      await new Promise((r) => (vid.onloadedmetadata = r));
    }
    const duration = Math.min(vid.duration, 60); // analyze up to 60s smoothly
    const sampleStep = 0.25; // 4 FPS frame sampling for quick full-video timeline
    const frames = [];
    let idx = 0;

    for (let t = 0; t <= duration; t += sampleStep) {
      vid.currentTime = t;
      await new Promise((r) => (vid.onseeked = r));
      const tsMs = Math.round(t * 1000) + 1;
      const result = poseLandmarker.detectForVideo(vid, performance.now());
      if (result.landmarks && result.landmarks.length > 0) {
        idx += 1;
        const vidAr = vid.videoWidth && vid.videoHeight ? vid.videoWidth / vid.videoHeight : 1.0;
        frames.push({
          frame_index: idx,
          timestamp_ms: tsMs,
          exercise,
          aspect_ratio: vidAr,
          keypoints: landmarksToKeypoints(result.landmarks[0]),
        });
      }
      els.videoProgress.textContent = `2/3. 관절 추출 진행 중... (${Math.min(100, Math.round((t / duration) * 100))}%)`;
    }

    if (frames.length === 0) {
      throw new Error("영상에서 전신 관절이 인식되지 않았습니다. 전신이 잘 보이는 영상을 사용해 주세요.");
    }

    els.videoProgress.textContent = `3/3. AI-Hub ONNX 모델로 ${frames.length}개 프레임 분석 중...`;
    const batchRes = await fetch(`/api/v1/sessions/${sess.session_id}/analyze-batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        exercise,
        video_filename: upData.video_filename,
        frames,
      }),
    });
    const report = await batchRes.json();

    els.videoReportEmpty.classList.add("hidden");
    els.videoReportBody.classList.remove("hidden");
    els.vRepTotal.textContent = `${report.rep_count}회`;
    els.vRepAccuracy.textContent = `${Math.round(report.correct_ratio * 100)}%`;
    els.vRepFrames.textContent = String(report.total_frames);
    els.vFileName.textContent = report.video_filename || selectedVideoFile.name;
    renderErrorList(els.vReportErrors, report.error_counts);

    // Render clickable frame timeline bar
    els.timelineStrip.innerHTML = "";
    for (const item of report.timeline || []) {
      const seg = document.createElement("button");
      seg.type = "button";
      seg.className = `tl-seg ${item.is_correct ? "ok" : "err"}`;
      const sec = (item.timestamp_ms / 1000).toFixed(1);
      seg.title = `${sec}초 · ${item.primary_message}`;
      seg.addEventListener("click", () => {
        vid.currentTime = item.timestamp_ms / 1000;
        els.timelineSelectedCue.textContent = `[${sec}초] ${item.primary_message}`;
      });
      els.timelineStrip.appendChild(seg);
    }
    els.timelineSection.classList.remove("hidden");
    els.videoProgress.textContent = `분석 완료! (${report.total_frames} 프레임 · DB 저장 완료)`;
  } catch (err) {
    console.error(err);
    els.videoProgress.textContent = `오류: ${err.message || err}`;
  } finally {
    els.analyzeVideoBtn.disabled = false;
  }
}

// --- TAB 3: History Dashboard ---
async function loadHistoryDashboard() {
  try {
    const [sumRes, listRes] = await Promise.all([
      fetch("/api/v1/dashboard/summary"),
      fetch("/api/v1/sessions?limit=25"),
    ]);
    const summary = await sumRes.json();
    const sessions = await listRes.json();

    els.kpiSessions.textContent = String(summary.total_sessions ?? 0);
    els.kpiReps.textContent = `${summary.total_reps ?? 0}회`;
    els.kpiAcc.textContent = `${Math.round((summary.avg_correct_ratio || 0) * 100)}%`;
    els.kpiDb.textContent = (summary.db_backend || "sqlite").toUpperCase();

    renderErrorList(els.topErrorsList, summary.top_errors);

    els.historyTableBody.innerHTML = "";
    if (!sessions || sessions.length === 0) {
      els.historyTableBody.innerHTML = `<tr><td colspan="6" style="color: var(--muted);">아직 저장된 운동 기록이 없습니다.</td></tr>`;
      return;
    }
    for (const s of sessions) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${s.session_id}</code></td>
        <td><strong>${EXERCISE_LABELS[s.exercise] || s.exercise}</strong></td>
        <td><span class="badge-src">${s.source === "video_upload" ? "영상 업로드" : "실시간"}</span></td>
        <td>${s.rep_count}회</td>
        <td>${Math.round((s.correct_ratio || 0) * 100)}%</td>
        <td>${s.total_frames}</td>
      `;
      els.historyTableBody.appendChild(tr);
    }
  } catch (err) {
    console.error("Failed to load history dashboard", err);
  }
}

els.exerciseSelect.addEventListener("change", fetchActiveModel);
els.ttsToggle.addEventListener("click", () => {
  ttsEnabled = !ttsEnabled;
  els.ttsToggle.textContent = ttsEnabled ? "음성 안내 켜짐" : "음성 안내 꺼짐";
  if (ttsEnabled) {
    unlockAudioOnGesture("start");
  }
});
els.ttsTestBtn.addEventListener("click", async () => {
  ttsEnabled = true;
  els.ttsToggle.textContent = "음성 안내 켜짐";
  els.cueSub.textContent = "한국어 MP3 음성 테스트 재생 중...";
  const ok = await unlockAudioOnGesture("test");
  els.cueSub.textContent = ok
    ? "음성 테스트 재생 성공! (소리가 안 들리면 PC/브라우저 탭 음소거를 확인해 주세요)"
    : "브라우저가 오디오 재생을 차단했습니다. 페이지를 한 번 클릭한 뒤 다시 눌러주세요.";
});
els.startCamBtn.addEventListener("click", startCameraMode);
els.heroCamBtn.addEventListener("click", startCameraMode);
els.startDemoBtn.addEventListener("click", startDemoMode);
els.heroDemoBtn.addEventListener("click", startDemoMode);
els.stopBtn.addEventListener("click", () => stopSession(true));
els.analyzeVideoBtn.addEventListener("click", analyzeUploadedVideo);
els.refreshHistoryBtn.addEventListener("click", loadHistoryDashboard);

fetchActiveModel();
