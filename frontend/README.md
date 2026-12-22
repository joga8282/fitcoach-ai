# Frontend / Mobile Client

Phase 2에서 모바일 클라이언트를 배치하는 디렉토리입니다.

## 선택 옵션
1. **Flutter (Android / iOS 동시 지원 — 추천)**
   ```powershell
   flutter create --org com.fitcoach mobile
   ```
   - 권장 패키지: `camera`, `google_mlkit_pose_detection`, `web_socket_channel`, `flutter_tts`
2. **모바일 웹 프로토타입 (Next.js + MediaPipe Web — 빠른 테스트용)**
   ```powershell
   npx create-next-app@latest web --ts --tailwind
   ```
   - 별도 앱 설치 없이 Android Chrome / iPhone Safari에서 바로 카메라 → WebSocket(`ws://<PC-IP>:8000/ws/v1/analyze/{session_id}`) 테스트 가능
