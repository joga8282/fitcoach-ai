"""
FitCoach AI 한국어 음성 코칭 MP3 에셋 생성기 (edge-tts / gTTS 폴백).
브라우저 speechSynthesis가 동작하지 않는 환경에서도 100% 확실한 오디오 출력을 보장합니다.
"""

import asyncio
from pathlib import Path

VOICE = "ko-KR-SunHiNeural"

PHRASES = {
    "test": "음성 안내 테스트입니다. 좋은 자세로 운동을 시작해 주세요.",
    "start": "자세 분석을 시작합니다.",
    "KNEE_VALGUS": "무릎이 안쪽으로 모였습니다. 발끝 방향으로 벌려주세요.",
    "SPINE_NOT_NEUTRAL": "허리가 굽었거나 과하게 숙여졌습니다. 척추 중립을 유지해 주세요.",
    "HEAD_NOT_FRONT": "고개가 숙여졌습니다. 시선을 정면에 고정해 주세요.",
    "HEAD_NOT_NEUTRAL": "고개가 들리거나 처졌습니다. 시선을 맞춰주세요.",
    "HEEL_LIFT": "발바닥이 들렸습니다. 발 전체로 바닥을 단단히 지지해 주세요.",
    "CHEST_DEPTH_LOW": "가슴을 바닥 가까이 조금 더 내려주세요.",
    "HAND_POSITION_OFF": "손 위치를 가슴 중앙 라인에 맞춰주세요.",
    "ELBOW_ANGLE_OFF": "팔꿈치를 구십 도까지 굽혀주세요.",
    "FRONT_KNEE_ANGLE_OFF": "앞다리 무릎 각도를 구십 도로 맞춰주세요.",
    "BACK_KNEE_ANGLE_OFF": "뒤다리 무릎을 바닥 가까이 내려주세요.",
    "TORSO_EXCESSIVE_LEAN": "상체가 기울어졌습니다. 상체를 곧게 세워주세요.",
    "BACK_EXCESSIVE_TILT": "상체가 너무 앞으로 숙여졌습니다. 가슴을 펴주세요.",
    "SHOULDER_IMBALANCE": "좌우 어깨 높이를 수평으로 맞춰주세요.",
    "KEYPOINTS_MISSING": "전신이 화면에 보이도록 카메라 위치를 조정해 주세요.",
}

for n in range(1, 21):
    PHRASES[f"rep_{n}"] = f"{n}회"


async def generate_with_edge_tts(out_dir: Path) -> None:
    import edge_tts

    for key, text in PHRASES.items():
        target = out_dir / f"{key}.mp3"
        comm = edge_tts.Communicate(text, VOICE, rate="+8%")
        await comm.save(str(target))
        print(f"  [edge-tts] {target.name} ({target.stat().st_size} bytes)")


def generate_with_gtts(out_dir: Path) -> None:
    from gtts import gTTS

    for key, text in PHRASES.items():
        target = out_dir / f"{key}.mp3"
        tts = gTTS(text=text, lang="ko")
        tts.save(str(target))
        print(f"  [gTTS] {target.name} ({target.stat().st_size} bytes)")


def main() -> None:
    out_dir = Path("frontend/audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        asyncio.run(generate_with_edge_tts(out_dir))
    except Exception as exc:
        print(f"edge-tts failed ({exc}); falling back to gTTS...")
        generate_with_gtts(out_dir)
    print(f"Done! Generated {len(PHRASES)} Korean MP3 cues in {out_dir}")


if __name__ == "__main__":
    main()
