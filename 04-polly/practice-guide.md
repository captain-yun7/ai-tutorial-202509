# 1. 필요한 패키지 설치

```py
# 가상환경 활성화 (이전에 생성한 환경)
source venv/bin/activate

# 음성 재생을 위한 패키지 설치
pip install pygame

# 선택사항: 고급 오디오 처리
pip install pydub
```

# 2. 오디오 재생 환경 확인

```py
# 오디오 시스템 테스트
import pygame
import sys

def test_audio_system():
    """오디오 시스템 작동 확인"""
    try:
        pygame.mixer.init()
        print("✅ 오디오 시스템 정상 작동")
        return True
    except Exception as e:
        print(f"❌ 오디오 시스템 오류: {e}")
        print("💡 파일 저장 방식을 사용하세요")
        return False

# 테스트 실행
if __name__ == "__main__":
    test_audio_system()
```