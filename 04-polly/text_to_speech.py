import boto3
import pygame
import io
from datetime import datetime

# Polly 클라이언트 생성
polly = boto3.client('polly', region_name='us-east-1')

def text_to_speech(text, voice_id='Seoyeon', language_code='ko-KR', output_format='mp3'):
    """텍스트를 음성으로 변환"""

    try:
        response = polly.synthesize_speech(
            Text=text,
            OutputFormat=output_format,
            VoiceId=voice_id,
            LanguageCode=language_code
        )

        # 오디오 스트림 읽기
        audio_data = response['AudioStream'].read()

        return {
            'audio_data': audio_data,
            'content_type': response['ContentType'],
            'request_characters': response['RequestCharacters']
        }

    except Exception as e:
        print(f"❌ 음성 생성 오류: {e}")
        return None

def save_audio_file(audio_data, filename=None):
    """음성 데이터를 파일로 저장"""

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"polly_output_{timestamp}.mp3"

    try:
        with open(filename, 'wb') as f:
            f.write(audio_data)

        print(f"🎵 음성 파일 저장됨: {filename}")
        return filename

    except Exception as e:
        print(f"❌ 파일 저장 오류: {e}")
        return None

def play_audio_from_memory(audio_data):
    """메모리에서 직접 음성 재생"""

    try:
        pygame.mixer.init()

        # BytesIO를 사용해서 메모리에서 직접 재생
        audio_buffer = io.BytesIO(audio_data)
        pygame.mixer.music.load(audio_buffer)
        pygame.mixer.music.play()

        print("🔊 음성 재생 중...")

        # 재생이 끝날 때까지 대기
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

        print("✅ 재생 완료")

    except Exception as e:
        print(f"❌ 재생 오류: {e}")
        print("💡 파일을 저장해서 직접 재생해보세요")

# 기본 테스트
def basic_tts_test():
    """기본 TTS 테스트"""

    test_text = "안녕하세요! Amazon Polly 텍스트 투 스피치 서비스를 테스트하고 있습니다."

    print("🎤 음성 생성 중...")
    result = text_to_speech(test_text)

    if result:
        print(f"📊 생성된 문자 수: {result['request_characters']}자")
        print(f"📄 콘텐츠 타입: {result['content_type']}")

        # 파일 저장
        filename = save_audio_file(result['audio_data'])

        # 재생 시도
        play_audio_from_memory(result['audio_data'])

        return filename

    return None

def voice_comparison_test():
    """다양한 목소리 비교 테스트"""

    # 테스트할 목소리들
    voices = {
        'ko-KR': {
            'Seoyeon': '한국어 여성'
        },
        'en-US': {
            'Joanna': '영어 여성 (표준)',
            'Matthew': '영어 남성 (표준)',
            'Amy': '영어 여성 (뉴럴)',
            'Kevin': '영어 남성 (뉴럴)'
        },
        'ja-JP': {
            'Mizuki': '일본어 여성',
            'Takumi': '일본어 남성'
        }
    }

    # 언어별 테스트 텍스트
    test_texts = {
        'ko-KR': "안녕하세요! 저는 Amazon Polly입니다.",
        'en-US': "Hello! I am Amazon Polly, your text-to-speech service.",
        'ja-JP': "こんにちは！私はAmazon Pollyです。"
    }

    print("🎭 다양한 목소리 테스트")
    print("=" * 50)

    for lang_code, voice_dict in voices.items():
        text = test_texts[lang_code]
        print(f"\\n🌍 언어: {lang_code}")
        print(f"📝 텍스트: {text}")
        print("-" * 30)

        for voice_id, voice_name in voice_dict.items():
            print(f"🎤 {voice_name} ({voice_id}) 생성 중...")

            result = text_to_speech(text, voice_id, lang_code)

            if result:
                filename = f"voice_test_{voice_id}.mp3"
                save_audio_file(result['audio_data'], filename)
                print(f"   ✅ 저장됨: {filename}")

                # 각 음성을 순차적으로 재생
                play_audio_from_memory(result['audio_data'])

            print()

def ssml_synthesis(ssml_text, voice_id='Seoyeon', language_code='ko-KR'):
    """SSML을 사용한 고급 음성 합성"""

    try:
        response = polly.synthesize_speech(
            Text=ssml_text,
            TextType='ssml',  # SSML 형식 지정
            OutputFormat='mp3',
            VoiceId=voice_id,
            LanguageCode=language_code
        )

        return response['AudioStream'].read()

    except Exception as e:
        print(f"❌ SSML 음성 생성 오류: {e}")
        return None

def ssml_examples_test():
    """SSML 예제들 테스트"""

    ssml_examples = [
        {
            'name': '기본 일시정지',
            'ssml': '''<speak>
                안녕하세요! <break time="1s"/>
                저는 Amazon Polly입니다. <break time="2s"/>
                텍스트를 음성으로 변환해드립니다.
            </speak>'''
        },
        {
            'name': '속도와 볼륨 조절',
            'ssml': '''<speak>
                <prosody rate="slow" volume="loud">
                    천천히 크게 말씀드립니다.
                </prosody>
                <break time="1s"/>
                <prosody rate="fast" volume="soft">
                    빠르게 작게 말씀드립니다.
                </prosody>
            </speak>'''
        },
        {
            'name': '톤과 피치 조절',
            'ssml': '''<speak>
                <prosody pitch="high">
                    높은 톤으로 말씀드립니다.
                </prosody>
                <break time="1s"/>
                <prosody pitch="low">
                    낮은 톤으로 말씀드립니다.
                </prosody>
            </speak>'''
        },
        {
            'name': '강조와 감정',
            'ssml': '''<speak>
                이것은 <emphasis level="strong">매우 중요한</emphasis> 내용입니다.
                <break time="1s"/>
                <amazon:emotion name="excited" intensity="medium">
                    정말 신나는 소식이에요!
                </amazon:emotion>
            </speak>'''
        }
    ]

    print("🎭 SSML 고급 기능 테스트")
    print("=" * 50)

    for i, example in enumerate(ssml_examples, 1):
        print(f"\\n{i}. {example['name']}")
        print(f"SSML: {example['ssml']}")

        audio_data = ssml_synthesis(example['ssml'])

        if audio_data:
            filename = f"ssml_example_{i}.mp3"
            save_audio_file(audio_data, filename)
            play_audio_from_memory(audio_data)

        print("-" * 30)

def news_reader(articles, voice_id='Seoyeon'):
    """뉴스 기사를 음성으로 읽어주는 시스템"""

    print("📰 뉴스 리더 시작")
    print("=" * 40)

    for i, article in enumerate(articles, 1):
        print(f"\\n📄 기사 {i}: {article['title']}")

        # SSML로 뉴스 형식 구성
        ssml_text = f'''<speak>
            <prosody rate="medium" volume="medium">
                <emphasis level="strong">뉴스 {i}번</emphasis>
                <break time="1s"/>
                {article['title']}
                <break time="1.5s"/>
                {article['content']}
                <break time="2s"/>
            </prosody>
        </speak>'''

        audio_data = ssml_synthesis(ssml_text, voice_id)

        if audio_data:
            filename = f"news_{i}.mp3"
            save_audio_file(audio_data, filename)

            # 사용자에게 재생 여부 확인
            play_choice = input(f"▶️ 기사 {i}를 재생하시겠습니까? (y/n): ").lower()
            if play_choice == 'y':
                play_audio_from_memory(audio_data)

# 뉴스 예제 데이터
sample_news = [
    {
        'title': 'AI 기술 발전으로 음성 합성 품질 크게 향상',
        'content': 'Amazon Polly와 같은 최신 음성 합성 기술이 인간의 목소리와 구별하기 어려울 정도로 자연스러워졌습니다. 이러한 기술은 교육, 엔터테인먼트, 접근성 개선 등 다양한 분야에서 활용되고 있습니다.'
    },
    {
        'title': '다국어 음성 서비스 시장 급성장',
        'content': '글로벌 시장에서 다국어 음성 서비스에 대한 수요가 급증하고 있습니다. 특히 교육 콘텐츠와 고객 서비스 분야에서의 활용이 두드러지고 있습니다.'
    }
]



### 테스트

# 1. 테스트 실행
# if __name__ == "__main__":
#     basic_tts_test()

# 2. 음성 비교 테스트 실행
# voice_comparison_test()


# 3. SSML 테스트 실행
# ssml_examples_test()

# 4. 뉴스 리더 테스트
news_reader(sample_news)
