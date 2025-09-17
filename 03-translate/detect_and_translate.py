import boto3
import json
from datetime import datetime

# Translate 클라이언트 생성
translate = boto3.client('translate', region_name='us-east-1')

def detect_and_translate(text, target_lang='en'):
    """언어 자동 감지 후 번역"""

    # 1단계: 언어 감지만 수행
    try:
        detect_response = translate.translate_text(
            Text=text[:100],  # 처음 100자만 사용해서 언어 감지
            SourceLanguageCode='auto',
            TargetLanguageCode=target_lang
        )

        detected_lang = detect_response['SourceLanguageCode']

        # 언어 코드를 이름으로 변환
        language_names = {
            'ko': '한국어', 'en': '영어', 'ja': '일본어',
            'zh': '중국어', 'fr': '프랑스어', 'es': '스페인어',
            'de': '독일어', 'it': '이탈리아어', 'pt': '포르투갈어',
            'ru': '러시아어', 'ar': '아랍어', 'hi': '힌디어'
        }

        detected_name = language_names.get(detected_lang, detected_lang.upper())

        print(f"🔍 감지된 언어: {detected_name} ({detected_lang})")

        # 이미 목표 언어라면 번역하지 않음
        if detected_lang == target_lang:
            print(f"✅ 이미 {language_names.get(target_lang, target_lang)} 텍스트입니다.")
            return {
                'original_text': text,
                'translated_text': text,
                'source_language': detected_lang,
                'target_language': target_lang,
                'translation_needed': False
            }

        # 2단계: 실제 번역 수행
        translate_response = translate.translate_text(
            Text=text,
            SourceLanguageCode=detected_lang,
            TargetLanguageCode=target_lang
        )

        return {
            'original_text': text,
            'translated_text': translate_response['TranslatedText'],
            'source_language': detected_lang,
            'target_language': target_lang,
            'translation_needed': True
        }

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None

# 다양한 언어로 테스트
test_sentences = [
    "Hello, how are you today?",
    "Bonjour, comment allez-vous?",
    "¿Cómo está usted?",
    "안녕하세요, 어떻게 지내세요?",
    "こんにちは、元気ですか？"
]

print("=== 언어 자동 감지 및 번역 ===")
for sentence in test_sentences:
    print(f"\\n📝 입력: {sentence}")
    result = detect_and_translate(sentence, 'ko')  # 한국어로 번역
    if result and result['translation_needed']:
        print(f"🔄 번역: {result['translated_text']}")
    print("-" * 40)
