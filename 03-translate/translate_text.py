import boto3
import json
from datetime import datetime

# Translate 클라이언트 생성
translate = boto3.client('translate', region_name='us-east-1')

def translate_text(text, source_lang='auto', target_lang='en'):
    """텍스트 번역"""

    try:
        response = translate.translate_text(
            Text=text,
            SourceLanguageCode=source_lang,
            TargetLanguageCode=target_lang
        )

        return response

    except Exception as e:
        print(f"번역 에러: {e}")
        return None

# 기본 번역 테스트
test_texts = [
    "안녕하세요! 오늘 날씨가 정말 좋네요.",
    "Amazon Web Services는 클라우드 컴퓨팅 서비스입니다.",
    "기계학습을 통해 더 나은 사용자 경험을 제공할 수 있습니다."
]

print("=== 한국어 → 영어 번역 ===")
for i, text in enumerate(test_texts, 1):
    result = translate_text(text, 'ko', 'fr')
    if result:
        print(f"\\n{i}. 원문: {text}")
        print(f"   번역: {result['TranslatedText']}")
        print(f"   감지언어: {result['SourceLanguageCode']}")
