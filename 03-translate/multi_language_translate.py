import boto3
import json
from datetime import datetime
from translate_text import translate_text

# Translate 클라이언트 생성
translate = boto3.client('translate', region_name='us-east-1')

def multi_language_translate(text, target_languages):
    """하나의 텍스트를 여러 언어로 번역"""

    results = {}

    print(f"📝 원문: {text}")
    print("=" * 50)

    for lang_code, lang_name in target_languages.items():
        result = translate_text(text, 'auto', lang_code)

        if result:
            results[lang_code] = {
                'language_name': lang_name,
                'translated_text': result['TranslatedText'],
                'source_language': result['SourceLanguageCode']
            }

            print(f"🌍 {lang_name}: {result['TranslatedText']}")
        else:
            print(f"❌ {lang_name}: 번역 실패")

    return results

# 다국어 번역 테스트
target_languages = {
    'en': '영어',
    'ja': '일본어',
    'zh': '중국어',
    'fr': '프랑스어',
    'es': '스페인어',
    'de': '독일어'
}

sample_text = "인공지능 기술이 우리의 일상생활을 혁신하고 있습니다."
multi_results = multi_language_translate(sample_text, target_languages)
