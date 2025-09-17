import boto3
import json

# Comprehend 클라이언트 생성
comprehend = boto3.client('comprehend', region_name='us-east-1')

def comprehensive_analysis(text):
    """텍스트에 대한 종합 분석"""

    # 1. 감정 분석
    sentiment_result = comprehend.detect_sentiment(
        Text=text,
        LanguageCode='ko'
    )

    # 2. 키워드 추출
    keyphrases_result = comprehend.detect_key_phrases(
        Text=text,
        LanguageCode='ko'
    )

    # 3. 개체 인식
    entities_result = comprehend.detect_entities(
        Text=text,
        LanguageCode='ko'
    )

    return {
        'sentiment': sentiment_result,
        'keyphrases': keyphrases_result,
        'entities': entities_result
    }

# 종합 분석 실행
sample_text = """
삼성전자가 2024년 1월에 출시한 갤럭시 S24는 정말 혁신적인 스마트폰입니다.
AI 기능이 특히 인상적이고, 카메라 성능도 뛰어납니다.
다만 가격이 1,300,000원으로 다소 비싸다는 점이 아쉽습니다.
"""

result = comprehensive_analysis(sample_text)

print("=== 종합 분석 결과 ===")
print(f"\n📝 원문:\n{sample_text}")

print(f"\n😊 감정 분석:")
print(f"- 전체 감정: {result['sentiment']['Sentiment']}")

print(f"\n🔑 주요 키워드:")
for phrase in result['keyphrases']['KeyPhrases'][:5]:
    print(f"- {phrase['Text']} (신뢰도: {phrase['Score']:.3f})")

print(f"\n🏢 인식된 개체:")
for entity in result['entities']['Entities'][:5]:
    print(f"- {entity['Text']} ({entity['Type']}, 신뢰도: {entity['Score']:.3f})")
