import boto3
import json

# Comprehend 클라이언트 생성
comprehend = boto3.client('comprehend', region_name='us-east-1')

def analyze_sentiment(text):
    """텍스트의 감정을 분석하는 함수"""
    try:
        response = comprehend.detect_sentiment(
            Text=text,
            LanguageCode='ko'  # 한국어
        )
        return response
    except Exception as e:
        print(f"에러 발생: {e}")
        return None

# 테스트 텍스트들
test_texts = [
    "이 제품 정말 마음에 들어요! 강력 추천합니다.",
    "배송이 늦어서 짜증나네요. 다시는 주문 안할 것 같아요.",
    "제품을 주문했습니다.",
    "가격 대비 괜찮은 것 같아요. 그런데 배송이 조금 아쉬워요."
]

# 각 텍스트 분석
for i, text in enumerate(test_texts, 1):
    print(f"\n--- 텍스트 {i} ---")
    print(f"원문: {text}")

    result = analyze_sentiment(text)
    if result:
        sentiment = result['Sentiment']
        scores = result['SentimentScore']

        print(f"감정: {sentiment}")
        print(f"긍정: {scores['Positive']:.3f}")
        print(f"부정: {scores['Negative']:.3f}")
        print(f"중립: {scores['Neutral']:.3f}")
        print(f"혼합: {scores['Mixed']:.3f}")
