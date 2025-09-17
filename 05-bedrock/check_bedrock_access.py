import boto3
import json

def check_bedrock_access():
    """Bedrock 액세스 가능 여부 확인"""

    try:
        bedrock = boto3.client('bedrock', region_name='us-east-1')

        # 사용 가능한 모델 목록 확인
        response = bedrock.list_foundation_models()

        print("✅ Bedrock 액세스 성공!")
        print(f"📊 사용 가능한 모델 수: {len(response['modelSummaries'])}")

        # 추천 모델들이 있는지 확인
        available_models = [model['modelId'] for model in response['modelSummaries']]

        recommended_models = [
            'amazon.titan-text-express-v1',
            'anthropic.claude-3-haiku-20240307-v1:0',
            'meta.llama3-8b-instruct-v1:0'
        ]

        print("\\n🎯 추천 모델 사용 가능 여부:")
        for model in recommended_models:
            status = "✅ 사용 가능" if model in available_models else "❌ 액세스 요청 필요"
            print(f"  {model}: {status}")

        return True

    except Exception as e:
        print(f"❌ Bedrock 액세스 실패: {e}")
        print("💡 AWS 자격증명을 확인하거나 리전을 변경해보세요")
        return False

# 액세스 확인 실행
if __name__ == "__main__":
    check_bedrock_access()
