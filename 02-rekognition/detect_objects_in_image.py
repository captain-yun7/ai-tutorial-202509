import boto3
import json
from PIL import Image
import io

# Rekognition 클라이언트 생성
rekognition = boto3.client('rekognition', region_name='us-east-1')

def detect_objects_in_image(image_path):
    """이미지에서 객체 감지"""

    # 이미지 파일 읽기
    with open(image_path, 'rb') as image_file:
        image_bytes = image_file.read()

    try:
        # 객체 및 장면 감지
        response = rekognition.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=10,  # 최대 10개 라벨
            MinConfidence=70  # 최소 70% 신뢰도
        )

        return response

    except Exception as e:
        print(f"에러 발생: {e}")
        return None

# 테스트 실행
image_path = "test1.jpg"  # 본인의 이미지 경로로 변경
result = detect_objects_in_image(image_path)

if result:
    print("=== 감지된 객체들 ===")
    for label in result['Labels']:
        print(f"객체: {label['Name']}")
        print(f"신뢰도: {label['Confidence']:.2f}%")

        # 상위 카테고리 정보
        if 'Categories' in label:
            categories = [cat['Name'] for cat in label['Categories']]
            print(f"카테고리: {', '.join(categories)}")

        print("-" * 30)