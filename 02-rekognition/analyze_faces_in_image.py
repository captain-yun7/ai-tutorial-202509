import boto3
import json
from PIL import Image
import io

# Rekognition 클라이언트 생성
rekognition = boto3.client('rekognition', region_name='us-east-1')

def analyze_faces_in_image(image_path):
    """이미지에서 얼굴 분석"""

    with open(image_path, 'rb') as image_file:
        image_bytes = image_file.read()

    try:
        response = rekognition.detect_faces(
            Image={'Bytes': image_bytes},
            Attributes=['ALL']  # 모든 얼굴 속성 분석
        )

        return response

    except Exception as e:
        print(f"에러 발생: {e}")
        return None

def print_face_analysis(result):
    """얼굴 분석 결과 출력"""

    if not result or not result['FaceDetails']:
        print("얼굴을 찾을 수 없습니다.")
        return

    for i, face in enumerate(result['FaceDetails'], 1):
        print(f"\n=== 얼굴 {i} 분석 결과 ===")

        # 나이 추정
        age_range = face['AgeRange']
        print(f"나이: {age_range['Low']}세 ~ {age_range['High']}세")

        # 성별
        gender = face['Gender']
        print(f"성별: {gender['Value']} (신뢰도: {gender['Confidence']:.1f}%)")

        # 감정 분석
        emotions = face['Emotions']
        print("감정 분석:")
        for emotion in emotions[:3]:  # 상위 3개 감정만 표시
            print(f"  - {emotion['Type']}: {emotion['Confidence']:.1f}%")

        # 기타 속성
        print(f"미소: {'예' if face['Smile']['Value'] else '아니오'} ({face['Smile']['Confidence']:.1f}%)")
        print(f"안경: {'예' if face['Eyeglasses']['Value'] else '아니오'} ({face['Eyeglasses']['Confidence']:.1f}%)")
        print(f"선글라스: {'예' if face['Sunglasses']['Value'] else '아니오'} ({face['Sunglasses']['Confidence']:.1f}%)")

# 얼굴 분석 실행
face_image = "test4.jpg"  # 얼굴이 있는 이미지로 변경
face_result = analyze_faces_in_image(face_image)
print_face_analysis(face_result)
