# 가상환경 활성화 (이전에 생성한 환경)
source venv/bin/activate

# Bedrock 사용을 위한 최신 boto3 설치
pip install --upgrade boto3 botocore

# 추가 유용한 패키지들
pip install streamlit  # 웹 인터페이스용 (선택사항)
pip install json-repair  # JSON 파싱용 (선택사항)
