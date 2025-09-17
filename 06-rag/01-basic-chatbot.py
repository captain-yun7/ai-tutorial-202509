#!/usr/bin/env python3
"""
바로 동작하는 간단한 RAG 챗봇
설치 필요: pip install boto3

사용법:
1. AWS 자격증명 설정 (aws configure)
2. Bedrock에서 Claude 3 Haiku 모델 액세스 승인
3. python simple_chatbot.py 실행
"""

import boto3
import json
import re
from datetime import datetime

class SimpleWorkingChatbot:
    def __init__(self):
        print("🤖 간단한 RAG 챗봇 초기화 중...")
        
        # AWS Bedrock 클라이언트 (boto3만 필요)
        try:
            self.bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')
            print("✅ AWS Bedrock 연결 성공")
        except Exception as e:
            print(f"❌ AWS 연결 실패: {e}")
            print("💡 'aws configure' 명령으로 AWS 설정을 확인하세요")
            exit(1)
        
        # 간단한 지식베이스 (메모리 저장)
        self.knowledge_base = {
            '휴가': '''
            회사 휴가 정책:
            - 연차: 입사 1년 후 15일, 3년 후 20일
            - 병가: 연간 10일
            - 경조사: 결혼 5일, 출산 90일, 가족상 3일
            - 휴가 신청은 최소 3일 전에 팀장 승인 필요
            ''',
            '급여': '''
            급여 정책:
            - 월 급여일: 매월 25일
            - 상여금: 연 400% (설날, 추석, 여름휴가비, 연말)
            - 인센티브: 목표 달성 시 별도 지급
            - 급여명세서는 인사팀에 문의
            ''',
            '근무시간': '''
            근무 시간:
            - 정규 근무: 오전 9시 ~ 오후 6시
            - 점심시간: 오후 12시 ~ 1시
            - 유연근무: 오전 8-10시 출근, 9시간 근무
            - 원격근무: 주 3일까지 가능 (팀장 승인)
            ''',
            '복리후생': '''
            복리후생:
            - 4대보험 100% 회사 부담
            - 식대 지원: 일 8,000원
            - 교육비 지원: 연간 300만원
            - 도서비: 월 10만원
            - 건강검진: 연 1회 종합검진
            - 경조금: 결혼 30만원, 출산 50만원
            '''
        }
        
        print(f"✅ 지식베이스 로드 완료: {len(self.knowledge_base)}개 주제")
        print("🚀 챗봇 준비 완료!\n")
    
    def find_relevant_info(self, question):
        """질문과 관련된 정보 찾기 (간단한 키워드 매칭)"""
        
        question_lower = question.lower()
        relevant_docs = []
        
        # 키워드 기반 검색
        keywords = {
            '휴가': ['휴가', '연차', '병가', '경조사', '출산', '결혼'],
            '급여': ['급여', '월급', '상여금', '인센티브', '돈', '페이'],
            '근무시간': ['근무시간', '출근', '퇴근', '유연근무', '원격근무', '재택'],
            '복리후생': ['복지', '복리후생', '보험', '식대', '교육', '건강검진']
        }
        
        for topic, topic_keywords in keywords.items():
            for keyword in topic_keywords:
                if keyword in question_lower:
                    if topic not in [doc[0] for doc in relevant_docs]:
                        relevant_docs.append((topic, self.knowledge_base[topic]))
                    break
        
        return relevant_docs
    
    def generate_answer(self, question):
        """질문에 대한 답변 생성"""
        
        print(f"🔍 질문 분석 중: {question}")
        
        # 관련 정보 검색
        relevant_docs = self.find_relevant_info(question)
        
        if relevant_docs:
            print(f"📚 관련 문서 {len(relevant_docs)}개 발견")
            
            # 컨텍스트 구성
            context = "\n\n".join([f"[{topic}]\n{content}" for topic, content in relevant_docs])
            
            prompt = f"""
다음 회사 정보를 바탕으로 질문에 답변해주세요:

=== 회사 정보 ===
{context}

=== 질문 ===
{question}

=== 답변 지침 ===
1. 제공된 회사 정보를 우선적으로 사용하여 답변하세요
2. 친근하고 도움이 되는 톤으로 답변하세요
3. 정보가 부족하면 "추가 문의는 해당 부서에 연락하세요"라고 안내하세요

답변:
"""
        else:
            print("📝 일반 지식으로 답변")
            prompt = f"""
다음 질문에 친근하고 도움이 되는 톤으로 답변해주세요:

질문: {question}

답변:
"""
        
        # Bedrock으로 답변 생성
        try:
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1024,
                "temperature": 0.7,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            }
            
            response = self.bedrock.invoke_model(
                modelId='anthropic.claude-3-haiku-20240307-v1:0',
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            answer = response_body['content'][0]['text']
            
            return {
                'answer': answer,
                'sources': [topic for topic, _ in relevant_docs],
                'success': True
            }
            
        except Exception as e:
            error_msg = str(e)
            if "AccessDeniedException" in error_msg:
                return {
                    'answer': "❌ Bedrock 모델에 액세스할 수 없습니다. AWS 콘솔에서 Claude 3 Haiku 모델 액세스를 승인해주세요.",
                    'sources': [],
                    'success': False
                }
            else:
                return {
                    'answer': f"❌ 답변 생성 중 오류가 발생했습니다: {error_msg}",
                    'sources': [],
                    'success': False
                }
    
    def chat(self):
        """대화형 챗봇 실행"""
        
        print("=" * 50)
        print("🤖 회사 AI 어시스턴트 시작!")
        print("💡 명령어: 'quit' (종료), 'help' (도움말)")
        print("=" * 50)
        
        while True:
            try:
                question = input("\n💬 질문: ").strip()
                
                if not question:
                    print("❌ 질문을 입력해주세요.")
                    continue
                
                if question.lower() == 'quit':
                    print("👋 챗봇을 종료합니다. 좋은 하루 되세요!")
                    break
                
                if question.lower() == 'help':
                    print("""
🔧 사용 가능한 질문 예시:
- "휴가는 몇 일 받을 수 있나요?"
- "급여일이 언제인가요?"
- "원격근무 정책이 어떻게 되나요?"
- "복리후생에는 뭐가 있나요?"
- "안녕하세요!" (일반 대화도 가능)
                    """)
                    continue
                
                print("🤔 답변 생성 중...")
                result = self.generate_answer(question)
                
                print(f"\n🤖 답변:\n{result['answer']}")
                
                if result['sources']:
                    print(f"\n📚 참고 정보: {', '.join(result['sources'])}")
                
            except KeyboardInterrupt:
                print("\n👋 사용자가 종료를 요청했습니다.")
                break
            except Exception as e:
                print(f"❌ 예상치 못한 오류: {e}")

def main():
    """메인 함수"""
    
    print("🚀 간단한 RAG 챗봇 시작")
    print("-" * 30)
    
    # AWS 연결 테스트
    try:
        chatbot = SimpleWorkingChatbot()
    except Exception as e:
        print(f"❌ 초기화 실패: {e}")
        return
    
    # 챗봇 실행
    chatbot.chat()

if __name__ == "__main__":
    main()