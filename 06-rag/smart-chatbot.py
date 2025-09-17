import boto3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from datetime import datetime
import uuid

class SmartRAGChatbot:
    def __init__(self, system_name="회사 AI 어시스턴트"):
        # AWS 서비스 클라이언트
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

        # RAG 구성요소
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.knowledge_base = []  # 회사 문서들
        self.embeddings = []      # 문서 임베딩들

        # 챗봇 설정
        self.system_name = system_name
        self.conversation_history = []
        self.session_id = str(uuid.uuid4())

        # 챗봇 성격 및 규칙
        self.system_prompt = f"""
당신은 {system_name}입니다. 다음 규칙을 따라주세요:

1. 회사 문서에서 찾은 정보는 정확하게 전달하세요
2. 문서에 없는 정보는 "제공된 자료에서는 해당 정보를 찾을 수 없습니다"라고 답하세요
3. 친근하고 도움이 되는 톤으로 대화하세요
4. 복잡한 질문은 단계별로 나누어 설명하세요
5. 필요시 추가 질문을 통해 정확한 답변을 제공하세요

항상 도움이 되고 정확한 정보를 제공하는 것이 목표입니다.
"""

        print(f"🤖 {system_name} 초기화 완료!")
        print(f"📱 세션 ID: {self.session_id[:8]}...")

    def add_knowledge_base(self, documents):
        """회사 지식베이스 추가"""

        print(f"📚 지식베이스에 {len(documents)}개 문서 추가 중...")

        for i, doc in enumerate(documents):
            print(f"처리 중: {i+1}/{len(documents)} - {doc.get('title', 'Untitled')}")

            # 문서 내용 임베딩
            content = doc['content']
            embedding = self.embedding_model.encode(content)

            # 저장
            self.knowledge_base.append({
                'title': doc.get('title', f'Document {len(self.knowledge_base) + 1}'),
                'content': content,
                'metadata': doc.get('metadata', {}),
                'timestamp': datetime.now().isoformat()
            })
            self.embeddings.append(embedding)

        print(f"✅ 총 {len(self.knowledge_base)}개 문서가 지식베이스에 등록됨")

    def search_knowledge(self, query, top_k=3, min_similarity=0.5):
        """지식베이스에서 관련 정보 검색"""

        if not self.knowledge_base:
            return []

        # 질문 임베딩
        query_embedding = self.embedding_model.encode(query)

        # 유사도 계산
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append((i, similarity))

        # 유사도 순 정렬
        similarities.sort(key=lambda x: x[1], reverse=True)

        # 상위 K개 문서 반환 (최소 유사도 이상만)
        relevant_docs = []
        for idx, similarity in similarities[:top_k]:
            if similarity >= min_similarity:
                doc = self.knowledge_base[idx].copy()
                doc['similarity'] = similarity
                relevant_docs.append(doc)

        return relevant_docs

    def generate_response(self, user_message, use_rag=True):
        """사용자 메시지에 대한 응답 생성"""

        context_info = ""
        sources = []

        # RAG 활용 여부 결정
        if use_rag and self.knowledge_base:
            relevant_docs = self.search_knowledge(user_message)

            if relevant_docs:
                print(f"🔍 관련 문서 {len(relevant_docs)}개 발견")

                # 컨텍스트 구성
                context_parts = []
                for i, doc in enumerate(relevant_docs):
                    context_parts.append(f"""
문서 {i+1}: {doc['title']}
내용: {doc['content'][:800]}...
(유사도: {doc['similarity']:.3f})
""")
                    sources.append({
                        'title': doc['title'],
                        'similarity': doc['similarity'],
                        'metadata': doc['metadata']
                    })

                context_info = "\\n".join(context_parts)

        # 대화 히스토리 구성 (최근 5턴만)
        recent_history = self.conversation_history[-10:] if len(self.conversation_history) > 10 else self.conversation_history

        # 프롬프트 구성
        if context_info:
            # RAG 모드: 문서 기반 답변
            full_prompt = f"""
{self.system_prompt}

=== 관련 회사 문서 정보 ===
{context_info}

=== 최근 대화 ===
{self._format_conversation_history(recent_history)}

=== 현재 질문 ===
사용자: {user_message}

위의 회사 문서 정보를 우선적으로 활용하여 답변해주세요. 문서에 없는 내용은 일반 지식으로 보완할 수 있지만, 문서 정보와 일반 지식을 구분해서 답변해주세요.

어시스턴트:"""
        else:
            # 일반 모드: 기본 대화
            full_prompt = f"""
{self.system_prompt}

=== 최근 대화 ===
{self._format_conversation_history(recent_history)}

=== 현재 질문 ===
사용자: {user_message}

회사 문서에서 관련 정보를 찾을 수 없어서 일반 지식으로 답변드리겠습니다.

어시스턴트:"""

        # Bedrock으로 응답 생성
        try:
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 2048,
                "temperature": 0.7,
                "messages": [
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ]
            }

            response = self.bedrock_runtime.invoke_model(
                modelId='anthropic.claude-3-haiku-20240307-v1:0',
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())
            assistant_response = response_body['content'][0]['text']

            return {
                'response': assistant_response,
                'sources': sources,
                'has_sources': len(sources) > 0,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            print(f"❌ 응답 생성 오류: {e}")
            return {
                'response': "죄송합니다. 현재 시스템에 문제가 있어 답변을 생성할 수 없습니다.",
                'sources': [],
                'has_sources': False,
                'timestamp': datetime.now().isoformat()
            }

    def chat(self, user_message):
        """메인 채팅 인터페이스"""

        print(f"\\n💬 사용자: {user_message}")

        # 응답 생성
        result = self.generate_response(user_message)

        # 대화 히스토리에 추가
        self.conversation_history.append({
            'role': 'user',
            'content': user_message,
            'timestamp': datetime.now().isoformat()
        })

        self.conversation_history.append({
            'role': 'assistant',
            'content': result['response'],
            'sources': result['sources'],
            'timestamp': result['timestamp']
        })

        # 응답 출력
        print(f"\\n🤖 {self.system_name}: {result['response']}")

        # 출처 정보 표시
        if result['has_sources']:
            print(f"\\n📚 참고 문서:")
            for i, source in enumerate(result['sources'], 1):
                print(f"   {i}. {source['title']} (관련도: {source['similarity']:.1%})")

        return result

    def _format_conversation_history(self, history):
        """대화 히스토리 포맷팅"""
        if not history:
            return "이전 대화 없음"

        formatted = []
        for turn in history[-6:]:  # 최근 3턴만
            role = "사용자" if turn['role'] == 'user' else "어시스턴트"
            formatted.append(f"{role}: {turn['content']}")

        return "\\n".join(formatted)

    def get_conversation_summary(self):
        """대화 요약 정보"""
        total_turns = len(self.conversation_history)
        user_messages = len([turn for turn in self.conversation_history if turn['role'] == 'user'])

        return {
            'session_id': self.session_id,
            'total_turns': total_turns,
            'user_messages': user_messages,
            'knowledge_base_size': len(self.knowledge_base),
            'start_time': self.conversation_history[0]['timestamp'] if self.conversation_history else None
        }

    def reset_conversation(self):
        """대화 기록 초기화"""
        self.conversation_history = []
        self.session_id = str(uuid.uuid4())
        print(f"🔄 새로운 대화 세션 시작: {self.session_id[:8]}...")

# 사용 예시
def create_company_chatbot():
    """회사 전용 챗봇 생성"""

    # 챗봇 초기화
    chatbot = SmartRAGChatbot("ACME 회사 AI 도우미")

    # 회사 지식베이스 구축
    company_knowledge = [
        {
            'title': '직원 복리후생 안내',
            'content': '''
            ACME 회사 복리후생 제도

            1. 휴가 제도
            - 연차: 입사 1년 후 15일, 3년 후 20일, 5년 후 25일
            - 병가: 연간 10일 (의사 진단서 필요)
            - 경조사: 결혼 5일, 출산 90일, 가족상 3일

            2. 보험 혜택
            - 국민건강보험 100% 회사 부담
            - 단체상해보험 가입
            - 가족 의료비 지원 (연간 200만원 한도)

            3. 교육 지원
            - 외부 교육비 지원 (연간 300만원)
            - 도서 구입비 지원 (월 10만원)
            - 온라인 강의 수강료 지원

            4. 기타 복지
            - 점심 식대 지원 (일 8,000원)
            - 야근 시 저녁 식대 지원
            - 생일 선물 (상품권 5만원)
            - 리프레시 휴가 (5년 근속 시 1주일 + 100만원)
            ''',
            'metadata': {'department': 'HR', 'last_updated': '2024-01-01'}
        },
        {
            'title': '원격근무 정책',
            'content': '''
            ACME 회사 원격근무 가이드라인

            1. 원격근무 대상
            - 입사 6개월 이상 직원
            - 팀장 승인 필요
            - 주 3일까지 가능

            2. 근무 시간
            - 코어타임: 오전 10시 ~ 오후 4시 (필수 출석)
            - 나머지 시간: 자율 조정 가능
            - 총 근무시간: 주 40시간 준수

            3. 소통 규칙
            - 일일 스탠드업 미팅 참여 (오전 9시)
            - Slack 상태 업데이트 필수
            - 화상회의 시 카메라 켜기 권장

            4. 장비 및 환경
            - 노트북, 모니터 대여 가능
            - 인터넷 비용 월 5만원 지원
            - 홈오피스 환경 구축비 50만원 지원 (1회)

            5. 성과 관리
            - 결과 중심 평가
            - 월 1회 1:1 미팅 의무
            - 주간 업무 보고서 제출
            ''',
            'metadata': {'department': 'HR', 'last_updated': '2024-02-15'}
        },
        {
            'title': '2024년 사업 전략',
            'content': '''
            ACME 회사 2024년 핵심 사업 전략

            1. 비전
            "AI 기술을 활용한 고객 경험 혁신"

            2. 핵심 목표
            - 매출 30% 증가 (목표: 500억원)
            - 신규 고객 1만명 확보
            - 직원 만족도 90% 달성
            - 해외 진출 (동남아시아 2개국)

            3. 주요 프로젝트
            Q1: AI 챗봇 서비스 출시
            Q2: 모바일 앱 전면 리뉴얼
            Q3: 해외 진출 (베트남, 태국)
            Q4: 블록체인 기반 결제 시스템 도입

            4. 투자 계획
            - R&D: 50억원 (전체 예산의 40%)
            - 마케팅: 30억원
            - 인프라: 20억원
            - 해외 진출: 25억원

            5. 핵심 성과지표 (KPI)
            - 월간 활성 사용자 (MAU): 100만명
            - 고객 만족도 (NPS): 70점 이상
            - 직원 이직률: 5% 이하
            - 신기술 특허 출원: 20건
            ''',
            'metadata': {'department': 'Strategy', 'last_updated': '2024-01-10'}
        },
        {
            'title': 'IT 보안 정책',
            'content': '''
            ACME 회사 IT 보안 및 시스템 이용 정책

            1. 비밀번호 정책
            - 최소 8자 이상, 영문/숫자/특수문자 조합
            - 90일마다 변경 의무
            - 이전 5개 비밀번호 재사용 금지
            - 2단계 인증 (2FA) 필수 적용

            2. 네트워크 보안
            - 회사 WiFi: ACME-Secure (직원 전용)
            - 게스트 WiFi: ACME-Guest (방문자용, 시간 제한)
            - VPN 접속 필수 (외부 네트워크에서 사내 시스템 접근 시)

            3. 데이터 보호
            - 고객 데이터 암호화 저장
            - 개인정보 처리 시 별도 승인 필요
            - USB/외장하드 사용 금지
            - 클라우드 서비스 사용 시 IT팀 승인 필요

            4. 소프트웨어 관리
            - 정품 소프트웨어만 사용
            - 무료 소프트웨어 설치 시 IT팀 검토
            - 자동 업데이트 활성화 필수

            5. 사고 대응
            - 보안 사고 발견 시 즉시 IT팀 신고
            - 24시간 보안 모니터링 운영
            - 월 1회 보안 교육 참여 의무
            - 피싱 메일 신고 시 포상금 지급
            ''',
            'metadata': {'department': 'IT', 'last_updated': '2024-03-01'}
        }
    ]

    # 지식베이스 추가
    chatbot.add_knowledge_base(company_knowledge)

    return chatbot

# 대화형 챗봇 실행
def run_interactive_chatbot():
    """대화형 챗봇 실행"""

    print("🚀 ACME 회사 AI 챗봇 시작!")
    print("=" * 50)

    # 챗봇 생성
    chatbot = create_company_chatbot()

    print("\\n✨ 챗봇이 준비되었습니다!")
    print("💡 명령어:")
    print("   - 일반 대화: 자유롭게 질문하세요")
    print("   - 'reset': 대화 기록 초기화")
    print("   - 'summary': 대화 요약 보기")
    print("   - 'quit': 종료")
    print("=" * 50)

    while True:
        try:
            user_input = input(f"\\n💬 메시지를 입력하세요: ").strip()

            if not user_input:
                print("❌ 메시지를 입력해주세요.")
                continue

            if user_input.lower() == 'quit':
                print("👋 챗봇을 종료합니다. 좋은 하루 되세요!")
                break

            elif user_input.lower() == 'reset':
                chatbot.reset_conversation()
                continue

            elif user_input.lower() == 'summary':
                summary = chatbot.get_conversation_summary()
                print(f"\\n📊 대화 요약:")
                print(f"   세션 ID: {summary['session_id'][:8]}...")
                print(f"   총 대화턴: {summary['total_turns']}")
                print(f"   사용자 메시지: {summary['user_messages']}")
                print(f"   지식베이스: {summary['knowledge_base_size']}개 문서")
                continue

            # 챗봇과 대화
            result = chatbot.chat(user_input)

        except KeyboardInterrupt:
            print("\\n\\n👋 사용자가 종료를 요청했습니다.")
            break
        except Exception as e:
            print(f"❌ 오류 발생: {e}")
            print("다시 시도해주세요.")

# 배치 테스트 함수
def batch_test_chatbot():
    """챗봇 배치 테스트"""

    print("🧪 챗봇 배치 테스트 시작")
    print("=" * 50)

    # 챗봇 생성
    chatbot = create_company_chatbot()

    # 테스트 질문들
    test_questions = [
        "안녕하세요! 회사 복지 혜택에 대해 알려주세요.",
        "원격근무를 하려면 어떤 조건이 필요한가요?",
        "2024년 회사 목표가 무엇인가요?",
        "비밀번호 정책이 어떻게 되나요?",
        "연차는 몇 일 받을 수 있나요?",
        "점심 식대 지원이 있나요?",
        "해외 진출 계획이 있나요?",
        "보안 사고가 발생하면 어떻게 해야 하나요?",
        "Python 프로그래밍을 배우고 싶은데 회사에서 지원해주나요?",
        "오늘 날씨가 어떤가요?"  # 지식베이스에 없는 정보
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\\n{'='*20} 테스트 {i} {'='*20}")
        result = chatbot.chat(question)
        print("-" * 60)

    # 대화 요약
    summary = chatbot.get_conversation_summary()
    print(f"\\n📊 테스트 완료!")
    print(f"총 {summary['user_messages']}개 질문 처리")
    print(f"지식베이스 활용: {summary['knowledge_base_size']}개 문서")

# 실행 선택
if __name__ == "__main__":
    print("🤖 Bedrock + RAG 챗봇 데모")
    print("1. 대화형 챗봇 실행")
    print("2. 배치 테스트 실행")

    choice = input("선택하세요 (1 또는 2): ").strip()

    if choice == "1":
        run_interactive_chatbot()
    elif choice == "2":
        batch_test_chatbot()
    else:
        print("1 또는 2를 선택해주세요.")
