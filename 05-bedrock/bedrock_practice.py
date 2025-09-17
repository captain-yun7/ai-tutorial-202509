import boto3
import json
from datetime import datetime

# Bedrock Runtime 클라이언트 생성
bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

def generate_text_with_titan(prompt, max_tokens=512, temperature=0.7):
    """Amazon Titan 모델로 텍스트 생성"""

    # Titan 모델용 요청 body
    body = {
        "inputText": prompt,
        "textGenerationConfig": {
            "maxTokenCount": max_tokens,
            "temperature": temperature,
            "topP": 0.9,
            "stopSequences": []
        }
    }

    try:
        response = bedrock_runtime.invoke_model(
            modelId='amazon.titan-text-express-v1',
            contentType='application/json',
            accept='application/json',
            body=json.dumps(body)
        )

        # 응답 파싱
        response_body = json.loads(response['body'].read())
        generated_text = response_body['results'][0]['outputText']

        return {
            'model': 'Amazon Titan',
            'generated_text': generated_text,
            'input_tokens': response_body['inputTextTokenCount'],
            'output_tokens': response_body['results'][0]['tokenCount']
        }

    except Exception as e:
        print(f"❌ Titan 텍스트 생성 오류: {e}")
        return None

def generate_text_with_claude(prompt, max_tokens=1024, temperature=0.7):
    """Claude 3 Haiku 모델로 텍스트 생성"""

    # Claude 모델용 요청 body (Anthropic 메시지 형식)
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    try:
        response = bedrock_runtime.invoke_model(
            modelId='anthropic.claude-3-haiku-20240307-v1:0',
            contentType='application/json',
            accept='application/json',
            body=json.dumps(body)
        )

        # 응답 파싱
        response_body = json.loads(response['body'].read())
        generated_text = response_body['content'][0]['text']

        return {
            'model': 'Claude 3 Haiku',
            'generated_text': generated_text,
            'input_tokens': response_body['usage']['input_tokens'],
            'output_tokens': response_body['usage']['output_tokens']
        }

    except Exception as e:
        print(f"❌ Claude 텍스트 생성 오류: {e}")
        return None

def generate_text_with_llama(prompt, max_tokens=512, temperature=0.7):
    """Llama 3 모델로 텍스트 생성"""

    # Llama 모델용 요청 body
    body = {
        "prompt": prompt,
        "max_gen_len": max_tokens,
        "temperature": temperature,
        "top_p": 0.9
    }

    try:
        response = bedrock_runtime.invoke_model(
            modelId='meta.llama3-8b-instruct-v1:0',
            contentType='application/json',
            accept='application/json',
            body=json.dumps(body)
        )

        # 응답 파싱
        response_body = json.loads(response['body'].read())
        generated_text = response_body['generation']

        return {
            'model': 'Llama 3 8B',
            'generated_text': generated_text,
            'input_tokens': response_body.get('prompt_token_count', 0),
            'output_tokens': response_body.get('generation_token_count', 0)
        }

    except Exception as e:
        print(f"❌ Llama 텍스트 생성 오류: {e}")
        return None

# 기본 테스트
def basic_generation_test():
    """기본 텍스트 생성 테스트"""

    test_prompt = "AI 기술이 교육 분야에 미치는 긍정적 영향 3가지를 설명해주세요."

    print("🤖 AI 모델 비교 테스트")
    print("=" * 50)
    print(f"📝 프롬프트: {test_prompt}")
    print("=" * 50)

    # 모델별 테스트 함수들
    model_functions = [
        # generate_text_with_titan,
        generate_text_with_claude,
        # generate_text_with_llama
    ]

    results = []

    for generate_func in model_functions:
        print(f"\\n🔄 {generate_func.__name__} 실행 중...")

        result = generate_func(test_prompt)

        if result:
            print(f"✅ {result['model']} 응답:")
            print(f"📊 토큰: 입력 {result['input_tokens']}, 출력 {result['output_tokens']}")
            print(f"💬 응답:\\n{result['generated_text']}")
            results.append(result)
        else:
            print(f"❌ {generate_func.__name__} 실패")

        print("-" * 50)

    return results

class BedrockChatBot:
    def __init__(self, model_id='anthropic.claude-3-haiku-20240307-v1:0'):
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.model_id = model_id
        self.conversation_history = []

        # 모델별 설정
        self.model_configs = {
            'anthropic.claude-3-haiku-20240307-v1:0': {
                'name': 'Claude 3 Haiku',
                'format': 'anthropic'
            },
            'amazon.titan-text-express-v1': {
                'name': 'Amazon Titan',
                'format': 'titan'
            },
            'meta.llama3-8b-instruct-v1:0': {
                'name': 'Llama 3',
                'format': 'llama'
            }
        }

    def send_message(self, user_message, system_prompt=None):
        """사용자 메시지 전송 및 AI 응답 받기"""

        # 대화 기록에 사용자 메시지 추가
        self.conversation_history.append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now().isoformat()
        })

        # 모델별 요청 형식에 맞게 변환
        if self.model_configs[self.model_id]['format'] == 'anthropic':
            response = self._send_to_claude(user_message, system_prompt)
        elif self.model_configs[self.model_id]['format'] == 'titan':
            response = self._send_to_titan(user_message, system_prompt)
        elif self.model_configs[self.model_id]['format'] == 'llama':
            response = self._send_to_llama(user_message, system_prompt)
        else:
            return None

        if response:
            # 대화 기록에 AI 응답 추가
            self.conversation_history.append({
                "role": "assistant",
                "content": response['generated_text'],
                "timestamp": datetime.now().isoformat(),
                "model": response['model'],
                "tokens": {
                    "input": response['input_tokens'],
                    "output": response['output_tokens']
                }
            })

            return response['generated_text']

        return None

    def _send_to_claude(self, user_message, system_prompt=None):
        """Claude 모델에 메시지 전송"""

        # 대화 히스토리를 Claude 메시지 형식으로 변환
        messages = []
        for msg in self.conversation_history[-10:]:  # 최근 10개 메시지만 유지
            if msg['role'] in ['user', 'assistant']:
                messages.append({
                    "role": msg['role'],
                    "content": msg['content']
                })

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "temperature": 0.7,
            "messages": messages
        }

        if system_prompt:
            body["system"] = system_prompt

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())

            return {
                'model': 'Claude 3 Haiku',
                'generated_text': response_body['content'][0]['text'],
                'input_tokens': response_body['usage']['input_tokens'],
                'output_tokens': response_body['usage']['output_tokens']
            }

        except Exception as e:
            print(f"❌ Claude 응답 오류: {e}")
            return None

    def _send_to_titan(self, user_message, system_prompt=None):
        """Titan 모델에 메시지 전송"""

        # 대화 히스토리를 텍스트로 변환
        context = ""
        if system_prompt:
            context += f"System: {system_prompt}\\n\\n"

        for msg in self.conversation_history[-6:]:  # 최근 6개 메시지
            role = "Human" if msg['role'] == 'user' else "Assistant"
            context += f"{role}: {msg['content']}\\n"

        full_prompt = context + f"Human: {user_message}\\nAssistant:"

        body = {
            "inputText": full_prompt,
            "textGenerationConfig": {
                "maxTokenCount": 512,
                "temperature": 0.7,
                "topP": 0.9
            }
        }

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())

            return {
                'model': 'Amazon Titan',
                'generated_text': response_body['results'][0]['outputText'].strip(),
                'input_tokens': response_body['inputTextTokenCount'],
                'output_tokens': response_body['results'][0]['tokenCount']
            }

        except Exception as e:
            print(f"❌ Titan 응답 오류: {e}")
            return None

    def _send_to_llama(self, user_message, system_prompt=None):
        """Llama 모델에 메시지 전송"""

        # Llama 형식으로 프롬프트 구성
        prompt = "<|begin_of_text|>"

        if system_prompt:
            prompt += f"<|start_header_id|>system<|end_header_id|>\\n{system_prompt}<|eot_id|>"

        # 최근 대화 기록 추가
        for msg in self.conversation_history[-4:]:
            role = "user" if msg['role'] == 'user' else "assistant"
            prompt += f"<|start_header_id|>{role}<|end_header_id|>\\n{msg['content']}<|eot_id|>"

        prompt += f"<|start_header_id|>user<|end_header_id|>\\n{user_message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n"

        body = {
            "prompt": prompt,
            "max_gen_len": 512,
            "temperature": 0.7,
            "top_p": 0.9
        }

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())

            return {
                'model': 'Llama 3',
                'generated_text': response_body['generation'].strip(),
                'input_tokens': response_body.get('prompt_token_count', 0),
                'output_tokens': response_body.get('generation_token_count', 0)
            }

        except Exception as e:
            print(f"❌ Llama 응답 오류: {e}")
            return None

    def clear_history(self):
        """대화 기록 초기화"""
        self.conversation_history = []
        print("🗑️ 대화 기록이 초기화되었습니다.")

    def get_conversation_summary(self):
        """대화 요약 정보"""
        if not self.conversation_history:
            return "대화 기록이 없습니다."

        total_messages = len(self.conversation_history)
        user_messages = len([msg for msg in self.conversation_history if msg['role'] == 'user'])
        ai_messages = len([msg for msg in self.conversation_history if msg['role'] == 'assistant'])

        total_tokens = sum([
            msg.get('tokens', {}).get('input', 0) + msg.get('tokens', {}).get('output', 0)
            for msg in self.conversation_history if 'tokens' in msg
        ])

        return f"""
📊 대화 요약:
- 총 메시지: {total_messages}개
- 사용자 메시지: {user_messages}개
- AI 응답: {ai_messages}개
- 사용된 토큰: 약 {total_tokens:,}개
- 현재 모델: {self.model_configs[self.model_id]['name']}
        """

# 대화형 챗봇 테스트
def interactive_chatbot_demo():
    """대화형 챗봇 데모"""

    print("🤖 Bedrock 대화형 AI 시작")
    print("=" * 40)

    # 사용할 모델 선택
    models = {
        '1': 'anthropic.claude-3-haiku-20240307-v1:0',
        '2': 'amazon.titan-text-express-v1',
        '3': 'meta.llama3-8b-instruct-v1:0'
    }

    print("사용할 모델을 선택하세요:")
    print("1: Claude 3 Haiku (추천)")
    print("2: Amazon Titan")
    print("3: Llama 3")

    choice = input("선택 (1-3): ").strip()
    model_id = models.get(choice, models['1'])

    # 챗봇 초기화
    chatbot = BedrockChatBot(model_id)

    print(f"\\n✅ {chatbot.model_configs[model_id]['name']} 모델로 시작합니다!")
    print("명령어: 'quit' (종료), 'clear' (대화 기록 삭제), 'summary' (요약)")
    print("=" * 40)

    # 시스템 프롬프트 설정
    system_prompt = "당신은 도움이 되고 친근한 AI 어시스턴트입니다. 한국어로 자연스럽게 대화하세요."

    while True:
        user_input = input("\\n💬 사용자: ").strip()

        if user_input.lower() == 'quit':
            print("👋 대화를 종료합니다.")
            break
        elif user_input.lower() == 'clear':
            chatbot.clear_history()
            continue
        elif user_input.lower() == 'summary':
            print(chatbot.get_conversation_summary())
            continue
        elif not user_input:
            print("❌ 메시지를 입력해주세요.")
            continue

        # AI 응답 생성
        print("🤖 AI: ", end="", flush=True)
        response = chatbot.send_message(user_input, system_prompt)

        if response:
            print(response)
        else:
            print("❌ 응답 생성에 실패했습니다.")

class ContentGenerator:
    def __init__(self):
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.model_id = 'anthropic.claude-3-haiku-20240307-v1:0'

    def generate_blog_post(self, topic, tone='professional', length='medium'):
        """블로그 포스트 생성"""

        length_guide = {
            'short': '300-500단어',
            'medium': '800-1200단어',
            'long': '1500-2000단어'
        }

        tone_guide = {
            'professional': '전문적이고 신뢰할 수 있는',
            'casual': '친근하고 편안한',
            'academic': '학술적이고 상세한',
            'creative': '창의적이고 매력적인'
        }

        prompt = f"""
다음 주제로 {length_guide[length]} 길이의 블로그 포스트를 작성해주세요:

주제: {topic}
톤: {tone_guide[tone]} 톤
길이: {length_guide[length]}

블로그 포스트는 다음 구조를 포함해야 합니다:
1. 매력적인 제목
2. 흥미로운 서론
3. 3-4개의 주요 섹션 (각각 하위 제목 포함)
4. 실용적인 팁이나 예시
5. 마무리 결론

SEO를 고려해서 작성하고, 독자가 끝까지 읽고 싶어하는 내용으로 만들어주세요.
"""

        return self._generate_text(prompt, max_tokens=2048)

    def generate_social_media_content(self, topic, platforms=['instagram', 'twitter', 'linkedin']):
        """소셜미디어 콘텐츠 생성"""

        platform_specs = {
            'instagram': {
                'length': '150자 이내',
                'style': '시각적이고 해시태그 포함',
                'format': '이미지와 함께 올릴 캡션'
            },
            'twitter': {
                'length': '280자 이내',
                'style': '간결하고 임팩트 있는',
                'format': '트윗'
            },
            'linkedin': {
                'length': '300-500자',
                'style': '전문적이고 인사이트가 있는',
                'format': '비즈니스 포스트'
            }
        }

        contents = {}

        for platform in platforms:
            if platform in platform_specs:
                spec = platform_specs[platform]

                prompt = f"""
다음 주제로 {platform.upper()} 포스트를 작성해주세요:

주제: {topic}
플랫폼: {platform.upper()}
길이: {spec['length']}
스타일: {spec['style']}
형식: {spec['format']}

해당 플랫폼의 특성에 맞게 최적화된 콘텐츠를 만들어주세요.
"""

                result = self._generate_text(prompt, max_tokens=512)
                if result:
                    contents[platform] = result['generated_text']

        return contents

    def generate_email_template(self, purpose, recipient_type='customer'):
        """이메일 템플릿 생성"""

        recipient_types = {
            'customer': '고객',
            'colleague': '동료',
            'vendor': '협력업체',
            'investor': '투자자'
        }

        prompt = f"""
다음 목적으로 {recipient_types[recipient_type]}에게 보낼 이메일 템플릿을 작성해주세요:

목적: {purpose}
수신자: {recipient_types[recipient_type]}

이메일에는 다음이 포함되어야 합니다:
1. 적절한 제목
2. 정중한 인사말
3. 명확한 본문 내용
4. 구체적인 행동 요청 (필요시)
5. 전문적인 마무리 인사

한국의 비즈니스 이메일 관례에 맞게 작성해주세요.
"""

        return self._generate_text(prompt, max_tokens=1024)

    def _generate_text(self, prompt, max_tokens=1024):
        """내부 텍스트 생성 함수"""

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )

            response_body = json.loads(response['body'].read())

            return {
                'generated_text': response_body['content'][0]['text'],
                'input_tokens': response_body['usage']['input_tokens'],
                'output_tokens': response_body['usage']['output_tokens']
            }

        except Exception as e:
            print(f"❌ 텍스트 생성 오류: {e}")
            return None

# 콘텐츠 생성 데모
def content_generation_demo():
    """콘텐츠 생성 데모"""

    generator = ContentGenerator()

    print("📝 AI 콘텐츠 생성 데모")
    print("=" * 40)

    # 1. 블로그 포스트 생성
    print("\\n📰 블로그 포스트 생성:")
    blog_result = generator.generate_blog_post(
        topic="원격 근무 시대의 팀 커뮤니케이션 전략",
        tone="professional",
        length="medium"
    )

    if blog_result:
        print(f"✅ 생성 완료 ({blog_result['output_tokens']} 토큰)")
        print(f"📄 내용:\\n{blog_result['generated_text'][:500]}...")

    # 2. 소셜미디어 콘텐츠 생성
    print("\\n📱 소셜미디어 콘텐츠 생성:")
    social_contents = generator.generate_social_media_content(
        topic="AI 기술이 변화시키는 직장 문화",
        platforms=['instagram', 'linkedin']
    )

    for platform, content in social_contents.items():
        print(f"\\n📌 {platform.upper()}:")
        print(content)

    # 3. 이메일 템플릿 생성
    print("\\n📧 이메일 템플릿 생성:")
    email_result = generator.generate_email_template(
        purpose="신제품 출시 안내",
        recipient_type="customer"
    )

    if email_result:
        print(f"✅ 생성 완료")
        print(f"📄 템플릿:\\n{email_result['generated_text']}")


### 테스트 실행

# 1. 기초 테스트
if __name__ == "__main__":
    # basic_generation_test()

# 2. 대화형 챗봇 실행
    # interactive_chatbot_demo()

# 3. 콘텐츠 생성 데모 실행
    content_generation_demo()
