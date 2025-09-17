from detect_and_translate import detect_and_translate

def chat_translator():
    """실시간 채팅 번역기"""

    print("💬 실시간 채팅 번역기")
    print("사용법: '텍스트:언어코드' 형식으로 입력 (예: 안녕하세요:en)")
    print("언어코드 예시: en(영어), ja(일본어), zh(중국어), fr(프랑스어)")
    print("종료하려면 'quit' 입력")
    print("=" * 50)

    while True:
        user_input = input("\\n입력: ").strip()

        if user_input.lower() == 'quit':
            print("👋 번역기를 종료합니다.")
            break

        if ':' in user_input:
            text, target_lang = user_input.rsplit(':', 1)
            text = text.strip()
            target_lang = target_lang.strip().lower()
        else:
            text = user_input
            target_lang = 'en'  # 기본값: 영어

        if not text:
            print("❌ 번역할 텍스트를 입력해주세요.")
            continue

        # 번역 수행
        result = detect_and_translate(text, target_lang)

        if result:
            if result['translation_needed']:
                print(f"🔄 번역 결과: {result['translated_text']}")
            else:
                print(f"✅ 번역 불필요: 이미 {target_lang} 텍스트입니다.")
        else:
            print("❌ 번역에 실패했습니다.")

# 실시간 번역기 실행
chat_translator()
