from kittentts import KittenTTS
import soundfile as sf
import time

def generate_audio():
    # KittenTTS 모델 초기화
    print("KittenTTS 모델을 로딩 중...")
    start_loading = time.time()
    m = KittenTTS("KittenML/kitten-tts-nano-0.2")
    loading_time = time.time() - start_loading
    print(f"모델 로딩 완료: {loading_time:.2f}초")
    
    # 테스트할 영어 문장
    text = "Hello! This is a high quality TTS model that works without a GPU."
    
    # 사용 가능한 음성들
    available_voices = [
        'expr-voice-2-m', 'expr-voice-2-f', 
        'expr-voice-3-m', 'expr-voice-3-f', 
        'expr-voice-4-m', 'expr-voice-4-f', 
        'expr-voice-5-m', 'expr-voice-5-f'
    ]
    
    print(f"테스트 문장: '{text}'")
    print(f"사용 가능한 음성: {available_voices}")
    
    # 생성 시간 측정을 위한 변수들
    total_generation_time = 0
    generation_count = 0
    
    # 각 음성으로 음성 파일 생성
    for i, voice in enumerate(available_voices):
        print(f"음성 생성 중: {voice}")
        
        try:
            # 음성 생성 시간 측정
            start_generation = time.time()
            audio = m.generate(text, voice=voice)
            generation_time = time.time() - start_generation
            
            # 파일명 생성
            filename = f"output_{voice}.wav"
            
            # 오디오 파일 저장 (24kHz 샘플링 레이트)
            sf.write(filename, audio, 24000)
            
            # 시간 정보 업데이트
            total_generation_time += generation_time
            generation_count += 1
            
            print(f"✅ 저장 완료: {filename} (생성 시간: {generation_time:.2f}초)")
            
        except Exception as e:
            print(f"❌ 오류 발생 ({voice}): {e}")
    
    # 통계 출력
    if generation_count > 0:
        avg_generation_time = total_generation_time / generation_count
        print(f"\n📊 생성 시간 통계:")
        print(f"   - 총 생성 횟수: {generation_count}")
        print(f"   - 총 생성 시간: {total_generation_time:.2f}초")
        print(f"   - 평균 생성 시간: {avg_generation_time:.2f}초")
        print(f"   - 모델 로딩 시간: {loading_time:.2f}초")
        print(f"   - 총 소요 시간: {loading_time + total_generation_time:.2f}초")
    
    print("\n🎉 모든 음성 파일 생성이 완료되었습니다!")

if __name__ == "__main__":
    generate_audio()
