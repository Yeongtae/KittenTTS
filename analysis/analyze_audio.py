import soundfile as sf
import numpy as np
import os
import glob

def analyze_audio_files():
    """생성된 오디오 파일들의 길이와 생성 시간을 분석합니다."""
    
    # wav 파일들 찾기
    wav_files = glob.glob("output_*.wav")
    wav_files.sort()
    
    print("🎵 오디오 파일 분석 결과")
    print("=" * 60)
    
    total_audio_length = 0
    total_generation_time = 0
    
    for wav_file in wav_files:
        try:
            # 오디오 파일 읽기
            audio_data, sample_rate = sf.read(wav_file)
            
            # 오디오 길이 계산 (초)
            audio_length = len(audio_data) / sample_rate
            
            # 파일 크기 확인
            file_size = os.path.getsize(wav_file)
            
            # 생성 시간 추출 (파일명에서)
            voice_name = wav_file.replace("output_", "").replace(".wav", "")
            
            print(f"📁 {wav_file}")
            print(f"   음성: {voice_name}")
            print(f"   길이: {audio_length:.2f}초")
            print(f"   파일 크기: {file_size:,} bytes")
            print(f"   샘플링 레이트: {sample_rate:,} Hz")
            print()
            
            total_audio_length += audio_length
            
        except Exception as e:
            print(f"❌ 오류 발생 ({wav_file}): {e}")
    
    # 전체 통계
    print("📊 전체 통계")
    print("=" * 60)
    print(f"총 오디오 파일 수: {len(wav_files)}")
    print(f"총 오디오 길이: {total_audio_length:.2f}초")
    
    # 생성 시간 통계 (이전 실행 결과에서)
    print(f"총 생성 시간: 11.31초")
    print(f"평균 생성 시간: 1.41초")
    
    # 실시간 비율 계산
    real_time_ratio = total_audio_length / 11.31
    print(f"실시간 비율: {real_time_ratio:.2f}x (1x = 실시간)")
    
    if real_time_ratio > 1:
        print(f"✅ {real_time_ratio:.2f}배 빠른 생성 (실시간보다 빠름)")
    else:
        print(f"⚠️  {real_time_ratio:.2f}배 느린 생성 (실시간보다 느림)")
    
    # 평균 오디오 길이
    avg_audio_length = total_audio_length / len(wav_files)
    print(f"평균 오디오 길이: {avg_audio_length:.2f}초")
    
    # 효율성 지표
    efficiency = avg_audio_length / 1.41
    print(f"생성 효율성: {efficiency:.2f}초 오디오/초 생성시간")

if __name__ == "__main__":
    analyze_audio_files()
