import onnx
import numpy as np
from kittentts import KittenTTS
import os
import json

def analyze_kittentts_model():
    """KittenTTS 모델의 ONNX 구조를 분석합니다."""
    
    print("🔍 KittenTTS 모델 구조 분석")
    print("=" * 60)
    
    try:
        # KittenTTS 모델 초기화
        print("모델 로딩 중...")
        model = KittenTTS("KittenML/kitten-tts-nano-0.2")
        
        # 모델 객체의 속성들 확인
        print("\n📋 모델 객체 정보:")
        print(f"모델 타입: {type(model)}")
        print(f"모델 속성들: {dir(model)}")
        
        # ONNX 모델 경로 찾기
        print("\n🔍 ONNX 모델 파일 찾기:")
        
        # Hugging Face 캐시 디렉토리들 확인
        cache_dirs = [
            os.path.expanduser("~/.cache/huggingface"),
            os.path.expanduser("~/.cache"),
            "/tmp"
        ]
        
        onnx_files = []
        for cache_dir in cache_dirs:
            if os.path.exists(cache_dir):
                for root, dirs, files in os.walk(cache_dir):
                    for file in files:
                        if file.endswith('.onnx') and 'kitten' in file.lower():
                            full_path = os.path.join(root, file)
                            onnx_files.append(full_path)
                            print(f"발견된 ONNX 파일: {full_path}")
        
        if not onnx_files:
            print("ONNX 파일을 찾을 수 없습니다. 다른 방법으로 분석을 시도합니다.")
            
            # 모델 객체에서 직접 정보 추출 시도
            if hasattr(model, '_model'):
                print(f"내부 모델 객체: {type(model._model)}")
                print(f"내부 모델 속성: {dir(model._model)}")
            
            if hasattr(model, 'model'):
                print(f"모델 속성: {type(model.model)}")
                print(f"모델 속성들: {dir(model.model)}")
        
        # 모델의 메서드들 확인
        print("\n🔧 사용 가능한 메서드들:")
        methods = [method for method in dir(model) if not method.startswith('_')]
        for method in methods:
            print(f"  - {method}")
        
        # generate 메서드의 정보 확인
        if hasattr(model, 'generate'):
            import inspect
            sig = inspect.signature(model.generate)
            print(f"\n📝 generate 메서드 시그니처:")
            print(f"  {sig}")
        
        # 모델의 입력/출력 정보 추출 시도
        print("\n📊 모델 입력/출력 정보:")
        try:
            # 간단한 테스트 입력으로 모델 구조 파악
            test_text = "Hello"
            test_voice = "expr-voice-2-m"
            
            print(f"테스트 입력: '{test_text}' (음성: {test_voice})")
            
            # 모델 내부 구조 확인
            if hasattr(model, '_model') and hasattr(model._model, 'get_inputs'):
                inputs = model._model.get_inputs()
                outputs = model._model.get_outputs()
                
                print(f"ONNX 입력 노드들:")
                for i, input_node in enumerate(inputs):
                    print(f"  입력 {i}: {input_node.name} - {input_node.shape} - {input_node.type}")
                
                print(f"ONNX 출력 노드들:")
                for i, output_node in enumerate(outputs):
                    print(f"  출력 {i}: {output_node.name} - {output_node.shape} - {output_node.type}")
            
        except Exception as e:
            print(f"모델 구조 분석 중 오류: {e}")
        
        # 모델 크기 정보
        print("\n💾 모델 크기 정보:")
        try:
            # 모델 파일 크기 확인
            if onnx_files:
                for onnx_file in onnx_files:
                    size_mb = os.path.getsize(onnx_file) / (1024 * 1024)
                    print(f"ONNX 파일 크기: {size_mb:.2f} MB")
        except Exception as e:
            print(f"크기 정보 확인 중 오류: {e}")
        
    except Exception as e:
        print(f"모델 분석 중 오류 발생: {e}")

def analyze_onnx_structure(onnx_file_path):
    """ONNX 파일의 구조를 자세히 분석합니다."""
    
    print(f"\n🔬 ONNX 파일 상세 분석: {onnx_file_path}")
    print("=" * 60)
    
    try:
        # ONNX 모델 로드
        onnx_model = onnx.load(onnx_file_path)
        
        # 모델 메타데이터
        print(f"모델 버전: {onnx_model.ir_version}")
        print(f"프로듀서: {onnx_model.producer_name}")
        print(f"프로듀서 버전: {onnx_model.producer_version}")
        
        # 그래프 정보
        graph = onnx_model.graph
        print(f"\n📊 그래프 정보:")
        print(f"노드 수: {len(graph.node)}")
        print(f"입력 수: {len(graph.input)}")
        print(f"출력 수: {len(graph.output)}")
        print(f"초기화자 수: {len(graph.initializer)}")
        
        # 입력 노드들
        print(f"\n📥 입력 노드들:")
        for i, input_node in enumerate(graph.input):
            print(f"  입력 {i}: {input_node.name}")
            if input_node.type.tensor_type:
                shape = []
                for dim in input_node.type.tensor_type.shape.dim:
                    if dim.dim_param:
                        shape.append(dim.dim_param)
                    else:
                        shape.append(dim.dim_value)
                print(f"    형태: {shape}")
        
        # 출력 노드들
        print(f"\n📤 출력 노드들:")
        for i, output_node in enumerate(graph.output):
            print(f"  출력 {i}: {output_node.name}")
            if output_node.type.tensor_type:
                shape = []
                for dim in output_node.type.tensor_type.shape.dim:
                    if dim.dim_param:
                        shape.append(dim.dim_param)
                    else:
                        shape.append(dim.dim_value)
                print(f"    형태: {shape}")
        
        # 주요 연산 노드들
        print(f"\n⚙️ 주요 연산 노드들:")
        op_types = {}
        for node in graph.node:
            op_type = node.op_type
            if op_type in op_types:
                op_types[op_type] += 1
            else:
                op_types[op_type] = 1
        
        for op_type, count in sorted(op_types.items()):
            print(f"  {op_type}: {count}개")
        
        # 모델 크기
        model_size_mb = os.path.getsize(onnx_file_path) / (1024 * 1024)
        print(f"\n💾 모델 크기: {model_size_mb:.2f} MB")
        
    except Exception as e:
        print(f"ONNX 파일 분석 중 오류: {e}")

if __name__ == "__main__":
    analyze_kittentts_model()
    
    # ONNX 파일들을 찾아서 분석
    cache_dirs = [
        os.path.expanduser("~/.cache/huggingface"),
        os.path.expanduser("~/.cache"),
        "/tmp"
    ]
    
    for cache_dir in cache_dirs:
        if os.path.exists(cache_dir):
            for root, dirs, files in os.walk(cache_dir):
                for file in files:
                    if file.endswith('.onnx') and 'kitten' in file.lower():
                        full_path = os.path.join(root, file)
                        analyze_onnx_structure(full_path)
                        break
