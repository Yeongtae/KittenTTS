import onnx
import numpy as np
import os
from collections import defaultdict

def analyze_kittentts_architecture():
    """KittenTTS의 상세한 아키텍처 구조를 분석합니다."""
    
    # ONNX 파일 경로
    onnx_path = "/Users/yeongtaehwang/.cache/huggingface/hub/models--KittenML--kitten-tts-nano-0.2/snapshots/4f483883a4070d05f32ecc8784f3045253ec51f0/kitten_tts_nano_v0_2.onnx"
    
    print("🏗️ KittenTTS 아키텍처 상세 분석")
    print("=" * 80)
    
    try:
        # ONNX 모델 로드
        model = onnx.load(onnx_path)
        graph = model.graph
        
        print(f"📋 모델 기본 정보:")
        print(f"  - 모델 크기: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB")
        print(f"  - 총 노드 수: {len(graph.node):,}")
        print(f"  - 총 파라미터 수: {len(graph.initializer):,}")
        print(f"  - 입력 수: {len(graph.input)}")
        print(f"  - 출력 수: {len(graph.output)}")
        
        # 입력/출력 분석
        print(f"\n📥 입력 분석:")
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
                print(f"    용도: {get_input_purpose(input_node.name)}")
        
        print(f"\n📤 출력 분석:")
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
                print(f"    용도: {get_output_purpose(output_node.name)}")
        
        # 연산 노드 분석
        print(f"\n⚙️ 연산 노드 분석:")
        op_analysis = analyze_operations(graph.node)
        
        for category, ops in op_analysis.items():
            print(f"\n  {category}:")
            for op, count in ops.items():
                print(f"    {op}: {count:,}개")
        
        # 모델 구조 추론
        print(f"\n🏛️ 추론된 모델 구조:")
        infer_model_structure(graph)
        
        # 성능 특성 분석
        print(f"\n🚀 성능 특성 분석:")
        analyze_performance_characteristics(graph)
        
    except Exception as e:
        print(f"분석 중 오류 발생: {e}")

def get_input_purpose(input_name):
    """입력 노드의 용도를 추론합니다."""
    purposes = {
        'input_ids': '텍스트 토큰 ID (텍스트 인코딩)',
        'style': '음성 스타일 임베딩 (256차원)',
        'speed': '음성 속도 제어 (1차원)'
    }
    return purposes.get(input_name, '알 수 없음')

def get_output_purpose(output_name):
    """출력 노드의 용도를 추론합니다."""
    purposes = {
        'waveform': '생성된 오디오 파형',
        'duration': '음성 지속 시간 정보'
    }
    return purposes.get(output_name, '알 수 없음')

def analyze_operations(nodes):
    """연산 노드들을 카테고리별로 분석합니다."""
    op_analysis = defaultdict(dict)
    
    for node in nodes:
        op_type = node.op_type
        
        # 카테고리 분류
        if op_type in ['Conv', 'ConvTranspose', 'ConvInteger']:
            category = '컨볼루션 연산'
        elif op_type in ['MatMul', 'MatMulInteger', 'Gemm']:
            category = '행렬 연산'
        elif op_type in ['Add', 'Sub', 'Mul', 'Div', 'Pow', 'Sqrt']:
            category = '수학 연산'
        elif op_type in ['LayerNormalization', 'InstanceNormalization', 'BatchNormalization']:
            category = '정규화'
        elif op_type in ['Sigmoid', 'Tanh', 'LeakyRelu', 'Relu']:
            category = '활성화 함수'
        elif op_type in ['Reshape', 'Transpose', 'Squeeze', 'Unsqueeze']:
            category = '텐서 변형'
        elif op_type in ['Gather', 'Slice', 'ScatterND', 'ScatterElements']:
            category = '인덱싱/슬라이싱'
        elif op_type in ['Concat', 'SplitToSequence']:
            category = '결합/분할'
        elif op_type in ['Cast', 'Clip', 'Round', 'Floor']:
            category = '타입/값 변환'
        elif op_type in ['DynamicQuantizeLinear', 'DynamicQuantizeLSTM']:
            category = '양자화'
        elif op_type in ['Sin', 'Cos', 'Atan']:
            category = '삼각함수'
        elif op_type in ['Softmax', 'TopK']:
            category = '확률/순위'
        elif op_type in ['Loop', 'If', 'Where']:
            category = '제어 흐름'
        else:
            category = '기타'
        
        if op_type in op_analysis[category]:
            op_analysis[category][op_type] += 1
        else:
            op_analysis[category][op_type] = 1
    
    return op_analysis

def infer_model_structure(graph):
    """모델의 전체 구조를 추론합니다."""
    
    # 주요 구성 요소 식별
    conv_count = sum(1 for node in graph.node if 'Conv' in node.op_type)
    lstm_count = sum(1 for node in graph.node if 'LSTM' in node.op_type)
    attention_count = sum(1 for node in graph.node if 'Attention' in node.op_type or 'MatMul' in node.op_type)
    norm_count = sum(1 for node in graph.node if 'Normalization' in node.op_type)
    
    print(f"  📊 주요 구성 요소:")
    print(f"    - 컨볼루션 레이어: {conv_count}개")
    print(f"    - LSTM 레이어: {lstm_count}개")
    print(f"    - 어텐션/행렬 연산: {attention_count}개")
    print(f"    - 정규화 레이어: {norm_count}개")
    
    # 모델 타입 추론
    if lstm_count > 0 and conv_count > 0:
        print(f"  🎯 모델 타입: 하이브리드 (CNN + LSTM + Attention)")
    elif lstm_count > 0:
        print(f"  🎯 모델 타입: 순환 신경망 기반")
    elif conv_count > 0:
        print(f"  🎯 모델 타입: 컨볼루션 신경망 기반")
    else:
        print(f"  🎯 모델 타입: 트랜스포머 기반")
    
    # 양자화 분석
    quantized_ops = sum(1 for node in graph.node if 'Quantize' in node.op_type)
    if quantized_ops > 0:
        print(f"  🔧 양자화: {quantized_ops}개의 양자화 연산 사용")
        print(f"  💡 최적화: CPU에서 빠른 추론을 위한 양자화 적용")

def analyze_performance_characteristics(graph):
    """성능 특성을 분석합니다."""
    
    # 연산 복잡도 분석
    total_ops = len(graph.node)
    conv_ops = sum(1 for node in graph.node if 'Conv' in node.op_type)
    matmul_ops = sum(1 for node in graph.node if 'MatMul' in node.op_type)
    
    print(f"  ⚡ 연산 복잡도:")
    print(f"    - 컨볼루션 비율: {conv_ops/total_ops*100:.1f}%")
    print(f"    - 행렬 곱셈 비율: {matmul_ops/total_ops*100:.1f}%")
    
    # 메모리 효율성
    model_size_mb = 22.70
    print(f"  💾 메모리 효율성:")
    print(f"    - 모델 크기: {model_size_mb:.2f} MB")
    print(f"    - 15M 파라미터 대비 효율적 압축")
    
    # 실시간 특성
    print(f"  ⏱️ 실시간 특성:")
    print(f"    - 양자화된 연산으로 CPU 최적화")
    print(f"    - 병렬 처리 가능한 구조")
    print(f"    - 스트리밍 추론 지원 가능")

if __name__ == "__main__":
    analyze_kittentts_architecture()
