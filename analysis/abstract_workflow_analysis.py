import onnx
import os
from collections import defaultdict, deque

def analyze_abstract_workflow():
    """KittenTTS의 추상화된 연산 순서를 분석합니다."""
    
    # ONNX 파일 경로
    onnx_path = "/Users/yeongtaehwang/.cache/huggingface/hub/models--KittenML--kitten-tts-nano-0.2/snapshots/4f483883a4070d05f32ecc8784f3045253ec51f0/kitten_tts_nano_v0_2.onnx"
    
    print("🔄 KittenTTS 추상화된 연산 순서 분석")
    print("=" * 80)
    
    try:
        # ONNX 모델 로드
        model = onnx.load(onnx_path)
        graph = model.graph
        
        # 노드 간 연결 관계 분석
        print("📊 노드 연결 관계 분석 중...")
        node_connections = analyze_node_connections(graph)
        
        # 추상화된 워크플로우 추출
        print("\n🔄 추상화된 연산 순서:")
        workflow = extract_abstract_workflow(graph, node_connections)
        
        # 각 단계별 상세 분석
        print("\n📋 단계별 상세 분석:")
        analyze_workflow_stages(workflow, graph)
        
        # 데이터 흐름 시각화
        print("\n🌊 데이터 흐름 요약:")
        visualize_data_flow(workflow)
        
    except Exception as e:
        print(f"분석 중 오류 발생: {e}")

def analyze_node_connections(graph):
    """노드 간 연결 관계를 분석합니다."""
    connections = {}
    input_to_node = defaultdict(list)
    output_to_node = defaultdict(list)
    
    # 각 노드의 입력/출력 매핑
    for i, node in enumerate(graph.node):
        connections[i] = {
            'name': node.name,
            'op_type': node.op_type,
            'inputs': list(node.input),
            'outputs': list(node.output)
        }
        
        # 입력에서 노드로의 매핑
        for input_name in node.input:
            input_to_node[input_name].append(i)
        
        # 출력에서 노드로의 매핑
        for output_name in node.output:
            output_to_node[output_name].append(i)
    
    return {
        'connections': connections,
        'input_to_node': input_to_node,
        'output_to_node': output_to_node
    }

def extract_abstract_workflow(graph, node_connections):
    """추상화된 워크플로우를 추출합니다."""
    
    # 주요 연산 패턴 식별
    workflow_stages = []
    
    # 1. 입력 처리 단계
    input_stage = identify_input_processing(graph, node_connections)
    workflow_stages.append(('입력 처리', input_stage))
    
    # 2. 텍스트 인코딩 단계
    text_encoding_stage = identify_text_encoding(graph, node_connections)
    workflow_stages.append(('텍스트 인코딩', text_encoding_stage))
    
    # 3. 스타일 처리 단계
    style_stage = identify_style_processing(graph, node_connections)
    workflow_stages.append(('스타일 처리', style_stage))
    
    # 4. 시퀀스 모델링 단계
    sequence_stage = identify_sequence_modeling(graph, node_connections)
    workflow_stages.append(('시퀀스 모델링', sequence_stage))
    
    # 5. 오디오 생성 단계
    audio_stage = identify_audio_generation(graph, node_connections)
    workflow_stages.append(('오디오 생성', audio_stage))
    
    # 6. 후처리 단계
    postprocess_stage = identify_postprocessing(graph, node_connections)
    workflow_stages.append(('후처리', postprocess_stage))
    
    return workflow_stages

def identify_input_processing(graph, connections):
    """입력 처리 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['Gather', 'Reshape', 'Unsqueeze']:
            # 입력 텐서 형태 변환 관련
            if any('input' in inp.lower() for inp in node.input):
                stage_nodes.append({
                    'op_type': node.op_type,
                    'description': '입력 텐서 형태 변환'
                })
    
    return stage_nodes

def identify_text_encoding(graph, connections):
    """텍스트 인코딩 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['MatMul', 'MatMulInteger', 'LayerNormalization']:
            # 임베딩 및 인코딩 관련
            stage_nodes.append({
                'op_type': node.op_type,
                'description': '텍스트 임베딩 및 인코딩'
            })
    
    return stage_nodes

def identify_style_processing(graph, connections):
    """스타일 처리 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['Conv', 'ConvInteger', 'InstanceNormalization']:
            # 스타일 관련 처리
            stage_nodes.append({
                'op_type': node.op_type,
                'description': '음성 스타일 특성 추출'
            })
    
    return stage_nodes

def identify_sequence_modeling(graph, connections):
    """시퀀스 모델링 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['DynamicQuantizeLSTM', 'Loop', 'Where']:
            # 시퀀스 모델링 관련
            stage_nodes.append({
                'op_type': node.op_type,
                'description': '시퀀스 모델링 및 시간적 의존성 처리'
            })
    
    return stage_nodes

def identify_audio_generation(graph, connections):
    """오디오 생성 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['ConvTranspose', 'Sin', 'Cos', 'Tanh']:
            # 오디오 생성 관련
            stage_nodes.append({
                'op_type': node.op_type,
                'description': '오디오 파형 생성'
            })
    
    return stage_nodes

def identify_postprocessing(graph, connections):
    """후처리 단계를 식별합니다."""
    stage_nodes = []
    
    for i, node in enumerate(graph.node):
        if node.op_type in ['Clip', 'Cast', 'Reshape']:
            # 후처리 관련
            if any('output' in out.lower() for out in node.output):
                stage_nodes.append({
                    'op_type': node.op_type,
                    'description': '출력 형태 변환 및 정규화'
                })
    
    return stage_nodes

def analyze_workflow_stages(workflow, graph):
    """각 워크플로우 단계를 상세 분석합니다."""
    
    for stage_name, stage_nodes in workflow:
        print(f"\n  🔹 {stage_name}:")
        
        if not stage_nodes:
            print(f"    - 기본 처리 단계")
            continue
            
        # 주요 연산 타입별 그룹화
        op_groups = defaultdict(list)
        for node in stage_nodes:
            op_groups[node['op_type']].append(node['description'])
        
        for op_type, descriptions in op_groups.items():
            unique_descriptions = list(set(descriptions))
            print(f"    - {op_type}: {len(descriptions)}개")
            for desc in unique_descriptions:
                print(f"      • {desc}")

def visualize_data_flow(workflow):
    """데이터 흐름을 시각화합니다."""
    
    print("\n  📥 입력 데이터:")
    print("    • 텍스트 토큰 ID (input_ids)")
    print("    • 음성 스타일 임베딩 (style, 256차원)")
    print("    • 음성 속도 제어 (speed, 1차원)")
    
    print("\n  🔄 처리 파이프라인:")
    for i, (stage_name, stage_nodes) in enumerate(workflow):
        arrow = "→" if i < len(workflow) - 1 else ""
        print(f"    {i+1}. {stage_name} {arrow}")
    
    print("\n  📤 출력 데이터:")
    print("    • 오디오 파형 (waveform)")
    print("    • 음성 지속 시간 (duration)")
    
    print("\n  ⚡ 주요 특징:")
    print("    • 양자화된 연산으로 CPU 최적화")
    print("    • 하이브리드 아키텍처 (CNN + LSTM + Attention)")
    print("    • 실시간 스트리밍 지원")
    print("    • 다양한 음성 스타일 제어 가능")

if __name__ == "__main__":
    analyze_abstract_workflow()
