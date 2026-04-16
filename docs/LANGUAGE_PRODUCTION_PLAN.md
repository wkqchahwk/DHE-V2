# Human-Like Language Production Plan

## Goal

이 프로젝트의 텍스트 디코딩은 일반적인 LLM의 직접 토큰 예측과 다르게, 사람이 실제로 생각을 모으고 문법적으로 문장을 구성한 뒤 발화하는 과정과 최대한 유사한 단계 구조를 가져야 한다.

핵심 원칙은 다음과 같다.

- 답변은 바로 생성되지 않는다.
- 먼저 의미와 의도가 정리된다.
- 그 다음 문법적 구조가 선택된다.
- 마지막으로 표면 문장과 문자 열이 조립된다.

## Target Production Pipeline

### 1. Intent Formation

질문을 받으면 시스템은 즉시 단어를 뱉지 않고 먼저 의도 상태를 만든다.

- 질문 유형 분류
- 답변 목적 결정
- 필요한 기억 범위 선택
- 답변 길이, 확신도, 안전성 정책 결정

출력:

- `intent_sdr`
- `response_mode`
- `retrieval_scope`

### 2. Concept Assembly

Wernicke-like 영역과 hippocampus가 협력해 답변에 필요한 개념 단위를 모은다.

- 핵심 개념
- 보조 개념
- 시간/인과/비교 관계
- 생략 가능한 정보와 반드시 포함해야 할 정보

출력:

- `concept_graph`
- `fact_slots`
- `priority_concepts`

### 3. Preverbal Message

사람이 말하기 전에 머릿속에서 “무슨 말을 할지”를 비언어적으로 정리하는 단계에 해당한다.

- 답변의 중심 주장
- 근거 순서
- 예시 포함 여부
- 문장 수 대략 결정

출력:

- `message_plan`
- `claim_sequence`
- `support_sequence`

### 4. Syntactic Framing

Broca-like 영역이 preverbal message를 문법 구조로 바꾼다.

- 평서/의문/설명/비교 구조 선택
- 주어/서술어/목적어/수식어 슬롯 배치
- 절과 문장 경계 결정
- 접속 구조 및 종결 형식 선택

출력:

- `syntax_frame`
- `sentence_templates`
- `slot_binding_plan`

### 5. Lexical Selection

문법 슬롯에 실제 단어와 표현을 채운다.

- 개념에 맞는 어휘 선택
- 중복 억제
- 난이도와 톤 조절
- 도메인 용어와 일반어 균형 조정

출력:

- `lexical_plan`
- `selected_terms`
- `style_constraints`

### 6. Surface Realization

표면 문장으로 조립한다.

- 조사/어미/접속어 결정
- 문장 길이 조절
- 지역적 문법 일치 확인
- 읽기 쉬운 순서로 선형화

출력:

- `utterance_plan`
- `surface_sentence_units`

### 7. Orthographic Rendering

최종적으로 문자 단위 출력으로 변환한다.

- 띄어쓰기
- 문장 부호
- 줄바꿈
- 최종 정합성 확인

출력:

- `verbal_output_text`

## Mapping to This Project

### Wernicke-like Region

담당:

- 질문 이해
- 의미 구조 추출
- retrieval cue 생성
- concept graph 생성

### Hippocampus + SGW

담당:

- 관련 기억 소환
- 경쟁 기억 조정
- 전역 맥락 제공

### Broca-like Region

담당:

- message plan 생성
- syntax frame 선택
- lexical selection
- surface realization

### Old-Cortex / Limbic Controllers

담당:

- salience weighting
- uncertainty policy
- relevance gate
- safe response policy
- verbosity bias

## Why This Matters

이 구조를 따를 경우, 프로젝트는 단순 next-token generator가 아니라 다음 특성을 갖는다.

- 생각과 문장 구성이 분리된다.
- 기억 소환과 문장 생성의 책임이 분리된다.
- 문법 오류와 의미 오류를 별도 단계에서 다룰 수 있다.
- 사람형 언어 생산 모델에 더 가까워진다.

## Required New Modules

- `wernicke.py`
- `broca.py`
- `language_controller.py`
- `renderer.py`
- `answering_stack.py`

## Recommended Build Order

1. `intent_sdr`, `concept_graph`, `message_plan`, `syntax_frame` 타입 정의
2. Wernicke-like semantic parser 구현
3. Broca-like sentence planner 구현
4. controlled renderer 구현
5. 질문 -> 기억 -> 문장화 -> 문자열 출력 end-to-end 경로 연결
