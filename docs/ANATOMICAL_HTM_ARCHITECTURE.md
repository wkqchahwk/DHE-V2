# Anatomical HTM-First Architecture

## Core Principle

DHE-v2의 메인은 LLM식 dense generation이 아니라 HTM 기반 예측 아키텍처다.

즉 시스템의 목표는 다음과 같다.

- 가능한 많은 처리를 HTM의 예측 상태에서 미리 준비한다.
- 예측이 충분히 강한 경로는 계산을 생략하거나 축소한다.
- surprise가 높거나 문맥 충돌이 있을 때만 더 무거운 계산을 활성화한다.

이 문서에서 말하는 해부학적 분해는 모두 이 원칙 위에서 정의된다.

## Predictive Compute-Saving Rule

모든 주요 피질/하위피질 모듈은 아래 규칙을 따른다.

1. 먼저 HTM 예측 상태를 읽는다.
2. 예측이 높고 surprise가 낮으면 해당 경로는 `fast path`로 처리한다.
3. 예측이 낮거나 충돌이 있으면 해당 경로만 `full evaluation`로 승격한다.
4. 승격된 결과는 다시 hippocampus, SGW, white matter를 통해 전역에 반영한다.

즉, 계산 자원은 균등하게 쓰지 않고 `prediction error budget`에 따라 배분한다.

## Anatomical Software Partition

### 1. Wernicke-Like Cortex

역할:

- 질문/입력의 의미 해석
- 문장 성분 후보 추출
- 문맥 모호성 해소
- 기억 소환용 cue 생성

HTM 관점:

- 의미 피처 column
- 역할/관계 column
- 문맥 예측 column

자원 절약 규칙:

- 이미 예측된 의미 구조는 재분석하지 않는다.
- surprise가 높은 절/구만 추가 semantic parse를 수행한다.

출력:

- `intent_sdr`
- `semantic_context_sdr`
- `concept_graph`
- `retrieval_cues`

### 2. Broca-Like Cortex

역할:

- preverbal message를 문장 계획으로 바꿈
- 문법 프레임 선택
- 표면 문장 조립

HTM 관점:

- syntactic sequencing columns
- utterance planning columns
- phrase ordering columns

자원 절약 규칙:

- 예측 가능한 문장 구조는 template/frame reuse
- 예측 실패한 슬롯만 lexical search 수행

출력:

- `message_plan`
- `syntax_frame`
- `lexical_plan`
- `utterance_sdr`

### 3. Dorsolateral PFC-Like Controller

역할:

- 목표 유지
- 응답 길이/깊이 제어
- 어떤 하위 경로를 활성화할지 결정

HTM 관점:

- task-set HTM columns
- plan maintenance columns

자원 절약 규칙:

- low-value branch는 탐색하지 않음
- 이미 충족된 하위 목표는 다시 계산하지 않음

출력:

- `goal_state`
- `compute_budget_policy`
- `active_subtasks`

### 4. Orbitofrontal / Ventromedial PFC-Like Policy Layer

역할:

- 답변 적절성
- 안전성
- 응답 성향 조절

HTM 관점:

- valuation columns
- response selection bias columns

자원 절약 규칙:

- 위험/무관 판단이 빠르게 서면 후속 생성 단계 차단
- 낮은 가치의 확장 설명은 생략

출력:

- `response_policy`
- `verbosity_bias`
- `safety_gate`

### 5. ACC-Like Conflict Monitor

역할:

- 의미 충돌 감지
- 문법 계획 충돌 감지
- 자기 수정 필요성 판정

HTM 관점:

- conflict prediction columns
- error monitoring columns

자원 절약 규칙:

- conflict가 없으면 self-check loop 최소화
- conflict가 높을 때만 재계획 수행

출력:

- `conflict_score`
- `repair_required`

### 6. Thalamus / SGW

역할:

- surprise가 높은 신호를 전역 broadcast
- 필요한 정보만 라우팅

HTM 관점:

- global gating board

자원 절약 규칙:

- surprise가 낮은 지역 신호는 전역 broadcast 생략
- selected top-N만 유지

### 7. Hippocampus

역할:

- episodic recall
- pattern separation / completion
- sleep replay

HTM 관점:

- 피질이 놓친 문맥만 보완

자원 절약 규칙:

- cue가 충분하면 local cortical prediction만 사용
- cue 불충분할 때만 full recall path 수행

### 8. Basal Ganglia-Like Gating Layer

역할:

- 어떤 피질 루프를 통과시킬지 선택
- 경쟁하는 답변 계획 중 하나를 선택

HTM 관점:

- action gating columns

자원 절약 규칙:

- 선택되지 않은 경로는 계산 중단

### 9. Amygdala / Limbic Salience Layer

역할:

- 중요도
- 위협/안전
- 감정적 salience bias

HTM 관점:

- salience tags for recall and utterance bias

자원 절약 규칙:

- salience가 낮은 기억은 우선순위 하향

## Suggested Software Modules

- `wernicke.py`
- `broca.py`
- `dlpfc_controller.py`
- `ofc_policy.py`
- `acc_monitor.py`
- `basal_ganglia_gate.py`
- `limbic_salience.py`
- `answering_stack.py`
- `renderer.py`

## Implemented Control Contract

현재 코드베이스는 아래 해부학적 control contract를 1차 반영한 상태다.

- `Wernicke -> DLPFC`
  - 질문을 의미 SDR로 변환하고 DLPFC가 HTM prediction confidence를 측정한다.
- `DLPFC -> Hippocampus / SGW`
  - confidence가 높으면 `fast path`로 깊은 recall을 줄인다.
  - confidence가 낮으면 `full path`로 더 넓은 recall과 repair loop를 허용한다.
- `Limbic -> recall ranking`
  - salience와 cue overlap이 높은 기억을 우선 배치한다.
- `ACC -> repair trigger`
  - 의미 겹침이 낮거나 기억이 부족하면 repair를 요구한다.
- `Basal Ganglia -> response plan selection`
  - 경쟁하는 Broca candidate 중 하나를 선택하고 나머지는 억제한다.
- `OFC/vmPFC -> output policy`
  - groundedness와 conflict 수준을 바탕으로 verbosity와 uncertainty 표현을 조절한다.

핵심은 control layer가 HTM을 대체하지 않는다는 점이다. control layer는 어디에 계산을 쓸지 정할 뿐이고, 예측의 중심은 끝까지 HTM cluster와 그 위에 쌓인 SDR dynamics가 담당한다.

## Current Cluster-Based Status

현재 `DLPFC`, `ACC`, `OFC/vmPFC`, `basal ganglia`, `limbic salience`는 더 이상 순수 rule layer가 아니다.
각 모듈은 내부적으로 `HTMControlRegion`을 가지고 있으며, 이 region은 다음 구조를 따른다.

- `dense feature text -> SDR encoder`
  - `htm.core`의 Spatial Pooler 역할을 직접 복제한 것은 아니지만, sparse active representation을 만드는 전처리 단계로 사용한다.
- `per-region multi-cluster transition memory`
  - 각 region은 여러 `LocalHTMCluster`로 나뉘며, 이것이 Temporal Memory의 간소화된 역할을 맡는다.
- `prediction confidence + burst rate + surprise`
  - region의 상태 읽기 값은 예측 신뢰도, burst 비율, surprise 평균으로 요약된다.

즉 현재 구현은 `htm.core`의 핵심 아이디어인 `sparse representation + sequence prediction + burst on mismatch`를 controller layer까지 확장한 형태다.
현재 `LocalHTMCluster`에는 아래 TM 요소가 직접 들어가 있다.

- `cells per column`
- `predictive cells`
- `winner cell selection`
- `distal segment style synapse groups`
- `active segment / matching segment`
- `bursting on unpredicted columns`

남아 있는 차이는 `htm.core`의 전체 API/최적화/세부 휴리스틱과의 완전 일치 여부다. 즉 원리 차원의 핵심 TM 메커니즘은 이미 들어갔고, 남은 것은 `bit-exact parity`, `cells/segments 세부 규칙`, `공식 테스트셋 수준 검증` 쪽이다.

## Execution Flow

1. Wernicke가 의미 cue를 만든다.
2. DLPFC가 현재 목표와 계산 budget을 정한다.
3. Hippocampus/SGW가 관련 기억을 회수한다.
4. ACC가 충돌 여부를 본다.
5. Broca가 preverbal message를 syntax frame으로 바꾼다.
6. Basal ganglia-like gate가 경쟁하는 응답 계획 중 하나를 선택한다.
7. Renderer가 최종 문자 출력을 만든다.

## HTM-First Optimization Targets

### Fast Path

- predicted semantic parse reuse
- predicted syntax frame reuse
- predicted lexical slot reuse
- low-surprise branch skipping

### Full Path

- conflict repair
- long-range recall
- explanation expansion
- novel composition

## Near-Term Implementation Order

1. `scheduler.py`까지 fast-path skip contract를 전파해 cluster-level dormant skipping을 실제 실행 경로에 넣는다.
2. `sgw.py`에 prediction-driven broadcast suppression을 추가한다.
3. `wernicke.py`와 `broca.py`를 HTM subcluster 단위로 더 세분화한다.
4. controller layer를 sleep consolidation telemetry와 연결해 잘못된 fast path를 다음 수면 주기에 교정한다.
