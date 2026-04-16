# DHE-v2 System TODO

## Status Summary

이 문서는 현재 저장소 기준 진행 현황을 반영한 시스템 TODO다.

- `Completed`: 구현 및 기본 검증까지 끝난 항목
- `In Progress`: 일부 구현됐지만 시스템 수준으로는 아직 미완성인 항목
- `Open`: 아직 본격적으로 시작하지 않았거나 핵심 부분이 남은 항목

## P0: Immediate Bottlenecks

- `[Completed]` `src/dhe_v2/encoder.py`
  - sparse input path 추가
  - NumPy backend 추가
  - Python fallback 유지
  - 남은 일:
    - Triton/CUDA projection kernel
    - approximate top-k

- `[Completed]` `src/dhe_v2/white_matter.py`
  - dense recurrent path 대신 sparse fan-in 구조 도입
  - NumPy backend 추가
  - Python fallback 유지
  - 남은 일:
    - PyTorch/Triton backend
    - 더 공격적인 blocked/sparse matvec

- `[Completed]` `src/dhe_v2/hippocampus.py`
  - clone/anchor/workspace 기반 인덱스 추가
  - bit-level inverted posting index 추가
  - replay full-buffer scan 의존도 축소
  - 남은 일:
    - ANN/vector DB 연동
    - learned retrieval score

## P1: Scaling Risks

- `[Open]` `src/dhe_v2/scheduler.py`
  - cluster batch processing
  - per-cluster state sharding
  - event-driven skip path

- `[In Progress]` `src/dhe_v2/htm.py`
  - 완료:
    - transition pruning
    - per-bit top transition 유지
    - sleep structural consolidation
    - TM-style `cells per column`
    - `winner cell`
    - `distal segment` style local synapse groups
    - `active/matching segment` 기반 예측
  - 남은 일:
    - `htm.core` 파라미터/행동 parity 정교화
    - 더 강한 per-source fan-out hard cap
    - cluster-level memory budget
    - sleep에서 전역 pruning 정책 세분화

- `[Open]` `src/dhe_v2/sgw.py`
  - 완료:
    - gate floor 적응
  - 남은 일:
    - hashed novelty summary
    - history reservoir sampling
    - recent/long-term novelty 분리

## P1: Architectural Vulnerabilities

- `[In Progress]` Time contract drift
  - 완료:
    - strict tick-based update contract
    - sleep cycle 진입점 분리
  - 남은 일:
    - active/sleep scheduler 완전 분리
    - explicit phase assertions
    - replay event schema versioning

- `[In Progress]` Pattern completion over-dominance
  - 완료:
    - low-confidence clone recall 차단
  - 남은 일:
    - cue preservation floor
    - completion confidence threshold
    - mismatch 기반 input override

- `[In Progress]` Clone explosion
  - 완료:
    - clone pruning during sleep
  - 남은 일:
    - clone reuse pressure
    - entropy-driven anchor resizing
    - clone budget telemetry

- `[In Progress]` Long-term pattern contamination
  - 완료:
    - low-support pattern pruning
  - 남은 일:
    - support 외 surprise 감소 조건
    - held-out replay validation
    - quarantine/promote 단계

## P1: Cortical Language Architecture

- `[Open]` Wernicke-like cortical region
  - 목표:
    - 입력 텍스트를 의미 단위와 문맥 단위로 분해하는 피질기둥 영역 추가
    - HTM cluster들을 “언어 이해 지도”처럼 역할 분리
  - 구현 항목:
    - semantic feature columns
    - phrase/role/context disambiguation columns
    - question type detection
    - memory recall cue generation for hippocampus/SGW
  - 출력 계약:
    - `intent_sdr`
    - `semantic_context_sdr`
    - `query_constraints`
    - `concept_graph`
    - `message_seed`
  - HTM-first optimization:
    - predicted semantic parse reuse
    - low-surprise clause skip
    - selective disambiguation only on conflict

- `[Open]` Broca-like cortical region
  - 목표:
    - 회상된 패턴과 의미 제약을 받아 사람이 실제로 문장을 구성하듯 답변 계획, 문법화, 표면 문장 생성을 담당하는 피질기둥 영역 추가
  - 구현 항목:
    - response planning columns
    - preverbal message assembly
    - syntax frame selection
    - lexical selection
    - utterance assembly loop
    - answer confidence and stop condition
  - 출력 계약:
    - `message_plan`
    - `syntax_frame`
    - `lexical_plan`
    - `response_plan_sdr`
    - `utterance_sdr`
    - `verbal_output_tokens`
  - HTM-first optimization:
    - predicted syntax frame reuse
    - lexical slot fill only when prediction confidence is low
    - surface realization fast path for common constructions

- `[Open]` Wernicke <-> Broca loop
  - 목표:
    - 이해와 산출이 단방향이 아니라 반복 루프를 통해 정교화되도록 연결
  - 구현 항목:
    - semantic parse -> retrieval -> response plan -> self-check loop
    - mismatch correction path
    - SGW broadcast를 통한 전역 문맥 공유

- `[Open]` Human-like sentence production pipeline
  - 목표:
    - 프로젝트의 문자 디코딩 방식이 “생각 수집 -> 개념 정리 -> 문법 구조 선택 -> 표면 문장 구성 -> 문자 출력” 과정과 동일한 단계 구조를 따르도록 설계
  - 구현 항목:
    - intent formation stage
    - concept assembly stage
    - preverbal message stage
    - syntactic framing stage
    - lexical selection stage
    - surface realization stage
    - orthographic rendering stage
  - 참고 문서:
    - `docs/LANGUAGE_PRODUCTION_PLAN.md`
    - `docs/ANATOMICAL_HTM_ARCHITECTURE.md`

## P1: Anatomical Control Architecture

- `[In Progress]` Dorsolateral PFC-like controller
  - 목표:
    - 현재 과제와 응답 목표를 유지하고 계산 budget을 분배
  - 구현 항목:
    - 완료:
      - `dlpfc_controller.py`
      - HTM region 내부 클러스터화
      - prediction confidence 기반 `fast` / `full` path 결정
      - memory item budget 결정
    - 남은 일:
      - scheduler-level cluster skip 연결
      - subgoal maintenance를 다중 HTM trace로 강화
      - long-horizon plan cache

- `[In Progress]` Orbitofrontal / Ventromedial policy controller
  - 목표:
    - 답변의 가치, 적절성, verbosity, 안전성 정책 조절
  - 구현 항목:
    - 완료:
      - `ofc_policy.py`
      - HTM region 내부 클러스터화
      - groundedness/conflict 기반 verbosity 조절
      - hedged answer policy
    - 남은 일:
      - response value scoring 세분화
      - safety policy 분리
      - task-conditioned answer depth

- `[In Progress]` ACC-like conflict monitor
  - 목표:
    - 의미 충돌, 문법 충돌, recall mismatch를 감지해 재계획 트리거
  - 구현 항목:
    - 완료:
      - `acc_monitor.py`
      - HTM region 내부 클러스터화
      - semantic/recall/syntax conflict score
      - repair trigger
    - 남은 일:
      - mismatch escalation 정교화
      - contradiction trace 저장
      - sleep-time repair feedback

- `[In Progress]` Basal ganglia-like gate
  - 목표:
    - 경쟁하는 response plan 중 하나를 선택하고 나머지 경로 계산을 억제
  - 구현 항목:
    - 완료:
      - `basal_ganglia_gate.py`
      - HTM region 내부 클러스터화
      - response plan competition
      - winner-take-most selection
    - 남은 일:
      - route suppression을 scheduler와 연결
      - multi-plan search budget
      - utterance-level re-gating

## P1: Hardcoded Old-Cortex / Limbic Modules

- `[Open]` Hardcoded allocortex/paleocortex controller layer
  - 목표:
    - 완전 학습형이 아닌 일부 구피질/변연계 기능을 하드코딩 모듈로 구현해 답변 정책에 반영
  - 후보 모듈:
    - salience evaluator
    - curiosity / novelty bias
    - threat / safety filter
    - relevance gate
    - goal persistence controller
  - 해부학적 매핑:
    - allocortex / paleocortex inspired heuristic layer
    - HTM main loop의 상위 policy만 조정하고 직접 문장 생성을 담당하지 않음

- `[Open]` Hippocampus-facing hardcoded memory controller
  - 목표:
    - 어떤 기억을 우선 소환할지, 어떤 replay를 강화할지 rule-based policy로 제어
  - 구현 항목:
    - recall priority rules
    - emotionally/salient weighted recall
    - conflict suppression between competing memories

- `[Open]` Answer policy controller
  - 목표:
    - 구피질/변연계 모듈이 브로카 출력 전에 응답 성향을 조절
  - 구현 항목:
    - concise vs detailed mode bias
    - safe refusal path
    - uncertainty expression policy
    - repetition suppression

- `[In Progress]` Limbic salience layer
  - 목표:
    - 기억 회수와 발화 계획에 salience bias를 부여
  - 구현 항목:
    - 완료:
      - `limbic_salience.py`
      - HTM region 내부 클러스터화
      - focus/cue overlap 기반 recall weighting
      - source tick bias
    - 남은 일:
      - novelty prioritization
      - low-salience suppression
      - sleep-derived salience consolidation

## P1: HTM-First Compute Saving

- `[In Progress]` Predictive compute budget
  - 목표:
    - HTM 예측 신뢰도가 높은 경로는 계산을 생략하거나 축소
  - 구현 항목:
    - 완료:
      - per-question prediction confidence
      - controller layer HTM telemetry
      - skip path criteria
      - deep recall 축소
      - hippocampus completion fast path
    - 남은 일:
      - per-module prediction confidence
      - SGW broadcast suppression
      - scheduler cluster skip 세분화

- `[In Progress]` Fast path / full path scheduler
  - 목표:
    - semantic parse, recall, syntax framing, rendering 모두 동일한 계산 정책을 따르도록 통일
  - 구현 항목:
    - 완료:
      - fast semantic path
      - full recall path
      - repair-only recomputation entry
      - shared engine completion fast path
    - 남은 일:
      - fast syntax frame reuse를 HTM 예측과 직접 연결
      - render verification skip rule
      - cluster-level full-path escalation

- `[In Progress]` Prediction-driven cluster activation
  - 목표:
    - 모든 HTM cluster를 항상 돌리지 않고 필요한 cluster만 활성화
  - 구현 항목:
    - 완료:
      - predicted-active cluster mask
      - dormant cluster skipping
      - surprise-triggered wake-up
      - periodic dormant recheck
    - 남은 일:
      - cluster routing granularity 향상
      - SGW-selected cluster feedback
      - sleep 이후 activation prior 재보정

## P2: Data Pipeline Risks

- `[In Progress]` `src/dhe_v2/data.py`
  - 완료:
    - validation-first workflow
    - streaming record iteration 경로 추가
  - 남은 일:
    - large JSON size warning
    - chunked parsing 전략 명시
    - memory budget based validation

- `[Open]` `src/dhe_v2/text_adapter.py`
  - 완료:
    - hashed text vectorizer
  - 남은 일:
    - pretrained embedding adapter
    - section/title channel 분리
    - collision metrics 기록
    - Wernicke/Broca 전용 입력 channel 분리
    - syntax cue / discourse cue adapter

## P2: Quality and Experimentation Gaps

- `[Open]` Reconstruction benchmark
  - masked corruption benchmark
  - top-down completion precision/recall
  - sleep 전후 비교

- `[Open]` Language-function benchmark
  - Wernicke-like understanding accuracy
  - Broca-like response assembly accuracy
  - retrieval-to-answer consistency
  - question answering success rate on textbook + QA corpus

- `[Completed]` Sleep consolidation
  - replay-driven HTM reinforcement
  - white matter replay
  - structural plasticity during sleep

- `[Open]` Observability
  - 현재 있는 것:
    - mean surprise
    - replay size
    - reservoir norm
    - sleep metrics 일부
  - 남은 일:
    - clone utilization
    - CA1 recall hit rate
    - SGW saturation rate
    - run report JSON
    - Wernicke parse confidence
    - Broca plan confidence
    - old-cortex salience traces

## P2: Answering Stack

- `[Open]` Non-LLM answer execution path
  - 목표:
    - “질문 입력 -> 이해 -> 기억 소환 -> 생각 정리 -> 문법 구성 -> 문장 산출” 전체 경로를 프로젝트 내부 모듈로 완성
  - 구현 항목:
    - question ingestion API
    - Wernicke semantic parse stage
    - hippocampal recall stage
    - message planning stage
    - syntax framing stage
    - Broca response planner
    - token/string renderer

- `[Open]` Response renderer
  - 목표:
    - SDR/plan 상태를 실제 텍스트 답변으로 변환하되, 사람형 발화 조립 과정을 반영
  - 구현 항목:
    - controlled template renderer
    - slot filling from recalled facts
    - grammatical linearization
    - sentence stitching
    - final verification pass

## P3: Codebase Hygiene

- `[Open]` `__pycache__` 정리
  - `.gitignore`는 있으나 산출물 정리는 아직 안 함

- `[Open]` 문서/구현 drift 방지
  - config snapshot 문서화
  - release checklist
  - TRD/spec/code alignment pass

## Recommended Next Actions

1. `docs/ANATOMICAL_HTM_ARCHITECTURE.md` 기준으로 DLPFC/ACC/basal ganglia/limbic 모듈의 입출력 계약을 정의한다.
2. HTM 예측 신뢰도 기반 fast path / full path scheduler를 넣는다.
3. controller HTM region을 `cells/segments` 수준으로 더 `htm.core`에 가깝게 세분화한다.
4. reconstruction benchmark와 language-function benchmark를 추가한다.
