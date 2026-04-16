# Technical Requirements Document

## Document Control

| Field | Value |
| --- | --- |
| Document Title | DHE-v2 Technical Requirements Document |
| Project Name | DHE-v2 |
| Version | v0.1 |
| Status | Draft |
| Owner | Daniel / Project DHE-v2 |
| Primary Audience | Research Engineering, Systems Engineering, Applied AI |
| Last Updated | 2026-04-15 |
| Related Documents | `docs/IMPLEMENTATION_SPEC.md`, `docs/DATA_PIPELINE.md`, `README.md` |

## 1. Executive Summary

DHE-v2는 인간 신피질의 국소 시계열 예측과 시상 기반 전역 게이팅을 결합한 비-역전파 학습형 인지 아키텍처다. 본 시스템은 다수의 HTM 기반 피질 모듈, Sparse Global Workspace(SGW)로서의 시상 모듈, 장거리 전달을 담당하는 IP-ESN 백색질, 그리고 수면 재생 기반 해마 모듈을 결합하여 연속 시계열 데이터에 대한 예측, 복원, 맥락 통합을 수행한다.

본 문서의 목적은 연구 아이디어를 구현 계약으로 변환하는 것이다. 특히 시간 동기화, SDR 인터페이스, 데이터 적재 규격, 학습 책임 분리, 시스템 성능 한계를 명확히 하여 MVP부터 확장 단계까지 일관된 개발 기준을 제공한다.

## 2. Problem Statement

기존 대규모 딥러닝 시스템은 높은 표현력을 가지지만, 다음 한계를 가진다.

- 연속 시계열의 국소 패턴 기억과 전역 맥락 통합이 하나의 가중치 공간에 과도하게 결합된다.
- 학습 과정이 역전파와 대규모 배치 업데이트에 강하게 의존한다.
- 입력 누락, 노이즈, 비동기 이벤트에 대한 구조적 복원력이 제한적이다.
- 장기 기억 통합과 실시간 처리 경로가 분리되어 있지 않다.

DHE-v2는 위 문제를 해결하기 위해 `국소 예측`, `전역 게이팅`, `동적 장거리 라우팅`, `수면 재생 기반 통합`을 명시적으로 분리한 아키텍처를 제안한다.

## 3. Goals

- 비-역전파 기반으로 시계열 연속성 학습이 가능한 프로토타입을 구현한다.
- 희소 분산 표현(SDR)을 전 모듈 간 공통 인터페이스로 사용한다.
- 시상-SGW를 통해 예측 오차와 중요도 중심의 전역 게이팅을 구현한다.
- 해마 replay를 통해 offline consolidation 경로를 분리한다.
- 입력 누락 및 노이즈 조건에서 baseline 대비 높은 복원력을 확보한다.
- 단일 GPU 환경에서도 실험 가능한 MVP를 우선 완성한다.

## 4. Non-Goals

- 생물학적으로 완전한 피질 회로 시뮬레이션 구현
- 최초 버전에서의 멀티 GPU 분산 학습 완성
- 최초 버전에서의 멀티모달 production encoder 통합 완료
- 실시간 서비스 배포 수준의 latency 최적화
- 외부 생물학 모델의 발화 순서를 완전 재현하는 수준의 정밀 모델링

## 5. Scope

### In Scope

- Dense-to-SDR 인코더
- HTM 기반 국소 피질 클러스터
- Sparse Global Workspace 기반 시상 게이팅
- IP-ESN 기반 백색질 동역학
- 해마 replay 버퍼 및 sleep consolidation 루프
- 텍스트 중심 데이터 적재 및 검증 파이프라인
- synthetic sequence와 text-like corpus 기반 MVP 평가

### Out of Scope

- 비디오 및 오디오 production 모델 완전 연동
- 대규모 분산 인프라 자동화
- GUI 기반 연구 도구
- 모델 서빙 API와 운영 모니터링 플랫폼의 완성형 구축

## 6. Assumptions

- 초기 학습 및 실험 환경은 Google Colab의 단일 A100 GPU를 상정한다.
- MVP 단계에서는 텍스트 데이터를 우선 대상으로 한다.
- 상위 dense encoder는 후속 단계에서 교체 가능하며, 현재는 해시 기반 텍스트 벡터화 및 synthetic input으로 대체 가능하다.
- 시스템의 핵심 리스크는 정확도보다 `타이밍 정합성`과 `모듈 간 인터페이스 안정성`에 있다.

## 7. Users and Primary Scenarios

### Primary Users

- 연구 엔지니어
- 뉴로심볼릭/비-역전파 학습 연구자
- 고성능 AI 시스템 프로토타이핑 팀

### Primary Scenarios

- 교과서형 문서와 질의응답형 데이터로 시계열 기억 모델을 학습한다.
- 일부 입력이 손실된 상황에서 상위 맥락 기반 복원을 수행한다.
- 수면 replay 이후 예측 안정성과 surprise 감소를 측정한다.
- SGW 포화, ESN 폭주, replay 붕괴와 같은 실패 패턴을 조기에 진단한다.

## 8. Functional Requirements

### FR-1. Common Time Contract

- 시스템은 모든 모듈에 대해 공통 discrete tick을 사용해야 한다.
- 각 tick은 다음 순서를 반드시 보장해야 한다.
  1. `sense`
  2. `encode`
  3. `local_predict`
  4. `gate`
  5. `broadcast`
  6. `route`
  7. `commit`
  8. `store`
- 동일 tick 내에서 후행 phase의 상태를 선행 phase가 읽어서는 안 된다.

### FR-2. Common SDR Interface

- 모듈 간 모든 symbolic communication은 SDR로 표현해야 한다.
- SDR 기본 규격은 다음과 같다.

| Property | Requirement |
| --- | --- |
| Length | 기본 2048, 구성 가능 |
| Activity | 기본 1.5%, 구성 가능 |
| Representation | 오름차순 정렬된 unique integer index |
| Optional Metadata | `phase_tag`, `confidence`, `source_id` |

### FR-3. Universal Encoder

- 시스템은 dense vector를 SDR로 변환해야 한다.
- 초기 구현은 deterministic projection + top-k 방식으로 동작해야 한다.
- 후속 구현은 Triton/CUDA 기반 approximate sparse kernel로 교체 가능해야 한다.
- encoder는 의미적 근접성을 가능한 유지해야 하나, 장기 시계열 기억 자체를 담당해서는 안 된다.

### FR-4. Local Cortical Clusters

- 각 클러스터는 이전 SDR 상태를 참조하여 다음 활성 비트를 예측해야 한다.
- 각 클러스터는 permanence 또는 transition statistics를 온라인으로 업데이트해야 한다.
- 각 클러스터는 최소한 다음 메트릭을 산출해야 한다.
  - local prediction
  - surprise
  - novelty
  - persistence proxy

### FR-5. Thalamic Sparse Global Workspace

- SGW는 클러스터별 후보 신호를 입력으로 받아 우선순위를 계산해야 한다.
- 우선순위 계산식은 최소한 다음 요소를 포함해야 한다.
  - surprise
  - novelty
  - persistence
- SGW는 상위 N개 메시지만 선택하여 전역 context SDR로 방송해야 한다.
- SGW는 최근 history를 추적하여 novelty를 계산할 수 있어야 한다.

### FR-6. White Matter Routing

- 백색질 모듈은 SGW context를 입력받아 장거리 modulation state를 생성해야 한다.
- MVP 구현은 ESN reservoir와 intrinsic plasticity를 사용해야 한다.
- intrinsic plasticity는 target activity를 기준으로 gain/bias를 업데이트해야 한다.

### FR-7. Hippocampal Replay

- 시스템은 각 tick 종료 시 replay event를 저장해야 한다.
- replay event는 최소한 다음 정보를 포함해야 한다.
  - tick
  - phase_tag
  - input_sdr
  - workspace_sdr
  - white_matter_state summary
  - surprise metrics
- 수면 단계에서는 temporally coherent subsequence를 재생할 수 있어야 한다.

### FR-8. Dataset Ingestion

- 시스템은 다음 텍스트 파일 형식을 학습 입력으로 허용해야 한다.
  - `.txt`
  - `.md`
  - `.json`
  - `.jsonl`
  - `.csv`
  - `.tsv`
- 시스템은 다음 스키마를 지원해야 한다.
  - textbook-style: `text`, `content`, `body`
  - QA-style: `question` + `answer`
  - instruction-style: `instruction` + `output`
- 시스템은 학습 전 validation report를 생성해야 한다.

## 9. Non-Functional Requirements

### NFR-1. Determinism

- 동일 seed, 동일 입력, 동일 구성에서 재현 가능한 결과를 제공해야 한다.

### NFR-2. Performance

- MVP는 Python 기반 단일 프로세스로 실행 가능해야 한다.
- 불필요한 `list of list` 구조와 dense mask 생성은 최소화해야 한다.
- SDR와 context routing은 sparse 친화적으로 구현해야 한다.
- 이후 GPU 가속을 위해 flat memory layout으로 전환 가능해야 한다.

### NFR-3. Reliability

- 데이터 적재 단계에서 UTF-8, 스키마, 빈 레코드, 짧은 레코드 검사를 수행해야 한다.
- 실패 signature는 로깅 또는 측정 가능한 메트릭으로 노출되어야 한다.

### NFR-4. Extensibility

- encoder backend는 텍스트, 비디오, 오디오 dense model로 교체 가능해야 한다.
- white matter는 structural plasticity 실험을 위해 확장 가능해야 한다.
- replay 로직은 permanence update 외 추가 consolidation policy를 수용할 수 있어야 한다.

### NFR-5. Observability

- 최소한 다음 메트릭은 실험 중 기록 가능해야 한다.
  - mean surprise
  - workspace sparsity
  - replay buffer size
  - reservoir norm/stability
  - masked reconstruction score

## 10. Architecture Overview

```mermaid
flowchart LR
    A["Dense Input / Text Record"] --> B["Universal Encoder"]
    B --> C["Local HTM Clusters"]
    C --> D["Thalamus / SGW"]
    D --> E["White Matter IP-ESN"]
    E --> C
    C --> F["Commit Learning"]
    D --> F
    E --> F
    F --> G["Hippocampus Replay Buffer"]
    G --> H["Sleep Consolidation"]
    H --> C
    H --> E
```

## 11. Component Requirements

### 11.1 Encoder

| Item | Requirement |
| --- | --- |
| Input | Dense vector |
| Output | SDR |
| Cardinality | Stable top-k activation |
| Replaceability | Must support backend swap |
| Optimization Path | Triton/CUDA sparse kernel |

### 11.2 Local HTM Cluster

| Item | Requirement |
| --- | --- |
| Memory | Recent state + transition statistics |
| Output | Prediction and surprise |
| Learning | Online permanence/transition update |
| Failure Mode | Surprise saturation, no convergence |

### 11.3 SGW

| Item | Requirement |
| --- | --- |
| Input | Cluster candidate signals |
| Policy | Surprise + novelty + persistence |
| Output | Broadcast SDR |
| Constraint | Top-N sparse selection |

### 11.4 IP-ESN White Matter

| Item | Requirement |
| --- | --- |
| Input | Workspace SDR |
| State | Reservoir, gain, bias |
| Update | Leaky reservoir + intrinsic plasticity |
| Constraint | Must remain stable under repeated sequence input |

### 11.5 Hippocampus

| Item | Requirement |
| --- | --- |
| Role | Event trace capture and replay |
| Storage | Tick-ordered replay events |
| Offline Mode | Sleep consolidation |
| Constraint | Replay must preserve temporal ordering via phase tag |

## 12. Data Requirements

### Training Data Categories

- 교과서/강의 노트형 장문 텍스트
- 질의응답형 지식 데이터
- 혼합 instruction 데이터

### Data Quality Requirements

- UTF-8 인코딩
- 빈 레코드 금지
- 지원 스키마 준수
- 지나치게 짧은 레코드는 경고 처리
- JSON/JSONL/CSV/TSV는 명시된 필드명을 가져야 함

### Data Storage Requirements

- 입력 데이터는 `data/inbox` 아래 유형별 디렉터리에 저장한다.
- validation 결과는 `data/reports/latest_validation.json`에 기록한다.
- replay memory는 향후 vector DB 또는 disk-backed storage로 이전 가능해야 한다.

## 13. Performance and Capacity Targets

### MVP Targets

| Metric | Target |
| --- | --- |
| SDR size | 2048 |
| Active ratio | 약 1.5% |
| Cluster count | 8~32 from MVP experiments |
| Reservoir dim | 96~128 from MVP experiments |
| Environment | Single A100 or local CPU validation |
| Data Path | Streaming text ingestion |

### Capacity Assumptions

- 초기 버전은 수천 개 HTM 모듈이 아니라 제한된 클러스터 수에서 안정성을 검증한다.
- 대규모 확장 전에는 시간 동기화와 게이팅 안정성이 정확도보다 우선이다.

## 14. Evaluation and Success Criteria

### Success Metrics

- next-step support overlap 향상
- mean surprise 감소
- masked input reconstruction 향상
- replay 이후 performance retention 또는 개선
- workspace sparsity 유지
- ESN state stability 유지

### Minimum MVP Exit Criteria

- synthetic/text-like 입력에서 end-to-end tick loop가 안정적으로 동작한다.
- 데이터 validation과 training ingestion이 정상 동작한다.
- replay buffer가 tick 순서를 유지한다.
- SGW가 모든 tick에서 포화되지 않는다.
- ESN state가 collapse 또는 divergence 없이 유지된다.

## 15. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Phase mismatch between modules | 시스템 전체가 noise amplifier로 붕괴 | strict tick contract, phase ordering, replay phase tag 유지 |
| SGW saturation | 전역 context가 의미를 잃음 | top-N gating, novelty weighting, persistence control |
| Encoder collision | 의미 보존 저하 | larger SDR size, better projection kernel, collision metrics |
| ESN instability | routing path 무력화 또는 폭주 | leak rate/gain clipping/target activity constraints |
| Replay overfitting | 일반화 저하 | temporally coherent replay, offline-only consolidation, held-out checks |
| Data schema drift | 학습 품질 불안정 | preflight validation, schema normalization, report artifacts |

## 16. Dependencies

- Python 3.10+
- C++20 for future high-performance kernels
- Triton/CUDA for future sparse acceleration
- optional vector DB such as Qdrant or Milvus for extended replay memory
- optional experiment tracking such as Weights & Biases

## 17. Security and Compliance Considerations

- 본 MVP는 공개 또는 사용자 제공 텍스트 파일을 로컬/Colab 환경에서 처리하는 것을 상정한다.
- 민감 데이터 사용 시 데이터 반출 금지, 저장 위치 통제, validation artifact 관리가 필요하다.
- 향후 vector DB 사용 시 데이터 retention policy와 access control을 별도 정의해야 한다.

## 18. Testing Strategy

### Unit Tests

- encoder cardinality and shape checks
- dataset validation rules
- replay buffer storage invariants
- SGW gating invariants

### Integration Tests

- demo loop end-to-end execution
- text dataset ingestion to engine pipeline
- replay storage after training steps

### Experimental Tests

- masked token corruption recovery
- noise injection robustness
- replay on/off ablation
- SGW weight ablation

## 19. Milestones

| Milestone | Description | Exit Criteria |
| --- | --- | --- |
| M1 | MVP core runtime | encoder, HTM, SGW, ESN, hippocampus, scheduler integrated |
| M2 | Data pipeline | textbook/QA/mixed ingestion and validation operational |
| M3 | Reconstruction experiments | masked input restoration metrics available |
| M4 | Sleep consolidation | replay-driven update loop measurable |
| M5 | Performance optimization | sparse kernels or accelerated backend benchmarked |
| M6 | Multimodal extension | real dense embedding adapter integrated |

## 20. Open Questions

- phase 정보를 SDR 내부 비트에 포함할지, metadata로 유지할지
- SGW의 broadcast slot 수를 어떤 기준으로 동적으로 조정할지
- white matter가 context만 라우팅할지 residual까지 포함할지
- sleep consolidation이 HTM permanence 외 SGW threshold도 조정해야 하는지
- real dense encoder 연결 시 semantic drift를 어떻게 측정할지

## 21. Decision Log

| Date | Decision |
| --- | --- |
| 2026-04-15 | MVP는 텍스트 중심 single-node implementation을 우선한다. |
| 2026-04-15 | 전체 시스템은 strict tick-based update contract를 따른다. |
| 2026-04-15 | 데이터 적재는 validation-first workflow를 기본으로 한다. |
| 2026-04-15 | 내부 표현은 sparse-friendly flat layout을 우선한다. |

## 22. Appendix

### Related Repository Paths

- `docs/IMPLEMENTATION_SPEC.md`
- `docs/DATA_PIPELINE.md`
- `src/dhe_v2/runtime/scheduler.py`
- `src/dhe_v2/adapters/encoder.py`
- `src/dhe_v2/memory/white_matter.py`
- `src/dhe_v2/datasets/data.py`
- `src/dhe_v2/cli/train_text.py`
- `src/dhe_v2/cli/validate_data.py`

### Recommended Next Step

본 TRD 승인 후 즉시 다음 작업으로 이어간다.

1. reconstruction benchmark 정의
2. sleep consolidation update rule 명세화
3. dense encoder adapter를 실제 embedding backend와 연결
