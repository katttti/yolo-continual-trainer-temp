# Mask Detection Continual Learning Pipeline Design

- Date: 2026-04-17
- Status: Approved design, pending spec review
- Scope: COCO pre-trained YOLO 기반 `mask / no_mask` detection continual learning 파이프라인

## 1. Goal

공모전 앱의 초기 기능 중 `마스크 착용 탐지`를 지원하기 위해, GPU 서버(RTX 4090)에서 재사용 가능한 YOLO 학습 파이프라인을 구축한다. 시작점은 COCO 데이터셋 기반 pre-trained YOLO 가중치이며, 현재 확보한 `MDMFR`를 1차 적응 데이터셋으로 사용한다.

이번 서브프로젝트의 목표는 다음과 같다.

- `mask / no_mask` 2클래스 detector 학습 파이프라인 구축
- 원본 데이터셋을 YOLO 학습 형식으로 정규화하는 데이터 준비 절차 확립
- 이후 새 마스크 데이터셋이 추가될 때 이어서 학습 가능한 continual learning 구조 확보
- W&B와 로컬 로그를 함께 남기는 실험 추적 체계 구축
- 새 데이터 학습 후 이전 마스크 데이터 성능과 COCO retention proxy 기준 forgetting을 모니터링

## 2. Non-Goals

이번 설계 범위에서 제외하는 항목은 다음과 같다.

- 모바일 앱 내 추론 최적화 및 온디바이스 배포
- 세그멘테이션 모델 학습
- 우산 데이터셋 수집 및 우산 클래스 학습
- distillation, EWC, regularization 기반 고급 continual learning 기법의 1차 구현
- full COCO 전체셋 반복 평가 자동화

## 3. Recommended Approach

권장 접근은 `실전형 배포 모델 + 외부 retention 평가` 구조다.

- 최종 앱용 모델은 `mask / no_mask` 2클래스 YOLO detector로 유지한다.
- continual learning은 새 마스크 데이터셋이 들어올 때 기존 데이터 일부를 replay buffer로 유지하며 순차 학습하는 방식으로 구현한다.
- COCO 일반 객체 능력은 최종 모델의 출력 클래스로 유지하려고 시도하지 않는다.
- 대신 `COCO retention subset`을 별도로 고정하고, frozen COCO teacher 대비 backbone feature drift를 추적한다.

이 방식은 공모전 앱 요구사항을 만족하면서도 continual learning의 핵심인 forgetting 모니터링을 실험적으로 관리할 수 있다는 점에서 가장 현실적이다.

## 4. System Architecture

파이프라인은 아래 5개 층으로 나눈다.

### 4.1 Data Collection and Normalization Layer

- Kaggle, Zenodo 등에서 수집한 원본 데이터셋을 보존한다.
- `MDMFR`를 1차 기준 데이터셋으로 사용한다.
- bbox annotation이 없을 경우 얼굴 검출기로 자동 bbox를 생성한다.
- 자동 생성된 bbox는 일부 샘플을 사람이 검수한다.
- 검수 후 클래스는 무조건 `mask`, `no_mask`로 정규화한다.

### 4.2 Model Baseline Layer

- COCO pre-trained YOLO detector를 시작점으로 사용한다.
- 1차 구현은 detection 태스크로 고정한다.
- 최종 모델 헤드는 `mask / no_mask` 2클래스로 fine-tuning한다.

### 4.3 Training Mode Layer

- `Stage 1`: COCO pre-trained weights -> `MDMFR` baseline adaptation
- `Stage 2+`: 새 마스크 데이터셋 유입 시 이전 데이터 일부를 replay buffer로 유지하며 순차 학습
- 모든 run은 source checkpoint, target dataset, replay ratio로 식별한다.

### 4.4 Monitoring and Evaluation Layer

- W&B로 train/val loss와 detection metric을 기록한다.
- forgetting 모니터링을 위해 3종 평가를 함께 수행한다.
  - current dataset evaluation
  - previous mask dataset evaluation
  - COCO retention proxy evaluation

### 4.5 Artifact Layer

각 실험은 다음 산출물을 남긴다.

- `best.pt`
- `last.pt`
- run config
- dataset manifest
- metrics summary
- W&B run link 또는 identifier

## 5. Repository Structure

권장 디렉터리 구조는 다음과 같다.

```text
data/
  raw/
  interim/
  processed/
  manifests/
configs/
  data/
  train/
  continual/
scripts/
  prepare_dataset.py
  train_baseline.py
  train_continual.py
  evaluate_retention.py
src/
  data/
  training/
  evaluation/
  tracking/
runs/
docs/
```

구조 원칙은 다음과 같다.

- `scripts/`는 실행 진입점
- `src/`는 재사용 가능한 핵심 로직
- `configs/`는 실험 조건 관리
- `data/`는 원본, 중간 가공본, 최종 학습셋을 분리해 데이터 계보를 보존

## 6. Data Lifecycle

데이터는 아래 단계로 흐른다.

### 6.1 Raw Ingest

- 외부에서 받은 원본은 `data/raw/<dataset_name>/`에 보관한다.
- 원본 데이터는 수정하지 않는다.

### 6.2 Interim Preparation

- bbox가 없으면 얼굴 검출기로 후보 bbox를 자동 생성한다.
- 샘플 검수 후 확정된 라벨을 `data/interim/<dataset_name>/`에 저장한다.
- 클래스명과 split 정책은 manifest로 버전 관리한다.

### 6.3 Processed YOLO Dataset

- 학습용 이미지/라벨과 `data.yaml`을 `data/processed/<dataset_name>/`에 생성한다.
- train/val split 기준은 재생성 가능해야 한다.
- 이미지-라벨 일치 여부, 클래스 매핑, 파일 누락 여부를 검증한다.

## 7. Continual Learning Policy

1차 구현은 `replay-first continual learning`을 채택한다.

### 7.1 Rationale

- Ultralytics YOLO 학습 루프와 잘 맞는다.
- 구현 복잡도가 낮아 공모전 일정에 적합하다.
- 이후 distillation이나 regularization 기법을 추가하기 쉽다.

### 7.2 Policy Definition

- `Stage 1`: COCO pre-trained -> `MDMFR`
- `Stage 2+`: 새 마스크 데이터셋 + replay buffer 혼합 학습
- replay buffer는 이전 단계 데이터의 대표 샘플로 구성한다.
- 각 새 단계에서 `new dataset only`와 `replay mixed training`을 비교 가능한 형태로 실험 기록을 남긴다.

### 7.3 Forgetting Definition

이번 프로젝트에서 forgetting은 아래 2개 축으로 정의한다.

- 이전 마스크 검증셋 성능 하락
- COCO retention subset에서의 backbone feature drift 증가

즉, 최종 모델이 COCO의 80개 일반 객체를 그대로 예측하는 것을 목표로 하지 않는다. 최종 모델은 2클래스 detector이므로 COCO mAP를 직접 재평가하지 않고, 고정된 COCO 이미지 subset에서 frozen COCO teacher와 현재 모델의 backbone representation 차이를 proxy metric으로 관측한다.

## 8. Monitoring and Tracking

### 8.1 Core Metrics

현재 데이터셋 기준으로 아래 metric을 수집한다.

- `mAP50`
- `mAP50-95`
- precision
- recall
- class-wise metric if needed

학습 안정성 확인용으로 아래도 추적한다.

- train loss
- val loss
- box loss
- cls loss
- learning rate
- early stopping 시점

### 8.2 W&B Tracking

각 run에서 최소한 아래 정보를 기록한다.

- run name
- source checkpoint
- dataset name
- replay ratio
- class mapping version
- train/val split version
- best metrics
- retention metrics
- confusion matrix 또는 prediction sample
- artifact path

### 8.3 Local Logging Fallback

W&B 장애가 있어도 실험 재현성이 유지되어야 한다.

- 로컬 metrics 파일 저장
- YAML 기반 run config 저장
- checkpoint 저장
- dataset manifest 저장

## 9. Evaluation Protocol

각 continual run 이후 아래 3종 평가를 수행한다.

1. current dataset evaluation
2. previous mask dataset evaluation
3. COCO retention proxy evaluation

COCO retention subset은 full COCO 대신 작은 고정 subset을 사용한다. 이 subset은 once-defined, versioned asset으로 관리해 run 간 비교 가능성을 보장한다.

COCO retention proxy는 frozen COCO pre-trained teacher와 현재 모델의 backbone feature를 같은 이미지 subset에서 비교하는 방식으로 정의한다. 1차 구현의 기본 proxy는 `layer-wise cosine similarity` 또는 `feature drift distance` 중 하나로 확정한다. 이 값은 직접적인 COCO detection 성능이 아니라, COCO 기반 일반 표현이 얼마나 변했는지 보기 위한 안정성 지표다.

## 10. Validation Requirements

구현 후 최소 검증 항목은 다음과 같다.

- dataset prepare 결과가 유효한 YOLO 입력 구조인지 검증 가능해야 한다.
- baseline 학습이 COCO pre-trained weights에서 정상 시작/종료되어야 한다.
- continual 학습이 replay 포함/미포함 조건에서 모두 재현 가능해야 한다.
- retention proxy 결과가 W&B와 로컬 모두에 남아야 한다.
- 잘못된 데이터셋 입력 시 명확한 오류 메시지로 실패해야 한다.

## 11. Error Handling

### 11.1 Dataset Format Errors

- 필수 파일 누락 검사
- 이미지-라벨 짝 검사
- 클래스 매핑 유효성 검사
- 잘못된 split 구조 검사

문제가 있으면 학습 전 단계에서 즉시 실패한다.

### 11.2 Auto-BBox Quality Risk

- 자동 bbox 생성 뒤 샘플 검수 단계를 강제한다.
- 검수 통계를 남긴다.
- 검수 없이 학습 단계로 넘어가지 않는다.

### 11.3 Experiment Comparability Risk

아래 정보를 모든 run에 강제 기록한다.

- base checkpoint
- dataset version
- replay ratio
- config hash

## 12. Success Criteria

1차 성공 기준은 다음과 같다.

- `MDMFR` 기준 baseline 학습이 end-to-end로 재현 가능하다.
- COCO pre-trained weights에서 시작한 mask/no_mask detector 학습이 정상 완료된다.
- W&B와 로컬 로그가 함께 남는다.
- 후속 데이터셋 추가 시 replay 기반 continual training run을 실행할 수 있다.
- 새 데이터 학습 후 이전 마스크 검증셋 metric 하락과 COCO retention proxy drift를 함께 비교할 수 있다.

이번 단계의 성공은 단일 최고 점수 달성이 아니라, `계속 추가 학습해도 비교 가능하고 재사용 가능한 파이프라인`을 확보하는 것이다.

## 13. Open Implementation Decisions

구현 단계에서 확정해야 할 세부 항목은 다음과 같다.

- 사용할 YOLO 버전과 모델 크기 (`n`, `s`, `m` 등)
- `MDMFR` 실제 원본 구조와 annotation 보유 여부
- 얼굴 검출 기반 auto-bbox 생성 도구 선택
- COCO retention subset 샘플링 전략
- COCO retention proxy metric 정의
- W&B project naming convention

이 항목들은 구현 계획 단계에서 구체화한다.
