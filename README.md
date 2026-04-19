# Continual Learning for Multi-Domain Object Detection using Replay-based YOLO

다중 도메인 객체 탐지 환경에서, YOLO 기반 탐지기를 순차적으로 학습시키며 발생하는 성능 저하를 분석하고 replay 기반 전략으로 이를 완화하는 프로젝트입니다.

## Overview

Continual learning은 새로운 데이터셋이나 태스크를 순차적으로 학습하면서도 이전에 학습한 지식을 유지하는 문제를 다룹니다. 객체 탐지에서는 새로운 도메인을 추가로 학습할 때 기존 도메인 성능이 급격히 저하되는 catastrophic forgetting이 자주 발생합니다.

본 프로젝트는 이러한 문제를 완화하기 위해 replay 기반 학습 절차를 적용합니다. 이전 단계 데이터의 일부를 현재 단계 학습에 함께 포함시켜, 새로운 도메인을 학습하면서도 기존 도메인의 표현을 유지하도록 설계했습니다.

## Method

- 탐지 모델: YOLO 기반 객체 탐지기
- 순차 학습 순서: `MDMFR -> PPE -> R2PPE`
- Continual learning 방식: 이전 단계 데이터와 신규 데이터의 혼합 학습
- Replay buffer 전략: 병합 데이터셋 생성 시 동일 파일시스템에서는 하드 링크를 우선 사용하여 이미지/라벨 파일을 중복 복사하지 않도록 구성
- Stage-3 설정 파일: `configs/continual/mdmfr_to_ppe_to_r2ppe.yaml`

## Results

### Stage-3 핵심 지표

| Metric | Value |
|---|---:|
| Precision | 0.7256 |
| Recall | 0.6527 |
| mAP50 | 0.6959 |
| mAP50-95 | 0.2601 |

### 태스크별 성능 비교 (mAP50)

| Dataset | Stage-1 | Stage-2 | Stage-3 |
|---|---:|---:|---:|
| MDMFR | 0.9914 | 0.9911 | 0.9849 |
| PPE | 0.1297 | 0.9058 | 0.8536 |
| R2PPE | 0.0000 | 0.0001 | 0.6949 |

### 태스크별 성능 비교 (mAP50-95)

| Dataset | Stage-1 | Stage-2 | Stage-3 |
|---|---:|---:|---:|
| MDMFR | 0.8396 | 0.8145 | 0.7869 |
| PPE | 0.0352 | 0.6316 | 0.5679 |
| R2PPE | 0.0000 | 0.0000 | 0.2606 |

### Forgetting 요약

| 분석 항목 | 기준 | 변화량 (절대값) |
|---|---|---:|
| MDMFR forgetting | Stage-1 -> Stage-3 mAP50 | 0.0064 |
| MDMFR forgetting | Stage-1 -> Stage-3 mAP50-95 | 0.0527 |
| PPE forgetting | Stage-2 -> Stage-3 mAP50 | 0.0522 |
| PPE forgetting | Stage-2 -> Stage-3 mAP50-95 | 0.0638 |
| R2PPE learning gain | Stage-2 -> Stage-3 mAP50 | 0.6948 |
| R2PPE learning gain | Stage-2 -> Stage-3 mAP50-95 | 0.2605 |

## Key Findings

- MDMFR에서는 forgetting이 매우 작아 초기 도메인 성능이 거의 유지되었습니다.
- PPE에서는 중간 수준의 forgetting이 관찰되었지만, 최종 단계에서도 여전히 높은 성능을 유지했습니다.
- R2PPE는 Stage-3에서 강하게 학습되었으며, 신규 도메인 적응에 성공했습니다.
- Replay 기반 학습은 전체 성능 안정화와 catastrophic forgetting 완화에 효과적이었습니다.

## Directory Structure

```text
.
├── configs/
│   ├── continual/
│   ├── data/
│   └── train/
├── data/
│   ├── processed/
│   └── raw/
├── results/
├── runs/
│   ├── baseline/
│   ├── checkpoints/
│   ├── continual/
│   └── review/
├── scripts/
└── src/
    └── yolo_continual_trainer/
```

주요 디렉터리 역할은 다음과 같습니다.

- `runs/`: 학습 실행 결과, 체크포인트, 평가 산출물 저장
- `data/processed/`: YOLO 형식으로 전처리된 데이터셋
- `src/`: continual learning, replay, 데이터 준비 로직
- `configs/`: baseline 및 continual learning 설정 파일

## Reproducibility

### Stage-3 학습

```bash
export WANDB_MODE=online
uv run python scripts/train_continual.py configs/continual/mdmfr_to_ppe_to_r2ppe.yaml
```

### 데이터 준비

```bash
uv run python scripts/prepare_dataset.py configs/data/r2ppe.yaml
```

### 태스크별 평가 예시

```bash
uv run python - <<'PY'
from ultralytics import YOLO

model = YOLO("runs/continual/20260419-014035-mdmfr-to-ppe-to-r2ppe-replay-step3/train/weights/best.pt")
metrics = model.val(data="data/processed/r2ppe/data.yaml", split="val", imgsz=640, batch=16, device="cuda:0")
print(metrics.box.map50, metrics.box.map)
PY
```

### 관련 설정 파일

- Continual training config: `configs/continual/mdmfr_to_ppe_to_r2ppe.yaml`
- R2PPE dataset config: `configs/data/r2ppe.yaml`
- Baseline training config: `configs/train/baseline.yaml`

## Conclusion

본 프로젝트는 `MDMFR -> PPE -> R2PPE` 순차 학습 설정에서 replay 기반 YOLO continual learning이 이전 도메인 성능을 상당 부분 유지하면서도 새로운 도메인을 안정적으로 학습할 수 있음을 보여주었습니다. 특히 MDMFR 성능은 거의 유지되었고, PPE는 일부 forgetting에도 불구하고 강한 성능을 보였으며, R2PPE는 성공적으로 흡수되어 replay 전략의 실효성을 확인할 수 있었습니다.
