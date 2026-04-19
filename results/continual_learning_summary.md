# Continual Learning 최종 평가 요약

본 문서는 `MDMFR -> PPE -> R2PPE` 순서의 continual learning 실험에서, 3단계 학습 완료 후 최종 성능과 태스크별 유지 성능을 정리한 결과입니다.

## (A) 학습 요약

- Stage-3 실행 경로: `runs/continual/20260419-014035-mdmfr-to-ppe-to-r2ppe-replay-step3`
- Best checkpoint: `train/weights/best.pt`
- 최종 주요 지표:
  - Precision: `0.7256`
  - Recall: `0.6527`
  - mAP50: `0.6959`
  - mAP50-95: `0.2601`

---

## (B) 태스크별 평가 표

### mAP50 비교

| 데이터셋 | Stage-1 mAP50 | Stage-2 mAP50 | Stage-3 mAP50 |
|---|---:|---:|---:|
| MDMFR | 0.9914 | 0.9911 | 0.9849 |
| PPE | 0.1297 | 0.9058 | 0.8536 |
| R2PPE | 0.0000 | 0.0001 | 0.6949 |

### mAP50-95 비교

| 데이터셋 | Stage-1 mAP50-95 | Stage-2 mAP50-95 | Stage-3 mAP50-95 |
|---|---:|---:|---:|
| MDMFR | 0.8396 | 0.8145 | 0.7869 |
| PPE | 0.0352 | 0.6316 | 0.5679 |
| R2PPE | 0.0000 | 0.0000 | 0.2606 |

---

## (C) Forgetting 분석

아래 값은 단계 간 성능 차이의 절대값 기준으로 정리했습니다.

- MDMFR forgetting (Stage-1 -> Stage-3)
  - mAP50 절대 변화량: `0.0064`
  - mAP50-95 절대 변화량: `0.0527`
- PPE forgetting (Stage-2 -> Stage-3)
  - mAP50 절대 변화량: `0.0522`
  - mAP50-95 절대 변화량: `0.0638`
- R2PPE learning gain (Stage-2 -> Stage-3)
  - mAP50 증가량: `0.6948`
  - mAP50-95 증가량: `0.2605`

추가 해석:

- MDMFR는 1단계 대비 3단계에서 소폭 하락했지만, 전반적으로 거의 유지되었습니다.
- PPE는 2단계 대비 3단계에서 일부 forgetting이 발생했지만, 여전히 높은 성능 구간을 유지했습니다.
- R2PPE는 3단계에서 실질적으로 새롭게 학습되었고, 의미 있는 성능 향상을 보였습니다.

---

## (D) 최종 해석

- Replay 기반 continual learning은 catastrophic forgetting을 완화하는 데 효과적이었습니다.
- MDMFR는 마지막 단계까지 거의 완전하게 보존되었습니다.
- PPE는 일부 망각이 있었지만 여전히 강한 탐지 성능을 유지했습니다.
- R2PPE는 3단계에서 성공적으로 학습되었습니다.

종합하면, 이번 `MDMFR -> PPE -> R2PPE` 설정에서는 replay 전략이 이전 태스크 성능을 크게 무너뜨리지 않으면서 새로운 태스크를 안정적으로 흡수하는 데 기여했습니다.
