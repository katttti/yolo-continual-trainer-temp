# R2PPE Continual Stage Design

- Date: 2026-04-18
- Status: Approved design, pending written spec review
- Scope: Prepare partially extracted R2PPE data and run the next YOLO continual-learning stage with W&B online logging

## 1. Goal

Extend the existing mask / no_mask continual-learning pipeline so it can prepare the R2PPE dataset from COCO-style annotations, tolerate the current partial image extraction state, and launch the next continual-learning stage from the latest PPE checkpoint.

This stage must preserve the current project shape:

- normalized datasets under `data/processed/<dataset_name>/`
- replay-based continual learning using the existing merged-dataset builder
- W&B online logging plus local artifact and metric logging

## 2. Current State

The repository already has the following artifacts in place:

- baseline checkpoint: `runs/checkpoints/mdmfr-baseline-best.pt`
- completed continual PPE run:
  `runs/continual/20260418-174636-mdmfr-to-ppe-replay-step2/`
- latest PPE stage best checkpoint:
  `runs/continual/20260418-174636-mdmfr-to-ppe-replay-step2/train/weights/best.pt`
- latest replay pool for continual stage 3 input:
  `runs/continual/20260418-174636-mdmfr-to-ppe-replay-step2/merged_dataset`

R2PPE raw data lives under `data/raw/r2ppe` and is currently split into:

- `annotations/train.json`
- `annotations/test.json`
- `annotations/combined.json`
- `images/`

As of 2026-04-18, the image extraction is incomplete because disk space was exhausted during unzip. The currently observed usable subset is:

- train references: 8,027 images, 7,033 currently present, 994 missing
- test references: 2,007 images, 1,757 currently present, 250 missing

These counts are informational, not contractual. If more images are extracted later, the same preparation flow should naturally include them.

## 3. Recommended Approach

The next stage should be added by extending the existing dataset preparation pipeline rather than by writing a one-off conversion script.

The preferred implementation shape is:

1. add a new preparation path for COCO-style object-detection annotations
2. add an R2PPE data config that uses the new path
3. add a continual config for the PPE -> R2PPE stage
4. prepare `data/processed/r2ppe`
5. launch the next continual run with W&B enabled

This keeps the new stage aligned with the rest of the repository and avoids dataset-specific drift in tooling.

## 4. Data Mapping Policy

R2PPE is not a two-class mask dataset. It contains broader PPE categories, so the preparation step must explicitly filter and remap classes into the repository's fixed `mask` and `no_mask` targets.

### 4.1 Approved Class Mapping

Map the following source categories to `mask`:

- `Regular_Mask_Complete_rc`
- `N95_complete_nc`

Map the following source categories to `no_mask`:

- `Mask_Absent_ma`
- `Mask_Incomplete_mi`
- `N95_Strap_s`

Ignore all other R2PPE categories, including but not limited to gown, glove, eyewear, face shield, PAPR, and `Head`.

### 4.2 Split Selection

Use:

- `annotations/train.json` for the processed training split
- `annotations/test.json` for the processed validation split

Do not use `combined.json` for the training pipeline.

## 5. Partial Extraction Handling

The preparation logic must tolerate a partially extracted `images/` directory.

### 5.1 Missing Image Behavior

For each annotated image referenced by the selected split JSON:

- if the image file exists in `data/raw/r2ppe/images/`, export it normally
- if the image file is missing, skip it without failing the full preparation run

This is required because the current dataset state is known to be incomplete for environmental reasons rather than because of corrupted metadata.

### 5.2 Empty or Irrelevant Labels

If an image exists but all of its annotations fall outside the approved mask mapping, skip it as a non-mask example and record that skip separately from missing-image skips.

### 5.3 Split Validity

Preparation should fail only if a target split ends up with zero usable examples after:

- filtering to the approved categories
- excluding missing images
- excluding images with no mapped labels

This preserves forward progress on partial data while still preventing accidental training on an empty dataset.

## 6. Processed Dataset Contract

The R2PPE output must match the rest of the repository's normalized YOLO dataset contract:

```text
data/processed/r2ppe/
  data.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

The generated `data.yaml` should keep the repository-standard class order:

- `mask`
- `no_mask`

## 7. Manifest and Auditability

The preparation step should continue to emit a dataset manifest under `data/manifests/`.

For R2PPE, the manifest must make the partial-input state auditable by distinguishing at least:

- exported train images
- exported val images
- `missing_images`: images referenced by annotations but absent from `data/raw/r2ppe/images/`
- `unmapped_images`: images whose annotations contained no boxes mapped to `mask` or `no_mask`

If the existing manifest type cannot carry these fields, it should be extended rather than collapsing both cases back into one undifferentiated skipped list.

## 8. Continual Stage 3 Configuration

The next continual stage should use the PPE run as the model resume point and the previous run's merged replay set as the replay source.

### 8.1 Weights

Resume from:

`runs/continual/20260418-174636-mdmfr-to-ppe-replay-step2/train/weights/best.pt`

### 8.2 Previous Data Root

Use as replay source:

`runs/continual/20260418-174636-mdmfr-to-ppe-replay-step2/merged_dataset`

This is preferred over `data/processed/ppe` because it preserves the effective replay lineage already used in stage 2.

### 8.3 New Data Root

Use:

`data/processed/r2ppe`

### 8.4 Run Identity

The new continual config should use this stage-3-specific run name:

`ppe-to-r2ppe-replay-step3`

## 9. Tracking and Logging

W&B must remain enabled for the R2PPE stage.

The stage should continue to log:

- run config
- local metrics JSONL
- Ultralytics training outputs
- W&B run metadata

The configuration and local artifacts should make it clear that this run used a partial R2PPE extraction and should expose the effective processed counts used for training and validation.

## 10. Testing Expectations

Implementation should add dataset-preparation test coverage for the new COCO-style path.

The tests should verify:

- approved class remapping into `mask` and `no_mask`
- skipping of missing images without full-run failure
- separate accounting of missing-image and unmapped-label skips
- failure when a split has zero usable exported examples

The continual training code itself should remain largely unchanged, so the main regression risk is in the preparation layer and config wiring.

## 11. Non-Goals

This stage does not attempt to:

- finish extracting the remainder of `images.zip`
- redesign the continual-learning algorithm
- add retention-evaluation changes
- expand the detector beyond `mask` and `no_mask`
- build a generic multi-class PPE detector from R2PPE

## 12. Summary

The approved design is to treat R2PPE as a partially available COCO-style source dataset, convert only the currently present and relevant mask-labeled examples into the repository's standard YOLO format, and run the next replay-based continual-learning stage from the PPE stage checkpoint with W&B online logging enabled.
