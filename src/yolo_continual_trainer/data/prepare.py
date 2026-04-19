import json
import random
import shutil
import struct
from pathlib import Path
from typing import Protocol

import yaml

from yolo_continual_trainer.data.models import DatasetManifest, DatasetSourceConfig

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceBoxDetector(Protocol):
    name: str

    def detect_box(self, image_path: Path) -> tuple[float, float, float, float] | None:
        ...


def _normalized_yolo_box(
    box: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    width, height = image_size
    x1, x2 = sorted(
        (
            min(max(x1, 0.0), float(width)),
            min(max(x2, 0.0), float(width)),
        )
    )
    y1, y2 = sorted(
        (
            min(max(y1, 0.0), float(height)),
            min(max(y2, 0.0), float(height)),
        )
    )
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return cx, cy, bw, bh


def _image_size(image_path: Path) -> tuple[int, int]:
    data = image_path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) < 24:
            raise ValueError(f"Image is too small to read PNG size: {image_path}")
        return struct.unpack(">II", data[16:24])

    if data.startswith(b"\xff\xd8"):
        offset = 2
        while offset + 4 <= len(data):
            if data[offset] != 0xFF:
                offset += 1
                continue
            marker = data[offset + 1]
            offset += 2
            if marker in {0xD8, 0xD9}:
                continue
            if offset + 2 > len(data):
                break
            segment_length = struct.unpack(">H", data[offset : offset + 2])[0]
            if segment_length < 2:
                break
            if marker in {
                0xC0,
                0xC1,
                0xC2,
                0xC3,
                0xC5,
                0xC6,
                0xC7,
                0xC9,
                0xCA,
                0xCB,
                0xCD,
                0xCE,
                0xCF,
            }:
                start = offset + 3
                if start + 4 > len(data):
                    break
                height, width = struct.unpack(">HH", data[start : start + 4])
                return width, height
            offset += segment_length

    raise ValueError(f"Unsupported image format: {image_path}")


def _export_stem(class_name: str, image_path: Path) -> str:
    return f"{class_name}_{image_path.stem}"


def _load_source_names(config: DatasetSourceConfig) -> list[str]:
    loaded = yaml.safe_load(config.source_metadata_path().read_text(encoding="utf-8")) or {}
    names = loaded.get("names")
    if isinstance(names, list):
        return [str(name) for name in names]
    if isinstance(names, dict):
        return [
            str(name)
            for _, name in sorted(
                ((int(index), value) for index, value in names.items()),
                key=lambda item: item[0],
            )
        ]
    raise ValueError("Dataset metadata must define 'names' as a list or mapping")


def _selected_class_mapping(config: DatasetSourceConfig) -> dict[int, int]:
    source_names = _load_source_names(config)
    mapping: dict[int, int] = {}
    for target_index, source_name in enumerate(config.source_class_names or []):
        try:
            mapping[source_names.index(source_name)] = target_index
        except ValueError as exc:
            raise ValueError(
                f"Missing source class '{source_name}' in {config.source_metadata_path()}"
            ) from exc
    return mapping


def _selected_coco_class_mapping(config: DatasetSourceConfig) -> dict[int, int]:
    annotation_path = config.raw_root / "annotations" / "train.json"
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    category_lookup = {
        str(category["name"]): int(category["id"])
        for category in payload.get("categories", [])
    }

    mapping: dict[int, int] = {}
    for target_index, source_names in enumerate(config.source_class_groups or []):
        for source_name in source_names:
            if source_name not in category_lookup:
                raise ValueError(
                    f"Missing COCO source class '{source_name}' in {annotation_path}"
                )
            mapping[category_lookup[source_name]] = target_index
    return mapping


def _resolve_split_root(raw_root: Path, split_name: str) -> Path | None:
    candidates = {
        "train": [raw_root / "train"],
        "val": [raw_root / "valid", raw_root / "val"],
    }[split_name]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _resolve_image_path(image_dir: Path, stem: str) -> Path:
    for suffix in sorted(IMAGE_SUFFIXES):
        candidate = image_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image not found for stem '{stem}' in {image_dir}")


def _prepare_from_existing_yolo_labels(
    config: DatasetSourceConfig,
    output_root: Path,
    manifest_root: Path,
) -> DatasetManifest:
    class_mapping = _selected_class_mapping(config)
    train_images: list[str] = []
    val_images: list[str] = []
    skipped_images: list[str] = []

    for split_name, collected in (("train", train_images), ("val", val_images)):
        split_root = _resolve_split_root(config.raw_root, split_name)
        if split_root is None:
            raise FileNotFoundError(
                f"Missing YOLO split directory '{split_name}' under {config.raw_root}"
            )

        source_image_dir = split_root / "images"
        source_label_dir = split_root / "labels"
        target_image_dir = output_root / "images" / split_name
        target_label_dir = output_root / "labels" / split_name
        target_image_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)

        for label_path in sorted(source_label_dir.glob("*.txt")):
            image_path = _resolve_image_path(source_image_dir, label_path.stem)
            filtered_lines: list[str] = []
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                parts = raw_line.split()
                class_id = int(parts[0])
                if class_id not in class_mapping:
                    continue
                remapped_class_id = class_mapping[class_id]
                filtered_lines.append(
                    " ".join([str(remapped_class_id), *parts[1:5]])
                )

            if not filtered_lines:
                skipped_images.append(str(image_path))
                continue

            target_image = target_image_dir / image_path.name
            target_label = target_label_dir / label_path.name
            shutil.copy2(image_path, target_image)
            target_label.write_text(
                "\n".join(filtered_lines) + "\n",
                encoding="utf-8",
            )
            collected.append(str(target_image))

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": config.class_names,
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )

    manifest = DatasetManifest(
        dataset_name=config.name,
        class_names=config.class_names,
        train_images=train_images,
        val_images=val_images,
        skipped_images=skipped_images,
        detector_name=config.detector,
    )
    (manifest_root / f"{config.name}.json").write_text(
        json.dumps(manifest.as_json(), indent=2),
        encoding="utf-8",
    )
    return manifest


def _prepare_from_coco_annotations(
    config: DatasetSourceConfig,
    output_root: Path,
    manifest_root: Path,
) -> DatasetManifest:
    class_mapping = _selected_coco_class_mapping(config)
    train_images: list[str] = []
    val_images: list[str] = []
    missing_images: list[str] = []
    unmapped_images: list[str] = []

    for split_name, annotation_file, collected in (
        ("train", "train.json", train_images),
        ("val", "test.json", val_images),
    ):
        annotation_path = config.raw_root / "annotations" / annotation_file
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        annotations_by_image: dict[int, list[dict[str, object]]] = {}
        for annotation in payload.get("annotations", []):
            annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

        target_image_dir = output_root / "images" / split_name
        target_label_dir = output_root / "labels" / split_name
        target_image_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)

        for image in payload.get("images", []):
            image_path = config.raw_root / "images" / str(image["file_name"])
            if not image_path.exists():
                missing_images.append(str(image_path))
                continue

            image_width = int(image["width"])
            image_height = int(image["height"])
            filtered_lines: list[str] = []
            for annotation in annotations_by_image.get(int(image["id"]), []):
                class_id = class_mapping.get(int(annotation["category_id"]))
                if class_id is None:
                    continue
                x, y, width, height = (float(value) for value in annotation["bbox"])
                cx, cy, bw, bh = _normalized_yolo_box(
                    (x, y, x + width, y + height),
                    (image_width, image_height),
                )
                filtered_lines.append(
                    f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )

            if not filtered_lines:
                unmapped_images.append(str(image_path))
                continue

            target_image = target_image_dir / image_path.name
            target_label = target_label_dir / f"{Path(str(image['file_name'])).stem}.txt"
            shutil.copy2(image_path, target_image)
            target_label.write_text(
                "\n".join(filtered_lines) + "\n",
                encoding="utf-8",
            )
            collected.append(str(target_image))

        if not collected:
            raise ValueError(
                f"Split '{split_name}' has no usable examples for dataset '{config.name}'"
            )

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": config.class_names,
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )

    manifest = DatasetManifest(
        dataset_name=config.name,
        class_names=config.class_names,
        train_images=train_images,
        val_images=val_images,
        skipped_images=[*missing_images, *unmapped_images],
        detector_name=config.detector,
        missing_images=missing_images,
        unmapped_images=unmapped_images,
    )
    (manifest_root / f"{config.name}.json").write_text(
        json.dumps(manifest.as_json(), indent=2),
        encoding="utf-8",
    )
    return manifest


def prepare_yolo_dataset(
    config: DatasetSourceConfig,
    detector: FaceBoxDetector | None,
    output_root: Path,
    manifest_root: Path,
) -> DatasetManifest:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    if config.source_type == "yolo_detection":
        return _prepare_from_existing_yolo_labels(
            config=config,
            output_root=output_root,
            manifest_root=manifest_root,
        )
    if config.source_type == "coco_detection":
        return _prepare_from_coco_annotations(
            config=config,
            output_root=output_root,
            manifest_root=manifest_root,
        )
    if detector is None:
        raise ValueError("detector is required for class_folders datasets")

    records: list[tuple[Path, int]] = []
    for class_index, class_name in enumerate(config.class_names):
        class_dir = config.raw_root / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                records.append((image_path, class_index))

    random.Random(config.split_seed).shuffle(records)
    val_count = 0 if not records else max(1, int(len(records) * config.val_fraction))
    val_records = records[:val_count]
    train_records = records[val_count:]

    train_images: list[str] = []
    val_images: list[str] = []
    skipped_images: list[str] = []

    for split_name, split_records, collected in (
        ("train", train_records, train_images),
        ("val", val_records, val_images),
    ):
        image_dir = output_root / "images" / split_name
        label_dir = output_root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image_path, class_index in split_records:
            detected_box = detector.detect_box(image_path)
            if detected_box is None:
                skipped_images.append(str(image_path))
                continue

            export_stem = _export_stem(config.class_names[class_index], image_path)
            target_image = image_dir / f"{export_stem}{image_path.suffix}"
            target_label = label_dir / f"{export_stem}.txt"
            shutil.copy2(image_path, target_image)

            width, height = _image_size(image_path)
            cx, cy, bw, bh = _normalized_yolo_box(detected_box, (width, height))
            target_label.write_text(
                f"{class_index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                encoding="utf-8",
            )
            collected.append(str(target_image))

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": config.class_names,
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )

    manifest = DatasetManifest(
        dataset_name=config.name,
        class_names=config.class_names,
        train_images=train_images,
        val_images=val_images,
        skipped_images=skipped_images,
        detector_name=detector.name,
    )
    (manifest_root / f"{config.name}.json").write_text(
        json.dumps(manifest.as_json(), indent=2),
        encoding="utf-8",
    )
    return manifest
