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


def prepare_yolo_dataset(
    config: DatasetSourceConfig,
    detector: FaceBoxDetector,
    output_root: Path,
    manifest_root: Path,
) -> DatasetManifest:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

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
