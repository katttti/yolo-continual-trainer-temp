from pathlib import Path

import yaml

from yolo_continual_trainer.data.models import DatasetSourceConfig

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inspect_class_folder_dataset(config: DatasetSourceConfig) -> dict[str, object]:
    class_counts: dict[str, int] = {}
    total_images = 0

    for class_name in config.class_names:
        class_dir = config.raw_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        if not class_dir.is_dir():
            raise NotADirectoryError(f"Class path is not a directory: {class_dir}")

        count = sum(
            1
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        class_counts[class_name] = count
        total_images += count

    return {
        "dataset_name": config.name,
        "raw_root": str(config.raw_root),
        "class_counts": class_counts,
        "total_images": total_images,
        "detector": config.detector,
    }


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


def _resolve_split_root(raw_root: Path, split_name: str) -> Path | None:
    candidates = {
        "train": [raw_root / "train"],
        "val": [raw_root / "valid", raw_root / "val"],
        "test": [raw_root / "test"],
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


def inspect_yolo_detection_dataset(config: DatasetSourceConfig) -> dict[str, object]:
    class_mapping = _selected_class_mapping(config)
    class_counts = {class_name: 0 for class_name in config.class_names}
    image_counts = {"train": 0, "val": 0, "test": 0}

    for split_name in ("train", "val", "test"):
        split_root = _resolve_split_root(config.raw_root, split_name)
        if split_root is None:
            continue

        image_dir = split_root / "images"
        label_dir = split_root / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing YOLO image/label directories under {split_root}")

        for label_path in sorted(label_dir.glob("*.txt")):
            _resolve_image_path(image_dir, label_path.stem)
            selected_count = 0
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                class_id = int(raw_line.split(maxsplit=1)[0])
                if class_id in class_mapping:
                    class_counts[config.class_names[class_mapping[class_id]]] += 1
                    selected_count += 1
            if selected_count:
                image_counts[split_name] += 1

    return {
        "dataset_name": config.name,
        "raw_root": str(config.raw_root),
        "class_counts": class_counts,
        "image_counts": image_counts,
        "total_images": sum(image_counts.values()),
        "detector": config.detector,
    }
