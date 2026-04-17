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
