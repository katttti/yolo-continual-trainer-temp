from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSourceConfig:
    name: str
    raw_root: Path
    source_type: str
    class_names: list[str]
    val_fraction: float
    split_seed: int
    detector: str
    source_class_names: list[str] | None = None
    source_class_groups: list[list[str]] | None = None
    raw_data_yaml: Path | None = None

    def source_metadata_path(self) -> Path:
        return self.raw_data_yaml or (self.raw_root / "data.yaml")

    def __post_init__(self) -> None:
        if not self.raw_root.exists():
            raise FileNotFoundError(f"raw_root does not exist: {self.raw_root}")
        if not self.raw_root.is_dir():
            raise NotADirectoryError(f"raw_root is not a directory: {self.raw_root}")
        if self.class_names != ["mask", "no_mask"]:
            raise ValueError("class_names must be ['mask', 'no_mask']")
        if self.source_type == "class_folders":
            if not 0 < self.val_fraction < 1:
                raise ValueError("val_fraction must be between 0 and 1")
            return
        if self.source_type == "yolo_detection":
            if self.source_class_names != ["Mask", "NO-Mask"]:
                raise ValueError("source_class_names must be ['Mask', 'NO-Mask']")
            metadata_path = self.source_metadata_path()
            if not metadata_path.exists():
                raise FileNotFoundError(
                    f"raw_data_yaml does not exist: {metadata_path}"
                )
            if not metadata_path.is_file():
                raise FileNotFoundError(
                    f"raw_data_yaml is not a file: {metadata_path}"
                )
            train_root = self.raw_root / "train"
            val_root = self.raw_root / "valid"
            if not train_root.is_dir():
                raise FileNotFoundError(f"Missing YOLO split directory: {train_root}")
            if not val_root.is_dir() and not (self.raw_root / "val").is_dir():
                raise FileNotFoundError(
                    f"Missing YOLO validation split directory under: {self.raw_root}"
                )
            return
        if self.source_type == "coco_detection":
            if self.source_class_groups is None:
                raise ValueError("source_class_groups must be provided for coco_detection")
            if len(self.source_class_groups) != len(self.class_names):
                raise ValueError("source_class_groups must match class_names length")
            images_root = self.raw_root / "images"
            if not images_root.is_dir():
                raise FileNotFoundError(f"Missing COCO images directory: {images_root}")
            annotations_root = self.raw_root / "annotations"
            for split_name in ("train", "test"):
                annotation_path = annotations_root / f"{split_name}.json"
                if not annotation_path.exists():
                    raise FileNotFoundError(
                        f"Missing COCO annotations file: {annotation_path}"
                    )
                if not annotation_path.is_file():
                    raise FileNotFoundError(
                        f"COCO annotations path is not a file: {annotation_path}"
                    )
            return
        raise ValueError(
            "source_type must be 'class_folders', 'yolo_detection', or 'coco_detection'"
        )


@dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    class_names: list[str]
    train_images: list[str]
    val_images: list[str]
    skipped_images: list[str]
    detector_name: str
    missing_images: list[str] = field(default_factory=list)
    unmapped_images: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return asdict(self)
