from dataclasses import asdict, dataclass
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

    def __post_init__(self) -> None:
        if not self.raw_root.exists():
            raise FileNotFoundError(f"raw_root does not exist: {self.raw_root}")
        if not self.raw_root.is_dir():
            raise NotADirectoryError(f"raw_root is not a directory: {self.raw_root}")
        if self.source_type != "class_folders":
            raise ValueError("Only 'class_folders' source_type is supported in v1")
        if self.class_names != ["mask", "no_mask"]:
            raise ValueError("class_names must be ['mask', 'no_mask']")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")


@dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    class_names: list[str]
    train_images: list[str]
    val_images: list[str]
    skipped_images: list[str]
    detector_name: str

    def as_json(self) -> dict[str, Any]:
        return asdict(self)
