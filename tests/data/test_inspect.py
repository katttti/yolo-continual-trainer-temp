from pathlib import Path

import pytest
import yaml

from yolo_continual_trainer.data.inspect import (
    inspect_class_folder_dataset,
    inspect_yolo_detection_dataset,
)
from yolo_continual_trainer.data.models import DatasetSourceConfig


def test_inspect_class_folder_dataset_counts_images_by_class(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "mask").mkdir(parents=True)
    (raw_root / "no_mask").mkdir(parents=True)
    (raw_root / "mask" / "a.jpg").write_bytes(b"fake")
    (raw_root / "mask" / "b.png").write_bytes(b"fake")
    (raw_root / "no_mask" / "c.jpg").write_bytes(b"fake")

    config = DatasetSourceConfig(
        name="mdmfr",
        raw_root=raw_root,
        source_type="class_folders",
        class_names=["mask", "no_mask"],
        val_fraction=0.2,
        split_seed=13,
        detector="mtcnn",
    )

    report = inspect_class_folder_dataset(config)

    assert report["dataset_name"] == "mdmfr"
    assert report["class_counts"] == {"mask": 2, "no_mask": 1}
    assert report["total_images"] == 3


def test_dataset_source_config_rejects_invalid_split_fraction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="val_fraction must be between 0 and 1"):
        DatasetSourceConfig(
            name="mdmfr",
            raw_root=tmp_path,
            source_type="class_folders",
            class_names=["mask", "no_mask"],
            val_fraction=1.0,
            split_seed=13,
            detector="mtcnn",
        )


def test_dataset_source_config_rejects_missing_raw_root(tmp_path: Path) -> None:
    raw_root = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="raw_root does not exist"):
        DatasetSourceConfig(
            name="mdmfr",
            raw_root=raw_root,
            source_type="class_folders",
            class_names=["mask", "no_mask"],
            val_fraction=0.2,
            split_seed=13,
            detector="mtcnn",
        )


def test_dataset_source_config_rejects_file_raw_root(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.write_text("not a directory")

    with pytest.raises(NotADirectoryError, match="raw_root is not a directory"):
        DatasetSourceConfig(
            name="mdmfr",
            raw_root=raw_root,
            source_type="class_folders",
            class_names=["mask", "no_mask"],
            val_fraction=0.2,
            split_seed=13,
            detector="mtcnn",
        )


def test_inspect_class_folder_dataset_rejects_non_directory_class_path(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    (raw_root / "mask").write_text("not a directory")
    (raw_root / "no_mask").mkdir()

    config = DatasetSourceConfig(
        name="mdmfr",
        raw_root=raw_root,
        source_type="class_folders",
        class_names=["mask", "no_mask"],
        val_fraction=0.2,
        split_seed=13,
        detector="mtcnn",
    )

    with pytest.raises(NotADirectoryError, match="Class path is not a directory"):
        inspect_class_folder_dataset(config)


def test_inspect_yolo_detection_dataset_counts_selected_target_classes(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    for split in ("train", "valid", "test"):
        (raw_root / split / "images").mkdir(parents=True)
        (raw_root / split / "labels").mkdir(parents=True)

    (raw_root / "train" / "images" / "mask.jpg").write_bytes(b"fake")
    (raw_root / "train" / "images" / "hardhat_only.jpg").write_bytes(b"fake")
    (raw_root / "valid" / "images" / "no_mask.jpg").write_bytes(b"fake")
    (raw_root / "test" / "images" / "other.jpg").write_bytes(b"fake")

    (raw_root / "train" / "labels" / "mask.txt").write_text(
        "5 0.5 0.5 0.4 0.4\n3 0.4 0.4 0.2 0.2\n",
        encoding="utf-8",
    )
    (raw_root / "train" / "labels" / "hardhat_only.txt").write_text(
        "3 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )
    (raw_root / "valid" / "labels" / "no_mask.txt").write_text(
        "9 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )
    (raw_root / "test" / "labels" / "other.txt").write_text(
        "11 0.5 0.5 0.4 0.4\n",
        encoding="utf-8",
    )

    (raw_root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "names": [
                    "Fall-Detected",
                    "Gloves",
                    "Goggles",
                    "Hardhat",
                    "Ladder",
                    "Mask",
                    "NO-Gloves",
                    "NO-Goggles",
                    "NO-Hardhat",
                    "NO-Mask",
                    "NO-Safety Vest",
                    "Person",
                    "Safety Cone",
                    "Safety Vest",
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    config = DatasetSourceConfig(
        name="ppe",
        raw_root=raw_root,
        source_type="yolo_detection",
        class_names=["mask", "no_mask"],
        val_fraction=0.2,
        split_seed=13,
        detector="existing_labels",
        source_class_names=["Mask", "NO-Mask"],
    )

    report = inspect_yolo_detection_dataset(config)

    assert report["dataset_name"] == "ppe"
    assert report["class_counts"] == {"mask": 1, "no_mask": 1}
    assert report["image_counts"] == {"train": 1, "val": 1, "test": 0}
    assert report["total_images"] == 2
