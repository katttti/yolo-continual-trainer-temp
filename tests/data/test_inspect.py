from pathlib import Path

import pytest

from yolo_continual_trainer.data.inspect import inspect_class_folder_dataset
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
