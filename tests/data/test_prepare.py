import json
from pathlib import Path
import struct
import zlib

import pytest

from yolo_continual_trainer.data.models import DatasetSourceConfig
from yolo_continual_trainer.data.prepare import prepare_yolo_dataset


class StubDetector:
    name = "stub-detector"

    def detect_box(self, image_path: Path) -> tuple[float, float, float, float] | None:
        return (10.0, 10.0, 50.0, 50.0)


def create_image(path: Path) -> None:
    width = 100
    height = 100
    raw = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png += struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
    png += struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    compressed = zlib.compress(raw)
    png += struct.pack(">I", len(compressed)) + b"IDAT" + compressed
    png += struct.pack(">I", zlib.crc32(b"IDAT" + compressed) & 0xFFFFFFFF)
    png += struct.pack(">I", 0) + b"IEND"
    png += struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    path.write_bytes(bytes(png))


def write_coco_annotations(
    path: Path,
    *,
    images: list[dict[str, int | str]],
    annotations: list[dict[str, int | list[float]]],
) -> None:
    path.write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [
                    {"id": 6, "name": "Regular_Mask_Complete_rc"},
                    {"id": 7, "name": "Mask_Absent_ma"},
                    {"id": 8, "name": "Mask_Incomplete_mi"},
                    {"id": 9, "name": "N95_complete_nc"},
                    {"id": 10, "name": "N95_Strap_s"},
                    {"id": 18, "name": "Head"},
                ],
                "type": "instances",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_prepare_yolo_dataset_exports_images_labels_and_yaml(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "mask").mkdir(parents=True)
    (raw_root / "no_mask").mkdir(parents=True)
    create_image(raw_root / "mask" / "mask_1.jpg")
    create_image(raw_root / "no_mask" / "no_mask_1.jpg")

    config = DatasetSourceConfig(
        name="mdmfr",
        raw_root=raw_root,
        source_type="class_folders",
        class_names=["mask", "no_mask"],
        val_fraction=0.5,
        split_seed=7,
        detector="mtcnn",
    )

    manifest = prepare_yolo_dataset(
        config=config,
        detector=StubDetector(),
        output_root=tmp_path / "processed" / "mdmfr",
        manifest_root=tmp_path / "manifests",
    )

    assert manifest.dataset_name == "mdmfr"
    assert len(manifest.train_images) == 1
    assert len(manifest.val_images) == 1
    assert (tmp_path / "processed" / "mdmfr" / "data.yaml").exists()

    label_files = list((tmp_path / "processed" / "mdmfr" / "labels").rglob("*.txt"))
    assert len(label_files) == 2
    assert label_files[0].read_text(encoding="utf-8").split()[0] in {"0", "1"}


def test_prepare_yolo_dataset_keeps_duplicate_basenames_separate(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "mask").mkdir(parents=True)
    (raw_root / "no_mask").mkdir(parents=True)
    create_image(raw_root / "mask" / "shared.jpg")
    create_image(raw_root / "mask" / "zzz.jpg")
    create_image(raw_root / "no_mask" / "shared.jpg")
    create_image(raw_root / "no_mask" / "zzz.jpg")

    config = DatasetSourceConfig(
        name="mdmfr",
        raw_root=raw_root,
        source_type="class_folders",
        class_names=["mask", "no_mask"],
        val_fraction=0.5,
        split_seed=7,
        detector="mtcnn",
    )

    def shuffle_duplicates_first(_self, records: list[tuple[Path, int]]) -> None:
        records.sort(key=lambda record: record[0].name != "shared.jpg")

    from yolo_continual_trainer.data import prepare as prepare_module

    original_shuffle = prepare_module.random.Random.shuffle
    prepare_module.random.Random.shuffle = shuffle_duplicates_first
    try:
        manifest = prepare_yolo_dataset(
            config=config,
            detector=StubDetector(),
            output_root=tmp_path / "processed" / "mdmfr",
            manifest_root=tmp_path / "manifests",
        )
    finally:
        prepare_module.random.Random.shuffle = original_shuffle

    val_images = sorted((tmp_path / "processed" / "mdmfr" / "images" / "val").iterdir())
    val_labels = sorted((tmp_path / "processed" / "mdmfr" / "labels" / "val").iterdir())

    assert len(manifest.val_images) == 2
    assert len(val_images) == 2
    assert len(val_labels) == 2
    assert {path.name for path in val_images} == {"mask_shared.jpg", "no_mask_shared.jpg"}
    assert {path.name for path in val_labels} == {"mask_shared.txt", "no_mask_shared.txt"}


def test_prepare_yolo_dataset_clips_boxes_to_image_bounds(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "mask").mkdir(parents=True)
    (raw_root / "no_mask").mkdir(parents=True)
    create_image(raw_root / "mask" / "mask_1.jpg")
    create_image(raw_root / "no_mask" / "no_mask_1.jpg")

    config = DatasetSourceConfig(
        name="mdmfr",
        raw_root=raw_root,
        source_type="class_folders",
        class_names=["mask", "no_mask"],
        val_fraction=0.5,
        split_seed=7,
        detector="mtcnn",
    )

    class OutOfBoundsDetector:
        name = "out-of-bounds"

        def detect_box(self, image_path: Path) -> tuple[float, float, float, float] | None:
            return (-10.0, -5.0, 120.0, 150.0)

    prepare_yolo_dataset(
        config=config,
        detector=OutOfBoundsDetector(),
        output_root=tmp_path / "processed" / "mdmfr",
        manifest_root=tmp_path / "manifests",
    )

    label_files = list((tmp_path / "processed" / "mdmfr" / "labels").rglob("*.txt"))
    assert len(label_files) == 2
    for label_file in label_files:
        _, cx, cy, bw, bh = label_file.read_text(encoding="utf-8").split()
        assert (cx, cy, bw, bh) == ("0.500000", "0.500000", "1.000000", "1.000000")


def test_prepare_yolo_dataset_filters_and_remaps_yolo_detection_labels(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    for split in ("train", "valid", "test"):
        (raw_root / split / "images").mkdir(parents=True)
        (raw_root / split / "labels").mkdir(parents=True)

    create_image(raw_root / "train" / "images" / "mask.jpg")
    create_image(raw_root / "train" / "images" / "hardhat_only.jpg")
    create_image(raw_root / "valid" / "images" / "no_mask.jpg")
    create_image(raw_root / "test" / "images" / "other.jpg")

    (raw_root / "train" / "labels" / "mask.txt").write_text(
        "5 0.500000 0.500000 0.400000 0.400000\n"
        "3 0.200000 0.200000 0.100000 0.100000\n",
        encoding="utf-8",
    )
    (raw_root / "train" / "labels" / "hardhat_only.txt").write_text(
        "3 0.500000 0.500000 0.400000 0.400000\n",
        encoding="utf-8",
    )
    (raw_root / "valid" / "labels" / "no_mask.txt").write_text(
        "9 0.500000 0.500000 0.300000 0.300000\n",
        encoding="utf-8",
    )
    (raw_root / "test" / "labels" / "other.txt").write_text(
        "11 0.500000 0.500000 0.200000 0.200000\n",
        encoding="utf-8",
    )

    (raw_root / "data.yaml").write_text(
        "names:\n"
        "  - Fall-Detected\n"
        "  - Gloves\n"
        "  - Goggles\n"
        "  - Hardhat\n"
        "  - Ladder\n"
        "  - Mask\n"
        "  - NO-Gloves\n"
        "  - NO-Goggles\n"
        "  - NO-Hardhat\n"
        "  - NO-Mask\n"
        "  - NO-Safety Vest\n"
        "  - Person\n"
        "  - Safety Cone\n"
        "  - Safety Vest\n",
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

    manifest = prepare_yolo_dataset(
        config=config,
        detector=StubDetector(),
        output_root=tmp_path / "processed" / "ppe",
        manifest_root=tmp_path / "manifests",
    )

    train_labels = list((tmp_path / "processed" / "ppe" / "labels" / "train").glob("*.txt"))
    val_labels = list((tmp_path / "processed" / "ppe" / "labels" / "val").glob("*.txt"))

    assert len(manifest.train_images) == 1
    assert len(manifest.val_images) == 1
    assert len(train_labels) == 1
    assert len(val_labels) == 1
    assert manifest.skipped_images == [
        str(raw_root / "train" / "images" / "hardhat_only.jpg"),
    ]
    assert train_labels[0].read_text(encoding="utf-8").splitlines() == [
        "0 0.500000 0.500000 0.400000 0.400000"
    ]
    assert val_labels[0].read_text(encoding="utf-8").splitlines() == [
        "1 0.500000 0.500000 0.300000 0.300000"
    ]


def test_prepare_yolo_dataset_remaps_coco_detection_and_tracks_partial_extraction(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "images").mkdir(parents=True)
    (raw_root / "annotations").mkdir(parents=True)

    create_image(raw_root / "images" / "train-mask.png")
    create_image(raw_root / "images" / "train-no-mask.png")
    create_image(raw_root / "images" / "train-head-only.png")
    create_image(raw_root / "images" / "test-mask.png")

    write_coco_annotations(
        raw_root / "annotations" / "train.json",
        images=[
            {"id": 1, "file_name": "train-mask.png", "width": 100, "height": 100},
            {"id": 2, "file_name": "train-no-mask.png", "width": 100, "height": 100},
            {"id": 3, "file_name": "train-missing.png", "width": 100, "height": 100},
            {"id": 4, "file_name": "train-head-only.png", "width": 100, "height": 100},
        ],
        annotations=[
            {"id": 10, "image_id": 1, "category_id": 6, "bbox": [10.0, 10.0, 40.0, 50.0]},
            {"id": 11, "image_id": 2, "category_id": 10, "bbox": [20.0, 20.0, 30.0, 30.0]},
            {"id": 12, "image_id": 4, "category_id": 18, "bbox": [5.0, 5.0, 20.0, 20.0]},
        ],
    )
    write_coco_annotations(
        raw_root / "annotations" / "test.json",
        images=[
            {"id": 5, "file_name": "test-mask.png", "width": 100, "height": 100},
            {"id": 6, "file_name": "test-missing.png", "width": 100, "height": 100},
        ],
        annotations=[
            {"id": 20, "image_id": 5, "category_id": 9, "bbox": [25.0, 25.0, 20.0, 20.0]},
            {"id": 21, "image_id": 6, "category_id": 7, "bbox": [10.0, 10.0, 30.0, 30.0]},
        ],
    )

    config = DatasetSourceConfig(
        name="r2ppe",
        raw_root=raw_root,
        source_type="coco_detection",
        class_names=["mask", "no_mask"],
        val_fraction=0.2,
        split_seed=13,
        detector="existing_annotations",
        source_class_groups=[
            ["Regular_Mask_Complete_rc", "N95_complete_nc"],
            ["Mask_Absent_ma", "Mask_Incomplete_mi", "N95_Strap_s"],
        ],
    )

    manifest = prepare_yolo_dataset(
        config=config,
        detector=StubDetector(),
        output_root=tmp_path / "processed" / "r2ppe",
        manifest_root=tmp_path / "manifests",
    )

    assert len(manifest.train_images) == 2
    assert len(manifest.val_images) == 1
    assert manifest.missing_images == [
        str(raw_root / "images" / "train-missing.png"),
        str(raw_root / "images" / "test-missing.png"),
    ]
    assert manifest.unmapped_images == [
        str(raw_root / "images" / "train-head-only.png"),
    ]
    assert manifest.skipped_images == manifest.missing_images + manifest.unmapped_images

    train_labels = sorted((tmp_path / "processed" / "r2ppe" / "labels" / "train").glob("*.txt"))
    val_labels = sorted((tmp_path / "processed" / "r2ppe" / "labels" / "val").glob("*.txt"))
    assert [path.read_text(encoding="utf-8").strip() for path in train_labels] == [
        "0 0.300000 0.350000 0.400000 0.500000",
        "1 0.350000 0.350000 0.300000 0.300000",
    ]
    assert [path.read_text(encoding="utf-8").strip() for path in val_labels] == [
        "0 0.350000 0.350000 0.200000 0.200000",
    ]


def test_prepare_yolo_dataset_rejects_empty_coco_validation_split(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    (raw_root / "images").mkdir(parents=True)
    (raw_root / "annotations").mkdir(parents=True)

    create_image(raw_root / "images" / "train-mask.png")

    write_coco_annotations(
        raw_root / "annotations" / "train.json",
        images=[{"id": 1, "file_name": "train-mask.png", "width": 100, "height": 100}],
        annotations=[
            {"id": 10, "image_id": 1, "category_id": 6, "bbox": [10.0, 10.0, 40.0, 50.0]},
        ],
    )
    write_coco_annotations(
        raw_root / "annotations" / "test.json",
        images=[{"id": 2, "file_name": "test-head-only.png", "width": 100, "height": 100}],
        annotations=[
            {"id": 20, "image_id": 2, "category_id": 18, "bbox": [5.0, 5.0, 20.0, 20.0]},
        ],
    )

    config = DatasetSourceConfig(
        name="r2ppe",
        raw_root=raw_root,
        source_type="coco_detection",
        class_names=["mask", "no_mask"],
        val_fraction=0.2,
        split_seed=13,
        detector="existing_annotations",
        source_class_groups=[
            ["Regular_Mask_Complete_rc", "N95_complete_nc"],
            ["Mask_Absent_ma", "Mask_Incomplete_mi", "N95_Strap_s"],
        ],
    )

    with pytest.raises(ValueError, match="Split 'val' has no usable examples for dataset 'r2ppe'"):
        prepare_yolo_dataset(
            config=config,
            detector=StubDetector(),
            output_root=tmp_path / "processed" / "r2ppe",
            manifest_root=tmp_path / "manifests",
        )
