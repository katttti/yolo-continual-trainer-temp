from pathlib import Path
import struct
import zlib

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
