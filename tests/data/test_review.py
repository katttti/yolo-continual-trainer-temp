from pathlib import Path

from PIL import Image

from yolo_continual_trainer.data.review import export_review_samples


def test_export_review_samples_writes_csv_and_annotated_images(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    image_dir = processed_root / "images" / "train"
    label_dir = processed_root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    image_path = image_dir / "sample.jpg"
    Image.new("RGB", (100, 100), color="white").save(image_path)
    (label_dir / "sample.txt").write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    output_dir = tmp_path / "review"
    review_csv = export_review_samples(processed_root=processed_root, output_dir=output_dir, sample_size=1)

    assert review_csv.exists()
    assert review_csv.read_text(encoding="utf-8").splitlines()[0] == "image,label,accepted,notes"
    assert len(list(output_dir.glob("*.jpg"))) == 1


def test_export_review_samples_includes_png_inputs(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    image_dir = processed_root / "images" / "train"
    label_dir = processed_root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    image_path = image_dir / "sample.png"
    Image.new("RGB", (100, 100), color="white").save(image_path)
    (label_dir / "sample.txt").write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    output_dir = tmp_path / "review"
    review_csv = export_review_samples(processed_root=processed_root, output_dir=output_dir, sample_size=1)

    assert review_csv.exists()
    assert len(list(output_dir.glob("*.png"))) == 1


def test_export_review_samples_includes_non_jpg_images(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    image_dir = processed_root / "images" / "train"
    label_dir = processed_root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    jpg_path = image_dir / "sample_jpg.jpg"
    png_path = image_dir / "sample_png.png"
    Image.new("RGB", (64, 64), color="white").save(jpg_path)
    Image.new("RGB", (64, 64), color="white").save(png_path)
    (label_dir / "sample_jpg.txt").write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")
    (label_dir / "sample_png.txt").write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    output_dir = tmp_path / "review"
    review_csv = export_review_samples(processed_root=processed_root, output_dir=output_dir, sample_size=2)

    assert review_csv.exists()
    assert (output_dir / "sample_jpg.jpg").exists()
    assert (output_dir / "sample_png.png").exists()
    assert review_csv.read_text(encoding="utf-8").count("sample_png.png") == 1


def test_export_review_samples_supports_multiple_boxes_per_image(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    image_dir = processed_root / "images" / "train"
    label_dir = processed_root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    image_path = image_dir / "sample.jpg"
    Image.new("RGB", (100, 100), color="white").save(image_path)
    (label_dir / "sample.txt").write_text(
        "0 0.500000 0.500000 0.400000 0.400000\n"
        "1 0.250000 0.250000 0.200000 0.200000\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "review"
    review_csv = export_review_samples(processed_root=processed_root, output_dir=output_dir, sample_size=1)

    assert review_csv.exists()
    assert (output_dir / "sample.jpg").exists()
