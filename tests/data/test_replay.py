from pathlib import Path

from PIL import Image

from yolo_continual_trainer.data.replay import build_replay_dataset


def write_example(
    processed_root: Path,
    split: str,
    stem: str,
    image_suffix: str = ".jpg",
) -> None:
    image_dir = processed_root / "images" / split
    label_dir = processed_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color="white").save(image_dir / f"{stem}{image_suffix}")
    (label_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")


def test_build_replay_dataset_mixes_previous_and_new_samples(tmp_path: Path) -> None:
    previous_root = tmp_path / "previous"
    new_root = tmp_path / "new"
    merged_root = tmp_path / "merged"

    write_example(previous_root, "train", "old_a")
    write_example(previous_root, "train", "old_b")
    write_example(new_root, "train", "new_a")

    merged_yaml = build_replay_dataset(
        previous_root=previous_root,
        new_root=new_root,
        merged_root=merged_root,
        replay_ratio=0.5,
        split_seed=3,
    )

    assert merged_yaml.exists()
    assert len(list((merged_root / "images" / "train").glob("*.jpg"))) == 2


def test_build_replay_dataset_preserves_non_jpg_images(tmp_path: Path) -> None:
    previous_root = tmp_path / "previous"
    new_root = tmp_path / "new"
    merged_root = tmp_path / "merged"

    write_example(previous_root, "train", "old_png", image_suffix=".png")
    write_example(new_root, "train", "new_jpeg", image_suffix=".jpeg")
    write_example(new_root, "val", "new_val", image_suffix=".png")

    merged_yaml = build_replay_dataset(
        previous_root=previous_root,
        new_root=new_root,
        merged_root=merged_root,
        replay_ratio=1.0,
        split_seed=3,
    )

    assert merged_yaml.exists()
    assert (merged_root / "images" / "train" / "old_png.png").exists()
    assert (merged_root / "images" / "train" / "new_jpeg.jpeg").exists()


def test_build_replay_dataset_reuses_existing_files_instead_of_copying(
    tmp_path: Path,
) -> None:
    previous_root = tmp_path / "previous"
    new_root = tmp_path / "new"
    merged_root = tmp_path / "merged"

    write_example(previous_root, "train", "old_a")
    write_example(new_root, "train", "new_a")
    write_example(new_root, "val", "new_val")

    build_replay_dataset(
        previous_root=previous_root,
        new_root=new_root,
        merged_root=merged_root,
        replay_ratio=1.0,
        split_seed=3,
    )

    old_source_image = previous_root / "images" / "train" / "old_a.jpg"
    old_merged_image = merged_root / "images" / "train" / "old_a.jpg"
    new_source_image = new_root / "images" / "train" / "new_a.jpg"
    new_merged_image = merged_root / "images" / "train" / "new_a.jpg"
    old_source_label = previous_root / "labels" / "train" / "old_a.txt"
    old_merged_label = merged_root / "labels" / "train" / "old_a.txt"
    new_source_label = new_root / "labels" / "train" / "new_a.txt"
    new_merged_label = merged_root / "labels" / "train" / "new_a.txt"

    assert old_merged_image.samefile(old_source_image)
    assert new_merged_image.samefile(new_source_image)
    assert old_merged_label.samefile(old_source_label)
    assert new_merged_label.samefile(new_source_label)
