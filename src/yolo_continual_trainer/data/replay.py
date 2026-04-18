import random
import shutil
from pathlib import Path

import yaml


def _copy_example(source_root: Path, target_root: Path, split: str, stem: str) -> None:
    target_image_dir = target_root / "images" / split
    target_label_dir = target_root / "labels" / split
    target_image_dir.mkdir(parents=True, exist_ok=True)
    target_label_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        source_root / "images" / split / f"{stem}.jpg",
        target_image_dir / f"{stem}.jpg",
    )
    shutil.copy2(
        source_root / "labels" / split / f"{stem}.txt",
        target_label_dir / f"{stem}.txt",
    )


def build_replay_dataset(
    previous_root: Path,
    new_root: Path,
    merged_root: Path,
    replay_ratio: float,
    split_seed: int,
) -> Path:
    merged_root.mkdir(parents=True, exist_ok=True)

    previous_stems = sorted(
        path.stem for path in (previous_root / "images" / "train").glob("*.jpg")
    )
    new_stems = sorted(path.stem for path in (new_root / "images" / "train").glob("*.jpg"))

    replay_count = max(1, int(len(previous_stems) * replay_ratio))
    replay_stems = random.Random(split_seed).sample(
        previous_stems,
        k=min(replay_count, len(previous_stems)),
    )

    for stem in replay_stems:
        _copy_example(previous_root, merged_root, "train", stem)
    for stem in new_stems:
        _copy_example(new_root, merged_root, "train", stem)

    data_yaml_path = merged_root / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(merged_root.resolve()),
                "train": "images/train",
                "val": str(new_root / "images" / "val"),
                "names": ["mask", "no_mask"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml_path
