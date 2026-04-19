import json
import sys
from pathlib import Path

from yolo_continual_trainer.data.inspect import (
    inspect_class_folder_dataset,
    inspect_yolo_detection_dataset,
)
from yolo_continual_trainer.data.models import DatasetSourceConfig
from yolo_continual_trainer.settings import load_yaml_settings


def _resolve_repo_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def main(config_path: str = "configs/data/mdmfr.yaml") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    loaded = load_yaml_settings(_resolve_repo_path(config_path, repo_root))
    source = DatasetSourceConfig(
        name=loaded["name"],
        raw_root=_resolve_repo_path(loaded["raw_root"], repo_root),
        source_type=loaded["source_type"],
        class_names=loaded["class_names"],
        val_fraction=loaded["val_fraction"],
        split_seed=loaded["split_seed"],
        detector=loaded["detector"],
        source_class_names=loaded.get("source_class_names"),
        raw_data_yaml=(
            _resolve_repo_path(loaded["raw_data_yaml"], repo_root)
            if loaded.get("raw_data_yaml")
            else None
        ),
    )
    if source.source_type == "class_folders":
        report = inspect_class_folder_dataset(source)
    else:
        report = inspect_yolo_detection_dataset(source)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/data/mdmfr.yaml")
