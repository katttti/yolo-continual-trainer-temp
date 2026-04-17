import json
from pathlib import Path

from yolo_continual_trainer.data.inspect import inspect_class_folder_dataset
from yolo_continual_trainer.data.models import DatasetSourceConfig
from yolo_continual_trainer.settings import load_yaml_settings


def main() -> None:
    config_path = Path("configs/data/mdmfr.yaml")
    loaded = load_yaml_settings(config_path)
    source = DatasetSourceConfig(
        name=loaded["name"],
        raw_root=Path(loaded["raw_root"]),
        source_type=loaded["source_type"],
        class_names=loaded["class_names"],
        val_fraction=loaded["val_fraction"],
        split_seed=loaded["split_seed"],
        detector=loaded["detector"],
    )
    report = inspect_class_folder_dataset(source)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
