from pathlib import Path
import sys

from yolo_continual_trainer.evaluation.retention import write_retention_summary
from yolo_continual_trainer.settings import load_yaml_settings


def main(config_path: str = "configs/data/coco_retention.yaml") -> None:
    config = load_yaml_settings(config_path)
    output_path = Path("runs/retention/latest.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_retention_summary(
        output_path=output_path,
        metrics={"max_images": float(config["max_images"])},
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/data/coco_retention.yaml")
