from pathlib import Path
import sys

from yolo_continual_trainer.evaluation.retention import write_retention_summary
from yolo_continual_trainer.settings import load_yaml_settings


def _resolve_config_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def main(config_path: str = "configs/data/coco_retention.yaml") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_yaml_settings(_resolve_config_path(config_path, repo_root))
    output_path = repo_root / "runs/retention/latest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_retention_summary(
        output_path=output_path,
        metrics={"max_images": float(config["max_images"])},
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/data/coco_retention.yaml")
