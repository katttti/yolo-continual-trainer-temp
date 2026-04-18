from pathlib import Path

from yolo_continual_trainer.settings import load_yaml_settings
from yolo_continual_trainer.training.baseline import train_baseline


def main() -> None:
    config = load_yaml_settings("configs/train/baseline.yaml")
    train_baseline(config=config, run_root=Path("runs"))


if __name__ == "__main__":
    main()

