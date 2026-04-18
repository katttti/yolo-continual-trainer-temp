from pathlib import Path

from yolo_continual_trainer.settings import load_yaml_settings
from yolo_continual_trainer.training.continual import train_continual


def main() -> None:
    config = load_yaml_settings("configs/continual/replay.yaml")
    train_continual(config=config, run_root=Path("runs"))


if __name__ == "__main__":
    main()
