from pathlib import Path
import sys

from yolo_continual_trainer.settings import load_yaml_settings
from yolo_continual_trainer.training.continual import train_continual


def _resolve_config_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def _resolve_path_like(value: str, repo_root: Path) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    if path.parent == Path("."):
        return value
    return str(repo_root / path)


def main(config_path: str = "configs/continual/replay.yaml") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_yaml_settings(_resolve_config_path(config_path, repo_root))
    config["weights"] = _resolve_path_like(str(config["weights"]), repo_root)
    config["previous_data_root"] = _resolve_path_like(str(config["previous_data_root"]), repo_root)
    config["new_data_root"] = _resolve_path_like(str(config["new_data_root"]), repo_root)
    train_continual(config=config, run_root=repo_root / "runs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/continual/replay.yaml")
