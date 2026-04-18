from pathlib import Path
import sys

from yolo_continual_trainer.settings import load_yaml_settings
from yolo_continual_trainer.training.baseline import train_baseline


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


def main(config_path: str = "configs/train/baseline.yaml") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = load_yaml_settings(_resolve_config_path(config_path, repo_root))
    config["data"] = _resolve_path_like(str(config["data"]), repo_root)
    train_baseline(config=config, run_root=repo_root / "runs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/train/baseline.yaml")
