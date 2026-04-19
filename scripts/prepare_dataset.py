import sys
from pathlib import Path

from yolo_continual_trainer.data.face_detector import MTCNNFaceDetector
from yolo_continual_trainer.data.models import DatasetSourceConfig
from yolo_continual_trainer.data.prepare import prepare_yolo_dataset
from yolo_continual_trainer.data.review import export_review_samples
from yolo_continual_trainer.settings import load_yaml_settings


def _resolve_repo_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return repo_root / path


def main(config_path: str = "configs/data/mdmfr.yaml") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    loaded = load_yaml_settings(_resolve_repo_path(config_path, repo_root))
    config = DatasetSourceConfig(
        name=loaded["name"],
        raw_root=_resolve_repo_path(loaded["raw_root"], repo_root),
        source_type=loaded["source_type"],
        class_names=loaded["class_names"],
        val_fraction=loaded["val_fraction"],
        split_seed=loaded["split_seed"],
        detector=loaded["detector"],
        source_class_names=loaded.get("source_class_names"),
        source_class_groups=loaded.get("source_class_groups"),
        raw_data_yaml=(
            _resolve_repo_path(loaded["raw_data_yaml"], repo_root)
            if loaded.get("raw_data_yaml")
            else None
        ),
    )

    detector = None
    if config.source_type == "class_folders":
        detector = MTCNNFaceDetector(device=loaded.get("device", "cpu"))
    processed_root = repo_root / "data/processed" / config.name
    manifest_root = repo_root / "data/manifests"
    prepare_yolo_dataset(
        config=config,
        detector=detector,
        output_root=processed_root,
        manifest_root=manifest_root,
    )
    export_review_samples(
        processed_root=processed_root,
        output_dir=repo_root / "runs/review" / config.name,
        sample_size=loaded.get("review_sample_size", 25),
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/data/mdmfr.yaml")
