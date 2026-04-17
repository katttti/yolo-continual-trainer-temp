from pathlib import Path

from yolo_continual_trainer.data.face_detector import MTCNNFaceDetector
from yolo_continual_trainer.data.models import DatasetSourceConfig
from yolo_continual_trainer.data.prepare import prepare_yolo_dataset
from yolo_continual_trainer.data.review import export_review_samples
from yolo_continual_trainer.settings import load_yaml_settings


def main() -> None:
    loaded = load_yaml_settings("configs/data/mdmfr.yaml")
    config = DatasetSourceConfig(
        name=loaded["name"],
        raw_root=Path(loaded["raw_root"]),
        source_type=loaded["source_type"],
        class_names=loaded["class_names"],
        val_fraction=loaded["val_fraction"],
        split_seed=loaded["split_seed"],
        detector=loaded["detector"],
    )

    detector = MTCNNFaceDetector(device=loaded.get("device", "cpu"))
    processed_root = Path("data/processed") / config.name
    manifest_root = Path("data/manifests")
    prepare_yolo_dataset(
        config=config,
        detector=detector,
        output_root=processed_root,
        manifest_root=manifest_root,
    )
    export_review_samples(
        processed_root=processed_root,
        output_dir=Path("runs/review") / config.name,
        sample_size=loaded.get("review_sample_size", 25),
    )


if __name__ == "__main__":
    main()
