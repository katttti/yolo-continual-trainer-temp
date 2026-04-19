from pathlib import Path
from typing import Any

from ultralytics import YOLO

from yolo_continual_trainer.data.replay import build_replay_dataset
from yolo_continual_trainer.tracking.run_context import create_run_context
from yolo_continual_trainer.tracking.wandb_tracker import build_tracker


def train_continual(config: dict[str, Any], run_root: Path) -> dict[str, Any]:
    run_context = create_run_context(
        run_root=run_root,
        stage="continual",
        run_name=config["run_name"],
        config=config,
    )
    merged_yaml = build_replay_dataset(
        previous_root=Path(config["previous_data_root"]),
        new_root=Path(config["new_data_root"]),
        merged_root=run_context.run_dir / "merged_dataset",
        replay_ratio=float(config["replay_ratio"]),
        split_seed=int(config["split_seed"]),
    )
    tracker = build_tracker(
        project=config["project"],
        run_name=config["run_name"],
        config=config,
        run_dir=run_context.run_dir,
        enabled=bool(config.get("wandb", False)),
    )

    model = YOLO(config["weights"])
    train_result = model.train(
        data=str(merged_yaml),
        epochs=config["epochs"],
        imgsz=config["imgsz"],
        batch=config["batch"],
        device=config["device"],
        project=str(run_context.run_dir),
        name="train",
    )
    train_save_dir = getattr(train_result, "save_dir", None)
    if train_save_dir is not None:
        results_csv_path = Path(train_save_dir) / "results.csv"
        if results_csv_path.exists():
            tracker.log_csv_metrics(results_csv_path)
    val_result = model.val()

    tracker.log({"train/result": 1.0}, step=int(config["epochs"]) + 1)
    tracker.finish()

    return {
        "run_dir": run_context.run_dir,
        "train_result": train_result,
        "val_result": val_result,
    }
