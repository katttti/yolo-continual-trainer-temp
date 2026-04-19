import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from yolo_continual_trainer.tracking.run_context import create_run_context
from yolo_continual_trainer.tracking.wandb_tracker import build_tracker


def train_baseline(config: dict[str, Any], run_root: Path) -> dict[str, Any]:
    run_context = create_run_context(
        run_root=run_root,
        stage="baseline",
        run_name=config["run_name"],
        config=config,
    )
    tracker = build_tracker(
        project=config["project"],
        run_name=config["run_name"],
        config=config,
        run_dir=run_context.run_dir,
        enabled=bool(config.get("wandb", False)),
    )

    model = YOLO(config["model"])
    train_result = model.train(
        data=config["data"],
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

    best_checkpoint = run_root / "checkpoints" / f"{config['run_name']}-best.pt"
    best_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    source_best = Path(train_result.save_dir) / "weights" / "best.pt"
    if source_best.exists():
        shutil.copy2(source_best, best_checkpoint)

    tracker.log({"train/result": 1.0}, step=int(config["epochs"]) + 1)
    tracker.finish()

    summary = {
        "run_dir": run_context.run_dir,
        "best_checkpoint": best_checkpoint,
        "train_result": train_result,
        "val_result": val_result,
    }
    (run_context.run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_dir": str(run_context.run_dir),
                "best_checkpoint": str(best_checkpoint),
                "train_result": str(train_result),
                "val_result": str(val_result),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
