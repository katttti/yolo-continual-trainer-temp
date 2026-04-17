from pathlib import Path

from yolo_continual_trainer.tracking.run_context import create_run_context
from yolo_continual_trainer.tracking.wandb_tracker import build_tracker


def test_build_tracker_logs_metrics_locally_when_wandb_is_disabled(tmp_path: Path) -> None:
    run_context = create_run_context(
        run_root=tmp_path / "runs",
        stage="baseline",
        run_name="mdmfr-baseline",
        config={"epochs": 10},
    )

    tracker = build_tracker(
        project="mask-detection",
        run_name="mdmfr-baseline",
        config={"epochs": 10},
        run_dir=run_context.run_dir,
        enabled=False,
    )
    tracker.log({"val/mAP50": 0.82}, step=1)
    tracker.finish()

    metrics_path = run_context.run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    assert '"val/mAP50": 0.82' in metrics_path.read_text(encoding="utf-8")
