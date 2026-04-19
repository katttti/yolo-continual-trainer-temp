import json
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


def test_tracker_logs_epoch_metrics_from_results_csv(tmp_path: Path) -> None:
    run_context = create_run_context(
        run_root=tmp_path / "runs",
        stage="continual",
        run_name="mdmfr-ppe-step2",
        config={"epochs": 2},
    )
    tracker = build_tracker(
        project="mask-detection",
        run_name="mdmfr-ppe-step2",
        config={"epochs": 2},
        run_dir=run_context.run_dir,
        enabled=False,
    )
    results_csv = tmp_path / "results.csv"
    results_csv.write_text(
        "epoch,train/box_loss,metrics/mAP50(B)\n"
        "1,0.8,0.7\n"
        "2,0.6,0.8\n",
        encoding="utf-8",
    )

    tracker.log_csv_metrics(results_csv)
    tracker.finish()

    lines = [
        json.loads(line)
        for line in (run_context.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert lines == [
        {"step": 1, "train/box_loss": 0.8, "metrics/mAP50(B)": 0.7},
        {"step": 2, "train/box_loss": 0.6, "metrics/mAP50(B)": 0.8},
    ]
