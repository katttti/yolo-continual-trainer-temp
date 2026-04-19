import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import wandb


@dataclass
class Tracker:
    metrics_path: Path
    enabled: bool
    wandb_run: Any | None = None

    def log(self, metrics: dict[str, float], step: int) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **metrics}) + "\n")

        if self.enabled and self.wandb_run is not None:
            self.wandb_run.log(metrics, step=step)

    def log_csv_metrics(self, results_csv_path: Path) -> None:
        with results_csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                step = int(float(row["epoch"]))
                metrics = {
                    key: float(value)
                    for key, value in row.items()
                    if key != "epoch"
                }
                self.log(metrics, step=step)

    def finish(self) -> None:
        if self.enabled and self.wandb_run is not None:
            self.wandb_run.finish()


def build_tracker(
    project: str,
    run_name: str,
    config: dict[str, Any],
    run_dir: Path,
    enabled: bool,
) -> Tracker:
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.touch(exist_ok=True)

    if not enabled:
        return Tracker(metrics_path=metrics_path, enabled=False)

    wandb_run = wandb.init(
        project=project,
        name=run_name,
        config=config,
        dir=str(run_dir),
        reinit=True,
    )
    return Tracker(metrics_path=metrics_path, enabled=True, wandb_run=wandb_run)
