from pathlib import Path

from yolo_continual_trainer.training.continual import train_continual


class FakeYOLO:
    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.train_kwargs = None

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return {"status": "ok"}

    def val(self):
        return {"metrics/mAP50(B)": 0.72}


def test_train_continual_uses_previous_checkpoint(monkeypatch, tmp_path: Path) -> None:
    fake_model = FakeYOLO("runs/baseline/best.pt")
    monkeypatch.setattr("yolo_continual_trainer.training.continual.YOLO", lambda weights: fake_model)
    monkeypatch.setattr(
        "yolo_continual_trainer.training.continual.build_replay_dataset",
        lambda previous_root, new_root, merged_root, replay_ratio, split_seed: merged_root / "data.yaml",
    )

    config = {
        "project": "mask-detection",
        "run_name": "mdmfr-continual",
        "weights": "runs/baseline/best.pt",
        "previous_data_root": str(tmp_path / "processed" / "mdmfr"),
        "new_data_root": str(tmp_path / "processed" / "extra"),
        "replay_ratio": 0.3,
        "split_seed": 13,
        "epochs": 5,
        "imgsz": 640,
        "batch": 8,
        "device": "cuda:0",
        "wandb": False,
    }

    result = train_continual(config=config, run_root=tmp_path / "runs")

    assert fake_model.weights == "runs/baseline/best.pt"
    assert fake_model.train_kwargs["data"].endswith("data.yaml")
    assert result["run_dir"].exists()


def test_train_continual_logs_epoch_metrics_from_training_results(
    monkeypatch,
    tmp_path: Path,
) -> None:
    save_dir = tmp_path / "ultralytics-run"
    save_dir.mkdir(parents=True)
    (save_dir / "results.csv").write_text(
        "epoch,train/box_loss,metrics/mAP50(B)\n"
        "1,0.8,0.7\n",
        encoding="utf-8",
    )

    class FakeYOLOWithResults(FakeYOLO):
        def train(self, **kwargs):
            self.train_kwargs = kwargs
            return type("FakeTrainResult", (), {"save_dir": save_dir})()

    class FakeTracker:
        def __init__(self) -> None:
            self.logged_results_csv = None

        def log_csv_metrics(self, results_csv_path: Path) -> None:
            self.logged_results_csv = results_csv_path

        def log(self, metrics: dict[str, float], step: int) -> None:
            return None

        def finish(self) -> None:
            return None

    fake_model = FakeYOLOWithResults("runs/baseline/best.pt")
    fake_tracker = FakeTracker()
    monkeypatch.setattr("yolo_continual_trainer.training.continual.YOLO", lambda weights: fake_model)
    monkeypatch.setattr(
        "yolo_continual_trainer.training.continual.build_replay_dataset",
        lambda previous_root, new_root, merged_root, replay_ratio, split_seed: merged_root / "data.yaml",
    )
    monkeypatch.setattr(
        "yolo_continual_trainer.training.continual.build_tracker",
        lambda project, run_name, config, run_dir, enabled: fake_tracker,
    )

    config = {
        "project": "mask-detection",
        "run_name": "mdmfr-continual",
        "weights": "runs/baseline/best.pt",
        "previous_data_root": str(tmp_path / "processed" / "mdmfr"),
        "new_data_root": str(tmp_path / "processed" / "ppe"),
        "replay_ratio": 0.3,
        "split_seed": 13,
        "epochs": 5,
        "imgsz": 640,
        "batch": 8,
        "device": "cuda:0",
        "wandb": False,
    }

    train_continual(config=config, run_root=tmp_path / "runs")

    assert fake_tracker.logged_results_csv == save_dir / "results.csv"
