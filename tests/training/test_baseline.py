from pathlib import Path

from yolo_continual_trainer.training.baseline import train_baseline


class FakeYOLO:
    def __init__(self, weights: str, save_dir: Path) -> None:
        self.weights = weights
        self.save_dir = save_dir
        self.train_kwargs = None
        self.val_called = False

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return type("FakeTrainResult", (), {"save_dir": self.save_dir})()

    def val(self):
        self.val_called = True
        return {"metrics/mAP50(B)": 0.76}


def test_train_baseline_passes_dataset_and_hyperparameters(monkeypatch, tmp_path: Path) -> None:
    config = {
        "project": "mask-detection",
        "run_name": "mdmfr-baseline",
        "model": "yolo11n.pt",
        "data": str(tmp_path / "processed" / "mdmfr" / "data.yaml"),
        "epochs": 5,
        "imgsz": 640,
        "batch": 8,
        "device": "cuda:0",
        "wandb": False,
    }

    save_dir = tmp_path / "ultralytics-run"
    (save_dir / "weights").mkdir(parents=True)
    (save_dir / "weights" / "best.pt").write_bytes(b"weights")

    fake_model = FakeYOLO("yolo11n.pt", save_dir=save_dir)
    monkeypatch.setattr("yolo_continual_trainer.training.baseline.YOLO", lambda weights: fake_model)

    result = train_baseline(config=config, run_root=tmp_path / "runs")

    assert fake_model.train_kwargs["data"] == config["data"]
    assert fake_model.train_kwargs["epochs"] == 5
    assert fake_model.val_called is True
    assert result["best_checkpoint"].exists()
    assert result["run_dir"].exists()

